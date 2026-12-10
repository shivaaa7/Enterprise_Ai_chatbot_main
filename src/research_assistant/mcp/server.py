"""MCP JSON-RPC server exposing governed research capabilities."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from research_assistant.data_ingestion import load_mcp_config
from research_assistant.evaluation import EvaluationAgent, EvaluationService
from research_assistant.logger import get_logger, log_event
from research_assistant.tools.tools import AgentTools

from .context import MCPContextStore
from .registry import MCPToolRegistry, MCPToolRegistryError
from .schemas import (
    MCPContent,
    MCPContext,
    MCPContextShareParams,
    MCPContextShareResult,
    MCPError,
    MCPRequest,
    MCPResponse,
    MCPServerInfo,
    MCPToolDefinition,
    MCPToolResult,
)

_PROTOCOL_VERSION = "2024-11-05"
LOGGER = get_logger("mcp.server")


class MCPServer:
    """SDK-independent MCP server implementing the standard tools surface."""

    def __init__(
        self,
        server_info: MCPServerInfo,
        registry: MCPToolRegistry,
        *,
        contexts: MCPContextStore | None = None,
    ) -> None:
        self.server_info = server_info
        self.registry = registry
        self.contexts = contexts or MCPContextStore()
        self._initialized = False

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        agent_tools: AgentTools | None = None,
        evaluation_agent: EvaluationAgent | None = None,
        safety_agent: Any | None = None,
    ) -> MCPServer:
        """Build a server from ``mcp_config.json`` and register built-ins."""
        config = load_mcp_config(config_path)
        registry = MCPToolRegistry.from_config(str(config_path))
        tools = agent_tools or AgentTools(configure_logging=False)
        _register_builtin_tools(
            registry,
            tools,
            evaluation_agent=evaluation_agent,
            safety_agent=safety_agent,
            dataset_path=Path(config_path).with_name("evaluation_dataset.json"),
        )
        return cls(
            MCPServerInfo(name=config.server_name, version=config.version),
            registry,
        )

    def initialize(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._initialized = True
        return {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": self.server_info.model_dump(),
        }

    def list_tools(self) -> dict[str, Any]:
        return {"tools": [tool.model_dump(by_alias=True) for tool in self.registry.discover()]}

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        context: MCPContext | None = None,
    ) -> MCPToolResult:
        registered = self.registry.get(name)
        request_context = context or self.contexts.create()
        try:
            _validate_tool_arguments(registered.definition.input_schema, arguments or {})
            value = registered.handler(arguments or {}, request_context)
            structured = _json_value(value)
            text = json.dumps(structured, sort_keys=True, default=str)
            return MCPToolResult(
                content=[MCPContent(text=text)],
                structuredContent=structured,
            )
        except Exception as exc:
            log_event(
                LOGGER,
                "mcp.tool.failed",
                tool=name,
                error_type=type(exc).__name__,
                session_id=request_context.session_id,
            )
            return MCPToolResult(
                content=[MCPContent(text="Tool execution failed")],
                isError=True,
            )

    def handle(self, request: MCPRequest | dict[str, Any]) -> MCPResponse | None:
        """Handle one MCP JSON-RPC request or notification."""
        parsed = request if isinstance(request, MCPRequest) else MCPRequest.model_validate(request)
        if parsed.method == "notifications/initialized":
            return None
        if parsed.method not in {"initialize", "ping"} and not self._initialized:
            return MCPResponse(
                id=parsed.id,
                error=MCPError(code=-32002, message="MCP server is not initialized"),
            )
        try:
            if parsed.method == "initialize":
                result = self.initialize(parsed.params)
            elif parsed.method == "ping":
                result = {}
            elif parsed.method == "context/share":
                share = MCPContextShareParams.model_validate(parsed.params)
                current = self.contexts.get(share.session_id)
                if current is not None and share.user_id is None:
                    user_id = current.user_id
                else:
                    user_id = share.user_id
                context = self.contexts.share(share.session_id, share.values)
                if user_id is not None and context.user_id != user_id:
                    context = context.model_copy(update={"user_id": user_id})
                    self.contexts.put(context)
                result = MCPContextShareResult(context=context).model_dump()
            elif parsed.method == "tools/list":
                result = self.list_tools()
            elif parsed.method == "tools/call":
                name = parsed.params.get("name")
                arguments = parsed.params.get("arguments", {})
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    raise ValueError("tools/call requires string name and object arguments")
                context = self._context_from_params(parsed.id, parsed.params)
                result = self.call_tool(name, arguments, context=context).model_dump(by_alias=True)
            else:
                return MCPResponse(
                    id=parsed.id,
                    error=MCPError(code=-32601, message=f"Method not found: {parsed.method}"),
                )
            return MCPResponse(id=parsed.id, result=result)
        except MCPToolRegistryError as exc:
            return MCPResponse(id=parsed.id, error=MCPError(code=-32602, message=str(exc)))
        except Exception as exc:
            log_event(
                LOGGER,
                "mcp.request.invalid",
                method=parsed.method,
                error_type=type(exc).__name__,
            )
            return MCPResponse(
                id=parsed.id,
                error=MCPError(code=-32602, message="Invalid request parameters"),
            )

    def _context_from_params(
        self, request_id: int | str | None, params: dict[str, Any]
    ) -> MCPContext:
        """Create or retrieve the shared context for an MCP tool request."""
        session_id = params.get("sessionId")
        user_id = params.get("userId")
        if session_id is not None and not isinstance(session_id, str):
            raise ValueError("sessionId must be a string")
        if user_id is not None and not isinstance(user_id, str):
            raise ValueError("userId must be a string")
        if session_id is not None:
            existing = self.contexts.get(session_id)
            if existing is not None:
                return existing.model_copy(
                    update={
                        "request_id": str(request_id or existing.request_id),
                        "user_id": user_id or existing.user_id,
                    }
                )
        return self.contexts.create(session_id=session_id, user_id=user_id)

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        """Serve newline-delimited JSON-RPC messages over stdin/stdout."""
        for line in stdin:
            if not line.strip():
                continue
            try:
                response = self.handle(json.loads(line))
            except Exception as exc:
                response = MCPResponse(
                    id=None,
                    error=MCPError(code=-32700, message=f"Parse error: {exc}"),
                )
            if response is not None:
                stdout.write(response.model_dump_json(by_alias=True) + "\n")
                stdout.flush()


def _validate_tool_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Validate the supported JSON Schema object subset exposed by MCP tools."""
    if schema.get("type") != "object":
        raise ValueError("tool input schema must describe an object")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        raise ValueError("tool input schema is invalid")
    missing = [name for name in required if name not in arguments]
    if missing:
        raise ValueError(f"missing required argument(s): {', '.join(missing)}")
    for name, value in arguments.items():
        definition = properties.get(name)
        if definition is None:
            raise ValueError(f"unknown tool argument: {name}")
        expected_type = definition.get("type") if isinstance(definition, dict) else None
        if not isinstance(expected_type, str):
            continue
        valid = {
            "string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
            "boolean": isinstance(value, bool),
        }.get(expected_type, True)
        if not valid:
            raise ValueError(f"invalid type for tool argument: {name}")


def _register_builtin_tools(
    registry: MCPToolRegistry,
    tools: AgentTools,
    *,
    evaluation_agent: EvaluationAgent | None,
    safety_agent: Any | None,
    dataset_path: Path,
) -> None:
    """Register the five platform tools required by the MCP configuration."""
    from research_assistant.safety import SafetyAgent

    evaluation = evaluation_agent or EvaluationAgent(EvaluationService(dataset_path))
    safety = safety_agent or SafetyAgent()

    definitions: list[tuple[str, str, dict[str, Any], Callable[..., Any]]] = [
        (
            "rag",
            "Retrieve enterprise knowledge-base context.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            lambda args, context: tools.knowledge_base.invoke(args),
        ),
        (
            "text2sql",
            "Generate and execute a validated read-only SQL research query.",
            {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
            lambda args, context: tools.sql.invoke(args),
        ),
        (
            "memory",
            "Recall or persist user-scoped research memory.",
            {
                "type": "object",
                "properties": {
                    "operation": {"type": "string"},
                    "session_id": {"type": "string"},
                    "user_id": {"type": "string"},
                    "query": {"type": "string"},
                    "content": {"type": "string"},
                    "role": {"type": "string"},
                    "title": {"type": "string"},
                    "report_id": {"type": "string"},
                    "message_limit": {"type": "integer"},
                    "result_limit": {"type": "integer"},
                },
                "required": ["operation", "session_id", "user_id"],
            },
            lambda args, context: tools.memory_tool.invoke(args),
        ),
        (
            "evaluation",
            "Evaluate generated answers against the enterprise evaluation dataset.",
            {
                "type": "object",
                "properties": {
                    "answers": {"type": "object"},
                    "contexts": {"type": "object"},
                },
                "required": ["answers"],
            },
            lambda args, context: evaluation.run(
                {int(key): value for key, value in args["answers"].items()},
                {int(key): value for key, value in args.get("contexts", {}).items()},
            ),
        ),
        (
            "guardrails",
            "Inspect inputs, SQL, or filter model responses through safety policy.",
            {
                "type": "object",
                "properties": {
                    "operation": {"type": "string"},
                    "text": {"type": "string"},
                    "sql": {"type": "string"},
                },
                "required": ["operation"],
            },
            lambda args, context: _safety_call(safety, args),
        ),
    ]
    for name, description, input_schema, handler in definitions:
        if not registry.is_enabled(name):
            continue
        registry.register(
            MCPToolDefinition(name=name, description=description, inputSchema=input_schema),
            handler,
        )


def _safety_call(safety: Any, args: dict[str, Any]) -> Any:
    operation = args["operation"]
    if operation == "inspect_input":
        return safety.inspect_input(_required_text(args))
    if operation == "inspect_sql":
        value = args.get("sql") or args.get("text")
        if not isinstance(value, str) or not value:
            raise ValueError("sql or text is required for inspect_sql")
        return safety.inspect_sql(value)
    if operation == "filter_response":
        return safety.filter_response(_required_text(args))
    if operation == "run":
        return safety.run(_required_text(args), sql=args.get("sql"))
    raise ValueError(f"unsupported guardrails operation: {operation}")


def _required_text(args: dict[str, Any]) -> str:
    value = args.get("text")
    if not isinstance(value, str) or not value:
        raise ValueError("text is required for this guardrails operation")
    return value


def _json_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


__all__ = ["MCPServer"]
