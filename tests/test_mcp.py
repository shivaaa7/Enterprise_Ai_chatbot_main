import json
from pathlib import Path

import pytest

from research_assistant.mcp import (
    MCPContextStore,
    MCPServer,
    MCPToolDefinition,
    MCPToolRegistry,
    MCPToolRegistryError,
)

CONFIG = Path(__file__).parents[1] / "data" / "documents" / "mcp_config.json"


def test_configured_server_discovers_all_required_tools() -> None:
    server = MCPServer.from_config(CONFIG)
    response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert response is not None
    assert response.result["protocolVersion"] == "2024-11-05"

    listing = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listing is not None
    names = {tool["name"] for tool in listing.result["tools"]}
    assert names == {"rag", "text2sql", "memory", "evaluation", "guardrails"}
    memory = next(tool for tool in listing.result["tools"] if tool["name"] == "memory")
    assert {"content", "role", "title", "report_id"}.issubset(
        memory["inputSchema"]["properties"]
    )


def test_registry_reports_manifest_enabled_tools() -> None:
    registry = MCPToolRegistry(enabled_tools=["rag"])
    assert registry.is_enabled("rag")
    assert not registry.is_enabled("memory")


def test_registry_rejects_duplicate_tools_and_sorts_discovery() -> None:
    registry = MCPToolRegistry()
    definition = MCPToolDefinition(
        name="zeta",
        description="A test tool",
        inputSchema={"type": "object"},
    )
    registry.register(definition, lambda args, context: {"ok": True})
    with pytest.raises(MCPToolRegistryError, match="already registered"):
        registry.register(definition, lambda args, context: {"ok": True})

    registry.register(
        MCPToolDefinition(
            name="alpha",
            description="A test tool",
            inputSchema={"type": "object"},
        ),
        lambda args, context: {"ok": True},
    )
    assert registry.names() == ("alpha", "zeta")
    assert [tool.name for tool in registry.discover()] == ["alpha", "zeta"]


def test_tools_call_uses_mcp_json_rpc_shape() -> None:
    registry = MCPToolRegistry()
    registry.register(
        MCPToolDefinition(
            name="echo",
            description="Echo input",
            inputSchema={"type": "object", "properties": {"value": {"type": "string"}}},
        ),
        lambda args, context: {"value": args["value"], "request_id": context.request_id},
    )
    server = MCPServer.from_config(CONFIG)
    server.registry = registry
    server.initialize()
    response = server.handle(
        {
            "jsonrpc": "2.0",
            "id": "call-1",
            "method": "tools/call",
            "params": {"name": "echo", "arguments": {"value": "hello"}},
        }
    )
    assert response is not None
    assert response.error is None
    assert response.result["content"][0]["type"] == "text"
    payload = json.loads(response.result["content"][0]["text"])
    assert payload["value"] == "hello"


def test_context_values_are_shared_by_session() -> None:
    store = MCPContextStore()
    created = store.create(session_id="session-1", user_id="user-1")
    shared = store.share("session-1", {"request": "sales"})
    assert shared.request_id == created.request_id
    assert store.get("session-1").values == {"request": "sales"}


def test_json_rpc_tool_call_receives_shared_session_context() -> None:
    registry = MCPToolRegistry()
    registry.register(
        MCPToolDefinition(
            name="context_echo",
            description="Return shared context",
            inputSchema={"type": "object"},
        ),
        lambda args, context: {"values": context.values, "user_id": context.user_id},
    )
    server = MCPServer.from_config(CONFIG)
    server.registry = registry
    server.initialize()
    server.contexts.share("session-1", {"request": "sales"})

    response = server.handle(
        {
            "jsonrpc": "2.0",
            "id": "context-call",
            "method": "tools/call",
            "params": {
                "name": "context_echo",
                "arguments": {},
                "sessionId": "session-1",
                "userId": "user-1",
            },
        }
    )
    assert response is not None
    assert response.error is None
    payload = json.loads(response.result["content"][0]["text"])
    assert payload == {"user_id": "user-1", "values": {"request": "sales"}}


def test_unknown_tool_returns_json_rpc_error() -> None:
    server = MCPServer.from_config(CONFIG)
    server.initialize()
    response = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "missing", "arguments": {}},
        }
    )
    assert response is not None
    assert response.error is not None
    assert response.error.code == -32602


def test_tools_require_initialization_and_validate_arguments() -> None:
    server = MCPServer.from_config(CONFIG)
    uninitialized = server.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    )
    assert uninitialized is not None
    assert uninitialized.error is not None
    assert uninitialized.error.code == -32002

    server.initialize()
    malformed = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "text2sql", "arguments": {"question": 42}},
        }
    )
    assert malformed is not None
    assert malformed.error is None
    assert malformed.result["isError"] is True
    assert malformed.result["content"][0]["text"] == "Tool execution failed"
