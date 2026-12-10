"""Production MCP client for the local JSON-RPC server implementation."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from threading import Lock
from typing import Protocol

from research_assistant.logger import get_logger, log_event

from .schemas import (
    MCPContext,
    MCPContextShareParams,
    MCPContextShareResult,
    MCPError,
    MCPRequest,
    MCPResponse,
    MCPToolCallParams,
    MCPToolDefinition,
    MCPToolResult,
    MCPToolsListResult,
)

LOGGER = get_logger("mcp.client")
_PROTOCOL_VERSION = "2024-11-05"


class MCPClientError(RuntimeError):
    """Raised when an MCP transport or JSON-RPC operation fails."""

    def __init__(self, message: str, *, error: MCPError | None = None) -> None:
        super().__init__(message)
        self.error = error


class MCPTransport(Protocol):
    """Synchronous request/response transport used by ``MCPClient``."""

    def send(self, request: MCPRequest) -> MCPResponse | None:
        """Send one request and return its response, if it is a notification."""

    def close(self) -> None:
        """Release transport resources."""


class InProcessMCPTransport:
    """Transport adapter for embedding an MCP client in the same process."""

    def __init__(self, server: object) -> None:
        if not callable(getattr(server, "handle", None)):
            raise TypeError("server must expose a callable handle method")
        self.server = server

    def send(self, request: MCPRequest) -> MCPResponse | None:
        return self.server.handle(request)  # type: ignore[attr-defined,no-any-return]

    def close(self) -> None:
        return None


class StdioMCPTransport:
    """Newline-delimited JSON-RPC transport for a spawned MCP server process."""

    def __init__(self, command: Sequence[str], *, cwd: str | None = None) -> None:
        if not command:
            raise ValueError("command must contain an executable")
        self._process = subprocess.Popen(
            list(command),
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._lock = Lock()

    def send(self, request: MCPRequest) -> MCPResponse | None:
        with self._lock:
            if self._process.poll() is not None:
                raise MCPClientError("MCP server process has exited")
            if self._process.stdin is None or self._process.stdout is None:
                raise MCPClientError("MCP server stdio streams are unavailable")
            self._process.stdin.write(request.model_dump_json(by_alias=True) + "\n")
            self._process.stdin.flush()
            if request.id is None:
                return None
            line = self._process.stdout.readline()
            if not line:
                raise MCPClientError("MCP server closed its stdout stream")
            try:
                return MCPResponse.model_validate_json(line)
            except ValueError as exc:
                raise MCPClientError("MCP server returned invalid JSON-RPC") from exc

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            self._process.wait(timeout=5)


class MCPClient:
    """Client for MCP initialization, discovery, invocation, and context sharing."""

    def __init__(self, transport: MCPTransport) -> None:
        self.transport = transport
        self.server_info: dict[str, object] | None = None
        self.protocol_version: str | None = None
        self._next_id = 1
        self._connected = False
        self._session_id: str | None = None
        self._user_id: str | None = None

    @classmethod
    def connect_in_process(cls, server: object) -> MCPClient:
        """Create and initialize a client connected to an in-process server."""
        client = cls(InProcessMCPTransport(server))
        client.connect()
        return client

    @classmethod
    def connect_stdio(cls, command: Sequence[str], *, cwd: str | None = None) -> MCPClient:
        """Spawn and initialize an MCP server using its stdio transport."""
        client = cls(StdioMCPTransport(command, cwd=cwd))
        client.connect()
        return client

    def connect(self) -> None:
        """Perform the MCP initialize handshake exactly once."""
        if self._connected:
            return
        response = self._request("initialize", {})
        result = self._result(response, operation="initialize")
        protocol_version = result.get("protocolVersion")
        server_info = result.get("serverInfo")
        if not isinstance(protocol_version, str) or not isinstance(server_info, dict):
            raise MCPClientError("MCP initialize response is missing server metadata")
        if protocol_version != _PROTOCOL_VERSION:
            raise MCPClientError(f"Unsupported MCP protocol version: {protocol_version}")
        self.protocol_version = protocol_version
        self.server_info = server_info
        self._notify("notifications/initialized", {})
        self._connected = True
        log_event(LOGGER, "mcp.client.connected", protocol_version=protocol_version)

    def discover_tools(self) -> list[MCPToolDefinition]:
        """Return the tools advertised by the connected MCP server."""
        self._require_connection()
        result = MCPToolsListResult.model_validate(
            self._result(self._request("tools/list", {}), operation="tools/list")
        )
        log_event(LOGGER, "mcp.client.tools_discovered", tool_count=len(result.tools))
        return result.tools

    def invoke_tool(self, name: str, arguments: dict[str, object] | None = None) -> MCPToolResult:
        """Invoke one discovered tool and return its structured MCP result."""
        self._require_connection()
        params = MCPToolCallParams(
            name=name,
            arguments=arguments or {},
            sessionId=self._session_id,
            userId=self._user_id,
        )
        response = self._request(
            "tools/call",
            params.model_dump(by_alias=True, exclude_none=True),
        )
        result = MCPToolResult.model_validate(self._result(response, operation="tools/call"))
        log_event(LOGGER, "mcp.client.tool_invoked", tool=name, is_error=result.is_error)
        return result

    def share_context(
        self,
        session_id: str,
        values: dict[str, str],
        *,
        user_id: str | None = None,
    ) -> MCPContext:
        """Share session-scoped context with the connected MCP server."""
        self._require_connection()
        params = MCPContextShareParams(
            sessionId=session_id,
            values=values,
            userId=user_id,
        )
        response = self._request(
            "context/share",
            params.model_dump(by_alias=True, exclude_none=True),
        )
        result = MCPContextShareResult.model_validate(
            self._result(response, operation="context/share")
        )
        self._session_id = session_id
        self._user_id = user_id or result.context.user_id
        log_event(
            LOGGER,
            "mcp.client.context_shared",
            session_id=session_id,
            value_count=len(values),
        )
        return result.context

    def close(self) -> None:
        """Close the underlying transport."""
        self.transport.close()
        self._connected = False
        log_event(LOGGER, "mcp.client.closed")

    def _request(self, method: str, params: dict[str, object]) -> MCPResponse:
        request = MCPRequest(jsonrpc="2.0", id=self._next_id, method=method, params=params)
        self._next_id += 1
        response = self.transport.send(request)
        if response is None:
            raise MCPClientError(f"MCP transport returned no response for {method}")
        return response

    def _notify(self, method: str, params: dict[str, object]) -> None:
        self.transport.send(MCPRequest(jsonrpc="2.0", id=None, method=method, params=params))

    @staticmethod
    def _result(response: MCPResponse, *, operation: str) -> dict[str, object]:
        if response.error is not None:
            raise MCPClientError(
                f"MCP {operation} failed: {response.error.message}", error=response.error
            )
        if response.result is None:
            raise MCPClientError(f"MCP {operation} returned no result")
        return response.result

    def _require_connection(self) -> None:
        if not self._connected:
            raise MCPClientError("MCP client is not connected")


__all__ = [
    "InProcessMCPTransport",
    "MCPClient",
    "MCPClientError",
    "MCPTransport",
    "StdioMCPTransport",
]
