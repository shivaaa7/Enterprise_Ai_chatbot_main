"""MCP wire and registry contracts.

The server implements the MCP JSON-RPC surface without coupling the core
application to a particular MCP SDK release. These models follow the MCP
2024-11-05 initialize, tools/list, and tools/call shapes.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from research_assistant.models import StrictModel


class MCPServerInfo(StrictModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class MCPToolDefinition(StrictModel):
    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_-]*$")
    description: str = Field(min_length=1)
    input_schema: dict[str, Any] = Field(alias="inputSchema")


class MCPContent(StrictModel):
    type: Literal["text"] = "text"
    text: str


class MCPToolResult(StrictModel):
    content: list[MCPContent] = Field(min_length=1)
    is_error: bool = Field(default=False, alias="isError")
    structured_content: dict[str, Any] | list[Any] | None = Field(
        default=None, alias="structuredContent"
    )


class MCPToolsListResult(StrictModel):
    """Result returned by the MCP ``tools/list`` method."""

    tools: list[MCPToolDefinition]


class MCPToolCallParams(StrictModel):
    """Arguments for an MCP ``tools/call`` request."""

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = Field(default=None, alias="sessionId")
    user_id: str | None = Field(default=None, alias="userId")


class MCPContextShareParams(StrictModel):
    """Arguments for the server's context-sharing extension."""

    session_id: str = Field(min_length=1, alias="sessionId")
    values: dict[str, str] = Field(default_factory=dict)
    user_id: str | None = Field(default=None, alias="userId")


class MCPError(StrictModel):
    code: int
    message: str
    data: Any | None = None


class MCPRequest(StrictModel):
    jsonrpc: Literal["2.0"]
    id: int | str | None = None
    method: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class MCPResponse(StrictModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    result: dict[str, Any] | None = None
    error: MCPError | None = None


class MCPContext(StrictModel):
    """Request-scoped context shared by registered tools."""

    request_id: str = Field(min_length=1)
    session_id: str | None = None
    user_id: str | None = None
    values: dict[str, str] = Field(default_factory=dict)


class MCPContextShareResult(StrictModel):
    """Response returned after context values are shared."""

    context: MCPContext


__all__ = [
    "MCPContent",
    "MCPContext",
    "MCPContextShareParams",
    "MCPContextShareResult",
    "MCPError",
    "MCPRequest",
    "MCPResponse",
    "MCPServerInfo",
    "MCPToolDefinition",
    "MCPToolCallParams",
    "MCPToolsListResult",
    "MCPToolResult",
]
