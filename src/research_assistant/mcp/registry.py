"""Config-driven MCP tool registry and discovery."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from research_assistant.data_ingestion import load_mcp_config

from .schemas import MCPContext, MCPToolDefinition

ToolHandler = Callable[[dict[str, Any], MCPContext], Any]


class MCPToolRegistryError(ValueError):
    """Raised when an MCP tool cannot be registered or resolved."""


@dataclass(frozen=True)
class RegisteredMCPTool:
    definition: MCPToolDefinition
    handler: ToolHandler


class MCPToolRegistry:
    """Thread-safe-by-convention registry for MCP tool definitions and handlers."""

    def __init__(self, *, enabled_tools: Iterable[str] | None = None) -> None:
        self._enabled_tools = set(enabled_tools or [])
        self._tools: dict[str, RegisteredMCPTool] = {}

    @classmethod
    def from_config(cls, path: str) -> MCPToolRegistry:
        config = load_mcp_config(path)
        return cls(enabled_tools=config.tools)

    def register(
        self,
        definition: MCPToolDefinition,
        handler: ToolHandler,
        *,
        allow_unlisted: bool = True,
    ) -> None:
        """Register a tool, rejecting duplicate names and invalid handlers."""
        if definition.name in self._tools:
            raise MCPToolRegistryError(f"MCP tool already registered: {definition.name}")
        if not callable(handler):
            raise MCPToolRegistryError(f"MCP handler is not callable: {definition.name}")
        if (
            self._enabled_tools
            and definition.name not in self._enabled_tools
            and not allow_unlisted
        ):
            raise MCPToolRegistryError(
                f"MCP tool is not enabled by configuration: {definition.name}"
            )
        self._tools[definition.name] = RegisteredMCPTool(definition, handler)

    def discover(self) -> tuple[MCPToolDefinition, ...]:
        """Discover registered tools in deterministic MCP list order."""
        return tuple(self.definitions())

    def is_enabled(self, name: str) -> bool:
        """Return whether a tool is enabled by the loaded manifest."""
        return not self._enabled_tools or name in self._enabled_tools

    def get(self, name: str) -> RegisteredMCPTool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise MCPToolRegistryError(f"Unknown MCP tool: {name}") from exc

    def definitions(self) -> list[MCPToolDefinition]:
        """Return deterministic tool discovery results."""
        return [self._tools[name].definition for name in sorted(self._tools)]

    def names(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.definitions())

    def __len__(self) -> int:
        return len(self._tools)


__all__ = [
    "MCPToolRegistry",
    "MCPToolRegistryError",
    "RegisteredMCPTool",
    "ToolHandler",
]
