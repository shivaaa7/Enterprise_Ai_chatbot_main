"""Agent discovery and message routing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from research_assistant.logger import get_logger, log_event

from .registry import AgentRegistry, AgentRegistryError
from .schemas import AgentDescriptor, AgentMessage, AgentResponse

LOGGER = get_logger("agents.communication")
AgentHandler = Callable[[AgentMessage], AgentResponse | dict[str, Any]]


class AgentRoutingError(RuntimeError):
    """Raised when a message cannot be routed to an agent."""


class AgentDiscovery:
    """Read-only discovery facade over the agent and capability registries."""

    def __init__(self, registry: AgentRegistry) -> None:
        self.registry = registry

    def agents(self) -> tuple[AgentDescriptor, ...]:
        return self.registry.discover_agents()

    def find(
        self, *, capability: str | None = None, name: str | None = None
    ) -> tuple[AgentDescriptor, ...]:
        if name is not None:
            return (self.registry.get(name),)
        if capability is not None:
            return self.registry.discover_by_capability(capability)
        return self.agents()


class MessageRouter:
    """Route validated messages to registered agent handlers."""

    def __init__(self, registry: AgentRegistry) -> None:
        self.registry = registry
        self._handlers: dict[str, AgentHandler] = {}

    def register_handler(self, agent: str, handler: AgentHandler) -> None:
        self.registry.get(agent)
        if not callable(handler):
            raise AgentRoutingError(f"handler is not callable: {agent}")
        if agent in self._handlers:
            raise AgentRoutingError(f"handler already registered: {agent}")
        self._handlers[agent] = handler

    def route(self, message: AgentMessage) -> AgentResponse:
        try:
            recipient = self._resolve_recipient(message)
        except AgentRoutingError as exc:
            log_event(
                LOGGER,
                "agent.message.failed",
                message_id=str(message.message_id),
                correlation_id=str(message.correlation_id),
                sender=message.sender,
                recipient=message.recipient,
                capability=message.capability,
                error=str(exc),
            )
            raise
        handler = self._handlers.get(recipient)
        if handler is None:
            error = f"no handler registered for agent: {recipient}"
            log_event(
                LOGGER,
                "agent.message.failed",
                message_id=str(message.message_id),
                sender=message.sender,
                recipient=recipient,
                capability=message.capability,
                error=error,
            )
            raise AgentRoutingError(error)

        log_event(
            LOGGER,
            "agent.message.sent",
            message_id=str(message.message_id),
            correlation_id=str(message.correlation_id),
            sender=message.sender,
            recipient=recipient,
            capability=message.capability,
        )
        try:
            raw_response = handler(message)
            response = raw_response
            if isinstance(raw_response, dict):
                response = AgentResponse.completed(message, recipient, raw_response)
            if not isinstance(response, AgentResponse):
                raise TypeError("agent handler must return AgentResponse or dict")
        except Exception as exc:
            log_event(
                LOGGER,
                "agent.handler.failed",
                message_id=str(message.message_id),
                recipient=recipient,
                error_type=type(exc).__name__,
            )
            response = AgentResponse.failed(message, recipient, "agent handler failed")

        log_event(
            LOGGER,
            "agent.message.received",
            message_id=str(message.message_id),
            correlation_id=str(message.correlation_id),
            sender=message.sender,
            recipient=recipient,
            status=response.status.value,
        )
        return response

    def _resolve_recipient(self, message: AgentMessage) -> str:
        if message.recipient is not None:
            try:
                descriptor = self.registry.get(message.recipient)
            except AgentRegistryError as exc:
                raise AgentRoutingError(str(exc)) from exc
            if message.capability not in descriptor.capabilities:
                raise AgentRoutingError(
                    f"agent {message.recipient} does not support capability {message.capability}"
                )
            return descriptor.name

        matches = self.registry.discover_by_capability(message.capability)
        if not matches:
            raise AgentRoutingError(
                f"no agent supports capability: {message.capability}"
            )
        if len(matches) > 1:
            names = ", ".join(agent.name for agent in matches)
            raise AgentRoutingError(
                f"capability {message.capability} is ambiguous; choose one of: {names}"
            )
        return matches[0].name


class AgentCommunication:
    """High-level agent-to-agent communication framework."""

    def __init__(self, registry: AgentRegistry) -> None:
        self.registry = registry
        self.discovery = AgentDiscovery(registry)
        self.router = MessageRouter(registry)

    @classmethod
    def from_config(cls, path: str | Path) -> AgentCommunication:
        return cls(AgentRegistry.from_config(path))

    def send(self, message: AgentMessage) -> AgentResponse:
        """Route one message through the configured agent contracts."""
        return self.router.route(message)


__all__ = [
    "AgentCommunication",
    "AgentDiscovery",
    "AgentHandler",
    "AgentRoutingError",
    "MessageRouter",
]
