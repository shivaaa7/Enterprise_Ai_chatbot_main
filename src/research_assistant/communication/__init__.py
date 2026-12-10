"""Agent-to-agent registry, discovery, contracts, and routing framework."""

from .registry import AgentRegistry, AgentRegistryError, CapabilityRegistry
from .routing import (
    AgentCommunication,
    AgentDiscovery,
    AgentHandler,
    AgentRoutingError,
    MessageRouter,
)
from .schemas import AgentDescriptor, AgentMessage, AgentMessageStatus, AgentResponse

__all__ = [
    "AgentCommunication",
    "AgentDescriptor",
    "AgentDiscovery",
    "AgentHandler",
    "AgentMessage",
    "AgentMessageStatus",
    "AgentRegistry",
    "AgentRegistryError",
    "AgentResponse",
    "AgentRoutingError",
    "CapabilityRegistry",
    "MessageRouter",
]
