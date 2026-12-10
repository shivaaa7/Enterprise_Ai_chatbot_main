"""Agent and capability registries backed by the agent manifest."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from research_assistant.data_ingestion import load_agent_registry

from .schemas import AgentDescriptor


class AgentRegistryError(ValueError):
    """Raised when an agent registry operation is invalid."""


class CapabilityRegistry:
    """Index capabilities to agent names for deterministic discovery."""

    def __init__(self) -> None:
        self._agents_by_capability: dict[str, set[str]] = {}

    def add(self, descriptor: AgentDescriptor) -> None:
        for capability in descriptor.capabilities:
            self._agents_by_capability.setdefault(capability, set()).add(descriptor.name)

    def remove(self, descriptor: AgentDescriptor) -> None:
        for capability in descriptor.capabilities:
            agents = self._agents_by_capability.get(capability)
            if agents is None:
                continue
            agents.discard(descriptor.name)
            if not agents:
                del self._agents_by_capability[capability]

    def find(self, capability: str) -> tuple[str, ...]:
        """Return agent names supporting a capability in sorted order."""
        return tuple(sorted(self._agents_by_capability.get(capability.lower(), set())))

    def capabilities(self) -> tuple[str, ...]:
        return tuple(sorted(self._agents_by_capability))


class AgentRegistry:
    """Registry of discoverable agents loaded from ``agent_registry.json``."""

    def __init__(self, descriptors: Iterable[AgentDescriptor] = ()) -> None:
        self._agents: dict[str, AgentDescriptor] = {}
        self.capabilities = CapabilityRegistry()
        for descriptor in descriptors:
            self.register(descriptor)

    @classmethod
    def from_config(cls, path: str | Path) -> AgentRegistry:
        """Load and validate the agent registry manifest."""
        config = load_agent_registry(path)
        return cls(AgentDescriptor.model_validate(agent.model_dump()) for agent in config.agents)

    def register(self, descriptor: AgentDescriptor) -> None:
        if descriptor.name in self._agents:
            raise AgentRegistryError(f"agent already registered: {descriptor.name}")
        self._agents[descriptor.name] = descriptor
        self.capabilities.add(descriptor)

    def get(self, name: str) -> AgentDescriptor:
        try:
            return self._agents[name]
        except KeyError as exc:
            raise AgentRegistryError(f"unknown agent: {name}") from exc

    def discover_agents(self) -> tuple[AgentDescriptor, ...]:
        """Return all registered agents in deterministic order."""
        return tuple(self._agents[name] for name in sorted(self._agents))

    def discover_by_capability(self, capability: str) -> tuple[AgentDescriptor, ...]:
        """Return agents that advertise ``capability``."""
        return tuple(self.get(name) for name in self.capabilities.find(capability))

    def names(self) -> tuple[str, ...]:
        return tuple(agent.name for agent in self.discover_agents())

    def __len__(self) -> int:
        return len(self._agents)


__all__ = ["AgentRegistry", "AgentRegistryError", "CapabilityRegistry"]
