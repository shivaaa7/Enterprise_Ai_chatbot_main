import json
import logging
from pathlib import Path

import pytest

from research_assistant.communication import (
    AgentCommunication,
    AgentDescriptor,
    AgentMessage,
    AgentMessageStatus,
    AgentRegistry,
    AgentRegistryError,
    AgentRoutingError,
    MessageRouter,
)

REGISTRY = Path(__file__).parents[1] / "data" / "documents" / "agent_registry.json"


def test_registry_loads_requested_agents_and_capabilities() -> None:
    registry = AgentRegistry.from_config(REGISTRY)

    assert registry.names() == (
        "ApprovalAgent",
        "EvaluationAgent",
        "ResearchAgent",
        "SafetyAgent",
        "SupervisorAgent",
        "WriterAgent",
    )
    assert [agent.name for agent in registry.discover_by_capability("safety")] == [
        "SafetyAgent"
    ]
    assert registry.capabilities.find("RAG") == ("ResearchAgent",)


def test_registry_rejects_duplicate_agents() -> None:
    registry = AgentRegistry()
    descriptor = AgentDescriptor(name="ResearchAgent", capabilities=["research"])
    registry.register(descriptor)

    with pytest.raises(AgentRegistryError, match="already registered"):
        registry.register(descriptor)


def test_router_routes_explicit_and_capability_messages() -> None:
    registry = AgentRegistry(
        [
            AgentDescriptor(name="ResearchAgent", capabilities=["research"]),
            AgentDescriptor(name="EvaluationAgent", capabilities=["evaluation"]),
        ]
    )
    router = MessageRouter(registry)
    router.register_handler("ResearchAgent", lambda message: {"answer": "evidence"})
    router.register_handler("EvaluationAgent", lambda message: {"score": 0.9})

    explicit = router.route(
        AgentMessage(sender="ApprovalAgent", recipient="ResearchAgent", capability="research")
    )
    discovered = router.route(
        AgentMessage(sender="ResearchAgent", capability="evaluation", payload={"answer": "x"})
    )

    assert explicit.status is AgentMessageStatus.COMPLETED
    assert explicit.payload == {"answer": "evidence"}
    assert discovered.agent == "EvaluationAgent"
    assert discovered.payload == {"score": 0.9}
    assert discovered.correlation_id != explicit.correlation_id


def test_router_returns_failed_contract_when_handler_errors() -> None:
    registry = AgentRegistry(
        [AgentDescriptor(name="SafetyAgent", capabilities=["safety"])]
    )
    router = MessageRouter(registry)
    router.register_handler("SafetyAgent", lambda message: 1 / 0)

    response = router.route(
        AgentMessage(sender="ResearchAgent", recipient="SafetyAgent", capability="safety")
    )

    assert response.status is AgentMessageStatus.FAILED
    assert response.error == "agent handler failed"


def test_router_rejects_ambiguous_capability_and_missing_handler() -> None:
    registry = AgentRegistry(
        [
            AgentDescriptor(name="SafetyAgent", capabilities=["safety"]),
            AgentDescriptor(name="ApprovalAgent", capabilities=["safety"]),
        ]
    )
    router = MessageRouter(registry)

    with pytest.raises(AgentRoutingError, match="ambiguous"):
        router.route(AgentMessage(sender="ResearchAgent", capability="safety"))

    with pytest.raises(AgentRoutingError, match="no handler"):
        router.route(
            AgentMessage(sender="ResearchAgent", recipient="SafetyAgent", capability="safety")
        )


def test_framework_exposes_discovery_and_communication_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="research_assistant.agents.communication")
    framework = AgentCommunication.from_config(REGISTRY)
    framework.router.register_handler("SafetyAgent", lambda message: {"allowed": True})

    response = framework.send(
        AgentMessage(sender="ResearchAgent", capability="safety", payload={"text": "hello"})
    )

    assert framework.discovery.find(name="SafetyAgent")[0].name == "SafetyAgent"
    assert response.payload == {"allowed": True}
    events = [json.loads(record.message)["event"] for record in caplog.records]
    assert "agent.message.sent" in events
    assert "agent.message.received" in events
