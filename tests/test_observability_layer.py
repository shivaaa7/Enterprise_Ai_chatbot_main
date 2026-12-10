from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from research_assistant.governance import GovernanceAPI
from research_assistant.logger import log_event, redact_sensitive, set_event_sink
from research_assistant.observability import (
    JSONLAuditStore,
    LangSmithPublisher,
    ObservabilityEvent,
    ObservabilityEventType,
    ObservabilityService,
)
from research_assistant.observability.schemas import GovernanceEventQuery


def test_tracks_all_governance_event_types_and_dashboard() -> None:
    service = ObservabilityService()
    for event_type in ObservabilityEventType:
        service.track(event_type, f"{event_type.value}.completed", success=True, score=0.8)

    dashboard = GovernanceAPI(service).get_dashboard()
    assert dashboard.total_events == 6
    assert dashboard.counts.agent == 1
    assert dashboard.counts.mcp == 1
    assert dashboard.counts.a2a == 1
    assert dashboard.counts.evaluation == 1
    assert dashboard.counts.safety == 1
    assert dashboard.counts.hallucination == 1
    assert dashboard.average_evaluation_score == 0.8


def test_logger_sink_redacts_sensitive_values() -> None:
    service = ObservabilityService()
    service.install_logger_sink()
    try:
        log_event(
            logging.getLogger("test"),
            "mcp.call",
            api_key="sk-secret-value",
            query="safe",
        )
        event = service.events()[0]
        assert event.payload["api_key"] == "[REDACTED]"
        assert event.payload["query"] == "safe"
    finally:
        set_event_sink(None)


def test_jsonl_audit_persists_redacted_correlated_events(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    service = ObservabilityService(audit_store=JSONLAuditStore(path))

    event = service.track(
        ObservabilityEventType.MCP,
        "mcp.call",
        payload={"api_key": "sk-secret-value", "tool": "guardrails"},
    )
    restarted = ObservabilityService(audit_store=JSONLAuditStore(path))

    assert event.correlation_id is not None
    assert restarted.events()[0].correlation_id == event.correlation_id
    assert restarted.events()[0].payload["api_key"] == "[REDACTED]"


def test_publisher_is_optional_and_failure_safe() -> None:
    publisher = LangSmithPublisher(client=None)
    service = ObservabilityService(publisher=publisher)
    assert publisher.enabled is False
    service.track(ObservabilityEventType.AGENT, "agent.started")


def test_dashboard_and_event_contracts_reject_invalid_values() -> None:
    service = ObservabilityService()
    with pytest.raises(ValidationError):
        service.track(ObservabilityEventType.EVALUATION, "evaluation.bad", score=1.1)
    with pytest.raises(ValidationError):
        service.track(ObservabilityEventType.AGENT, "")


def test_redaction_handles_nested_values() -> None:
    value = redact_sensitive({"credentials": {"token": "do-not-store"}, "items": ["safe"]})
    assert value == {"credentials": {"token": "[REDACTED]"}, "items": ["safe"]}


def test_structured_logs_populate_scores_and_safety_violations() -> None:
    service = ObservabilityService()
    service.install_logger_sink()
    try:
        logger = logging.getLogger("test.observability")
        log_event(logger, "evaluation.completed", pass_rate=0.9, hallucination_score=0.85)
        log_event(logger, "safety.decision", action="block", finding_count=1)
        log_event(logger, "mcp.client.tool_invoked", tool="guardrails", is_error=False)
        log_event(logger, "a2a.message.sent", recipient="ResearchAgent")

        dashboard = GovernanceAPI(service).get_dashboard()
        assert dashboard.average_evaluation_score == 0.9
        assert dashboard.average_hallucination_score == 0.85
        assert dashboard.safety_violations == 1
        assert dashboard.counts.mcp == 1
        assert dashboard.counts.a2a == 1
    finally:
        set_event_sink(None)


def test_governance_query_filters_and_limits_events() -> None:
    service = ObservabilityService()
    api = GovernanceAPI(service)
    api.record_event(
        ObservabilityEvent(
            event_type=ObservabilityEventType.AGENT, name="agent.one", actor="agent-a"
        )
    )
    api.record_event(
        ObservabilityEvent(
            event_type=ObservabilityEventType.AGENT, name="agent.two", actor="agent-b"
        )
    )

    events = api.list_events(query=GovernanceEventQuery(actor="agent-a", limit=1))

    assert [event.name for event in events] == ["agent.one"]


def test_langsmith_publisher_forwards_score_and_success() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.runs: list[dict[str, object]] = []

        def create_run(self, **kwargs: object) -> None:
            self.runs.append(kwargs)

    client = FakeClient()
    publisher = LangSmithPublisher(client=client)
    ObservabilityService(publisher=publisher).track(
        ObservabilityEventType.HALLUCINATION,
        "hallucination.score",
        score=0.1,
        success=True,
    )

    assert client.runs[0]["outputs"] == {"success": True, "score": 0.1}
