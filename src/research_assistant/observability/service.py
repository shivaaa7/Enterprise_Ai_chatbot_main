"""Dependency-injected telemetry collection with optional LangSmith forwarding."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from threading import RLock
from typing import Protocol, cast
from uuid import UUID, uuid4

from research_assistant.config.settings import PROJECT_ROOT
from research_assistant.logger import get_logger, redact_sensitive, set_event_sink

from .audit import JSONLAuditStore
from .schemas import (
    EventCounts,
    GovernanceDashboard,
    ObservabilityEvent,
    ObservabilityEventType,
    TelemetryValue,
)

LOGGER = get_logger("observability")
_default_service: ObservabilityService | None = None


class TracePublisher(Protocol):
    """Minimal interface required by an optional tracing provider."""

    def publish(self, event: ObservabilityEvent) -> None:
        """Publish one event without changing application behavior."""


class LangSmithClient(Protocol):
    """Narrow LangSmith client surface required by event publishing."""

    def create_run(self, **kwargs: object) -> object:
        """Create one trace run."""


class LangSmithPublisher:
    """Best-effort LangSmith publisher; construction never requires the SDK or a key."""

    def __init__(self, client: LangSmithClient | None = None) -> None:
        self.client = client
        if self.client is None:
            try:
                from langsmith import Client

                self.client = (
                    cast(LangSmithClient, Client())
                    if __import__("os").getenv("LANGCHAIN_API_KEY")
                    else None
                )
            except (ImportError, RuntimeError, ValueError):
                self.client = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def publish(self, event: ObservabilityEvent) -> None:
        if self.client is None:
            return
        try:
            create_run = self.client.create_run
            create_run(
                name=event.name,
                run_type="chain",
                inputs={"event_type": event.event_type.value, **event.payload},
                outputs={"success": event.success, "score": event.score},
                id=str(event.event_id),
            )
        except Exception as exc:  # provider outages must not affect workload execution
            LOGGER.warning("optional observability provider unavailable: %s", type(exc).__name__)


class ObservabilityService:
    """Thread-safe in-memory event store suitable for API projection and testing.

    A durable store can be injected later through the same ``record`` contract; no
    application component needs to depend on a provider SDK.
    """

    def __init__(
        self,
        publisher: TracePublisher | None = None,
        *,
        max_events: int = 10_000,
        audit_store: JSONLAuditStore | None = None,
    ) -> None:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        self.publisher = publisher
        self.max_events = max_events
        self.audit_store = audit_store
        self._events = list(audit_store.load(limit=max_events)) if audit_store else []
        self._lock = RLock()

    def install_logger_sink(self) -> None:
        """Capture existing structured application events without changing their APIs."""
        set_event_sink(self.record_log_event)

    def record(self, event: ObservabilityEvent) -> ObservabilityEvent:
        safe_event = ObservabilityEvent.model_validate(
            {**event.model_dump(), "payload": redact_sensitive(event.payload)}
        )
        with self._lock:
            self._events.append(safe_event)
            del self._events[:-self.max_events]
            if self.audit_store is not None:
                self.audit_store.append(safe_event)
        if self.publisher is not None:
            try:
                self.publisher.publish(safe_event)
            except Exception as exc:  # custom publishers are also fail-safe
                LOGGER.warning("observability publisher failed: %s", type(exc).__name__)
        return safe_event

    def track(
        self,
        event_type: ObservabilityEventType,
        name: str,
        *,
        payload: dict[str, TelemetryValue] | None = None,
        actor: str | None = None,
        correlation_id: UUID | None = None,
        success: bool | None = None,
        score: float | None = None,
    ) -> ObservabilityEvent:
        return self.record(
            ObservabilityEvent(
                event_type=event_type,
                name=name,
                payload=payload or {},
                actor=actor,
                correlation_id=correlation_id or uuid4(),
                success=success,
                score=score,
            )
        )

    def record_log_event(self, name: str, fields: dict[str, TelemetryValue]) -> None:
        event_type = _event_type_for_name(name)
        score = _score_from_fields(event_type, fields)
        success = _success_from_fields(event_type, fields)
        correlation_id = _correlation_id_from_fields(fields)
        self.record(
            ObservabilityEvent(
                event_type=event_type,
                name=name,
                payload=fields,
                correlation_id=correlation_id,
                score=score,
                success=success,
            )
        )
        hallucination_score = fields.get("hallucination_score")
        if (
            event_type is ObservabilityEventType.EVALUATION
            and isinstance(hallucination_score, (int, float))
            and 0.0 <= hallucination_score <= 1.0
        ):
            self.record(
                ObservabilityEvent(
                    event_type=ObservabilityEventType.HALLUCINATION,
                    name=f"{name}.hallucination",
                    payload={"source_event": name},
                    score=float(hallucination_score),
                )
            )

    def events(
        self, event_type: ObservabilityEventType | None = None
    ) -> tuple[ObservabilityEvent, ...]:
        with self._lock:
            events: Iterable[ObservabilityEvent] = tuple(self._events)
        if event_type is not None:
            events = (event for event in events if event.event_type is event_type)
        return tuple(events)

    def dashboard(self, *, langsmith_enabled: bool = False) -> GovernanceDashboard:
        events = self.events()
        counts = EventCounts()
        for event in events:
            setattr(counts, event.event_type.value, getattr(counts, event.event_type.value) + 1)
        eval_scores = [
            event.score
            for event in events
            if event.event_type is ObservabilityEventType.EVALUATION and event.score is not None
        ]
        hallucination_scores = [
            event.score
            for event in events
            if event.event_type is ObservabilityEventType.HALLUCINATION
            and event.score is not None
        ]
        return GovernanceDashboard(
            total_events=len(events),
            counts=counts,
            average_evaluation_score=_average(eval_scores),
            average_hallucination_score=_average(hallucination_scores),
            safety_violations=sum(
                event.success is False
                for event in events
                if event.event_type is ObservabilityEventType.SAFETY
            ),
            failed_events=sum(event.success is False for event in events),
            langsmith_enabled=langsmith_enabled,
        )


def _average(values: Sequence[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def _correlation_id_from_fields(fields: dict[str, TelemetryValue]) -> UUID:
    value = fields.get("correlation_id")
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            pass
    return uuid4()


def _event_type_for_name(name: str) -> ObservabilityEventType:
    prefix = name.split(".")[0].lower()
    mapping = {
        "agent": ObservabilityEventType.AGENT,
        "mcp": ObservabilityEventType.MCP,
        "a2a": ObservabilityEventType.A2A,
        "evaluation": ObservabilityEventType.EVALUATION,
        "safety": ObservabilityEventType.SAFETY,
        "hallucination": ObservabilityEventType.HALLUCINATION,
    }
    return mapping.get(prefix, ObservabilityEventType.AGENT)


def _score_from_fields(
    event_type: ObservabilityEventType, fields: dict[str, TelemetryValue]
) -> float | None:
    candidates = ("score", "pass_rate") if event_type is ObservabilityEventType.EVALUATION else (
        "score",
    )
    for key in candidates:
        value = fields.get(key)
        if isinstance(value, (int, float)) and 0.0 <= value <= 1.0:
            return float(value)
    return None


def _success_from_fields(
    event_type: ObservabilityEventType, fields: dict[str, TelemetryValue]
) -> bool | None:
    value = fields.get("success")
    if isinstance(value, bool):
        return value
    if event_type is ObservabilityEventType.SAFETY:
        action = fields.get("action")
        if isinstance(action, str):
            return action == "allow"
    return None


def configure_observability(
    publisher: TracePublisher | None = None,
    *,
    max_events: int = 10_000,
    audit_path: str | Path | None = None,
) -> ObservabilityService:
    """Create and install the process-wide structured-event collector."""
    global _default_service
    resolved_path = Path(
        audit_path
        or os.getenv("AUDIT_LOG_PATH", "")
        or PROJECT_ROOT / "data" / "sqlite" / "governance_audit.jsonl"
    )
    _default_service = ObservabilityService(
        publisher,
        max_events=max_events,
        audit_store=JSONLAuditStore(resolved_path),
    )
    _default_service.install_logger_sink()
    return _default_service


def get_observability_service() -> ObservabilityService | None:
    """Return the installed process-wide collector, if observability is initialized."""
    return _default_service


__all__ = [
    "LangSmithPublisher",
    "ObservabilityService",
    "TracePublisher",
    "configure_observability",
    "get_observability_service",
]
