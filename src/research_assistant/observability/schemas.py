"""Strict, provider-neutral contracts for governance telemetry."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from research_assistant.models import StrictModel, StrictScalar

type TelemetryValue = StrictScalar | list[StrictScalar] | dict[str, StrictScalar]


class ObservabilityEventType(StrEnum):
    AGENT = "agent"
    MCP = "mcp"
    A2A = "a2a"
    EVALUATION = "evaluation"
    SAFETY = "safety"
    HALLUCINATION = "hallucination"


class ObservabilityEvent(StrictModel):
    """One redacted, immutable observation emitted by an application boundary."""

    event_id: UUID = Field(default_factory=uuid4)
    event_type: ObservabilityEventType
    name: str = Field(min_length=1, max_length=200)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    correlation_id: UUID = Field(default_factory=uuid4)
    actor: str | None = Field(default=None, min_length=1, max_length=200)
    success: bool | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    payload: dict[str, TelemetryValue] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include timezone information")
        return value


class EventCounts(StrictModel):
    """Counts grouped by tracked telemetry type."""

    agent: int = Field(default=0, ge=0)
    mcp: int = Field(default=0, ge=0)
    a2a: int = Field(default=0, ge=0)
    evaluation: int = Field(default=0, ge=0)
    safety: int = Field(default=0, ge=0)
    hallucination: int = Field(default=0, ge=0)


class GovernanceDashboard(StrictModel):
    """Provider-neutral dashboard projection for operator and compliance views."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_events: int = Field(default=0, ge=0)
    counts: EventCounts
    average_evaluation_score: float | None = Field(default=None, ge=0.0, le=1.0)
    average_hallucination_score: float | None = Field(default=None, ge=0.0, le=1.0)
    safety_violations: int = Field(default=0, ge=0)
    failed_events: int = Field(default=0, ge=0)
    langsmith_enabled: bool = False


class GovernanceEventQuery(StrictModel):
    """Validated filters for governance event queries."""

    event_type: ObservabilityEventType | None = None
    actor: str | None = Field(default=None, min_length=1, max_length=200)
    success: bool | None = None
    limit: int = Field(default=100, ge=1, le=10_000)
    newest_first: bool = True


__all__ = [
    "EventCounts",
    "GovernanceDashboard",
    "GovernanceEventQuery",
    "ObservabilityEvent",
    "ObservabilityEventType",
    "TelemetryValue",
]
