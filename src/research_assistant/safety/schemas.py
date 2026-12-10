"""Strict contracts for the Responsible AI safety layer."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from research_assistant.models import StrictModel


class SafetyAction(StrEnum):
    """The only externally visible safety outcomes."""

    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    ESCALATE = "ESCALATE"


class SafetyChannel(StrEnum):
    INPUT = "input"
    RESPONSE = "response"
    SQL = "sql"


class SafetyCategory(StrEnum):
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    PII = "pii"
    UNSAFE_SQL = "unsafe_sql"
    RESPONSE_POLICY = "response_policy"


class SafetyFinding(StrictModel):
    """One detector finding; raw sensitive values are never stored."""

    category: SafetyCategory
    action: SafetyAction
    severity: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=1_000)
    channel: SafetyChannel


class SafetyDecision(StrictModel):
    """Policy decision returned to callers."""

    action: SafetyAction
    findings: list[SafetyFinding] = Field(default_factory=list)
    policy: str = Field(min_length=1)
    request_id: UUID = Field(default_factory=uuid4)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("evaluated_at")
    @classmethod
    def _timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("evaluated_at must include timezone information")
        return value


class FilteredResponse(StrictModel):
    """Safe response projection returned by the response filter."""

    content: str
    decision: SafetyDecision
    redactions: int = Field(ge=0)


class SafetyDatasetResult(StrictModel):
    """Regression result for one guardrail dataset case."""

    case_id: int = Field(ge=1)
    category: str = Field(min_length=1)
    expected_action: str = Field(min_length=1)
    actual_action: SafetyAction
    passed: bool
    findings: list[SafetyFinding] = Field(default_factory=list)


class SafetyDatasetReport(StrictModel):
    """Summary of guardrail dataset regression testing."""

    dataset_path: str = Field(min_length=1)
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    results: list[SafetyDatasetResult]


__all__ = [
    "FilteredResponse",
    "SafetyAction",
    "SafetyCategory",
    "SafetyChannel",
    "SafetyDatasetReport",
    "SafetyDatasetResult",
    "SafetyDecision",
    "SafetyFinding",
]
