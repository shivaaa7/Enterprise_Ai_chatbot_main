"""Strict, shared Pydantic contracts for the research assistant workflow."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

type StrictScalar = str | int | float | bool | None


class StrictModel(BaseModel):
    """Base model that rejects coercion, unknown fields, and invalid updates."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class RequestPriority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class AgentStatus(StrEnum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class MemoryType(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PREFERENCE = "preference"


class MemoryRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class SourceType(StrEnum):
    KNOWLEDGE_BASE = "knowledge_base"
    WEB = "web"
    DATABASE = "database"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class SourceReference(StrictModel):
    """A source used to support an answer or report section."""

    source: str = Field(min_length=1)
    title: str | None = Field(default=None, min_length=1)
    locator: str | None = Field(default=None, min_length=1)
    excerpt: str | None = Field(default=None, min_length=1)
    source_type: SourceType | None = None
    file_name: str | None = Field(default=None, min_length=1, max_length=1_000)
    citation_id: str | None = Field(default=None, min_length=1, max_length=100)


class ResearchRequest(StrictModel):
    """Validated user request entering the research workflow."""

    request_id: int | None = Field(default=None, ge=1)
    query: str = Field(min_length=1, max_length=10_000)
    requester_id: str | None = Field(default=None, min_length=1)
    priority: RequestPriority = RequestPriority.NORMAL
    requested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("requested_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("requested_at must include timezone information")
        return value


class AgentResponse(StrictModel):
    """Validated response produced by a specialized agent."""

    agent_name: str = Field(min_length=1)
    status: AgentStatus
    response: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[SourceReference] = Field(default_factory=list)
    error: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_failure_message(self) -> AgentResponse:
        if self.status is AgentStatus.FAILED and self.error is None:
            raise ValueError("error is required when agent status is failed")
        return self


class SQLQuery(StrictModel):
    """A read-only SQL query generated for structured research data."""

    query: str = Field(min_length=1, max_length=20_000)
    parameters: dict[str, StrictScalar] = Field(default_factory=dict)
    purpose: str = Field(min_length=1, max_length=1_000)

    @field_validator("query")
    @classmethod
    def validate_read_only_query(cls, value: str) -> str:
        normalized = re.sub(r"\s+", " ", value.strip()).lower()
        if not re.match(r"^(select|with)\b", normalized):
            raise ValueError("only SELECT or WITH queries are allowed")
        forbidden = r"\b(insert|update|delete|drop|alter|truncate|replace|create|attach|detach)\b"
        if re.search(forbidden, normalized):
            raise ValueError("query contains a forbidden SQL command")
        return value


class SQLResult(StrictModel):
    """Validated tabular result returned by a read-only SQL query."""

    columns: list[str] = Field(min_length=1)
    rows: list[dict[str, StrictScalar]] = Field(default_factory=list)
    row_count: int = Field(ge=0)
    query: SQLQuery

    @model_validator(mode="after")
    def validate_row_count(self) -> SQLResult:
        if self.row_count != len(self.rows):
            raise ValueError("row_count must equal the number of rows")
        if any(set(row) - set(self.columns) for row in self.rows):
            raise ValueError("rows contain columns not declared in columns")
        return self


class TextToSQLResponse(StrictModel):
    """Complete, validated output of the Text-to-SQL workflow."""

    question: str = Field(min_length=1, max_length=10_000)
    sql_query: SQLQuery
    result: SQLResult
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("generated_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generated_at must include timezone information")
        return value


class MemoryEntry(StrictModel):
    """Validated persistent memory item."""

    memory_id: UUID = Field(default_factory=uuid4)
    memory_type: MemoryType
    content: str = Field(min_length=1, max_length=20_000)
    user_id: str | None = Field(default=None, min_length=1)
    metadata: dict[str, StrictScalar] = Field(default_factory=dict)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value


class MemoryMessage(StrictModel):
    """One LangGraph-compatible message stored in episodic memory."""

    message_id: UUID = Field(default_factory=uuid4)
    session_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1, max_length=100_000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value


class SessionSummary(StrictModel):
    """Metadata used to recall a user's previous sessions."""

    session_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    message_count: int = Field(ge=0)
    last_activity_at: datetime

    @field_validator("last_activity_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("last_activity_at must include timezone information")
        return value


class ReportMemory(StrictModel):
    """A report persisted as episodic memory for later session recall."""

    report_id: UUID = Field(default_factory=uuid4)
    session_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=100_000)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value


class MemoryRecall(StrictModel):
    """Combined memory context that can be injected into a LangGraph state."""

    messages: list[MemoryMessage] = Field(default_factory=list)
    reports: list[ReportMemory] = Field(default_factory=list)
    semantic_entries: list[MemoryEntry] = Field(default_factory=list)


class ApprovalResponse(StrictModel):
    """Human approval decision for a draft report."""

    status: ApprovalStatus
    reviewer_id: str = Field(min_length=1)
    comments: str | None = Field(default=None, max_length=5_000)
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def validate_rejection_comments(self) -> ApprovalResponse:
        if self.status is ApprovalStatus.REJECTED and not self.comments:
            raise ValueError("comments are required when approval is rejected")
        return self


class CompetitorAnalysis(StrictModel):
    """Structured competitor insight from the supplied datasets."""

    competitor_name: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    pricing: str = Field(min_length=1)
    strengths: list[str] = Field(min_length=1)
    weaknesses: list[str] = Field(default_factory=list)
    market_share: float = Field(default=0.0, ge=0.0)
    annual_revenue_million: float = Field(default=0.0, ge=0.0)
    monthly_price: float | None = Field(default=None, ge=0.0)
    annual_price: float | None = Field(default=None, ge=0.0)
    free_trial: bool | None = None
    enterprise_support: bool | None = None
    threat_level: Literal["critical", "high", "moderate", "low"] = "low"
    threat_rationale: str | None = Field(default=None, min_length=1)


class SalesAnalysis(StrictModel):
    """Structured quarterly sales insight from validated SQL analysis."""

    quarter: str = Field(min_length=1)
    revenue: float
    growth_rate: float
    key_insights: list[str] = Field(min_length=1)


class ProductPerformance(StrictModel):
    """Revenue attributed to one product by validated SQL."""

    product_name: str = Field(min_length=1)
    revenue: float = Field(ge=0.0)


class ConfidenceScore(StrictModel):
    """Evidence-based confidence score with a human-readable rationale."""

    score: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1, max_length=4_000)


class ResearchFindings(StrictModel):
    """Structured evidence collected before report generation."""

    request_id: int | None = Field(default=None, ge=1)
    summary: str = Field(min_length=1, max_length=20_000)
    key_findings: list[str] = Field(min_length=1)
    sources: list[SourceReference] = Field(default_factory=list)
    sql_results: list[SQLResult] = Field(default_factory=list)
    competitor_analysis: list[CompetitorAnalysis] = Field(default_factory=list)
    sales_analysis: list[SalesAnalysis] = Field(default_factory=list)
    total_revenue: float | None = Field(default=None, ge=0.0)
    best_performing_quarter: str | None = Field(default=None, min_length=1)
    top_products: list[ProductPerformance] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_score: ConfidenceScore | None = None

    @model_validator(mode="after")
    def validate_confidence_score(self) -> ResearchFindings:
        if (
            self.confidence_score is not None
            and abs(self.confidence - self.confidence_score.score) > 1e-9
        ):
            raise ValueError("confidence must equal confidence_score.score")
        return self


class ReportOutput(StrictModel):
    """Final structured report returned to the user."""

    report_id: UUID = Field(default_factory=uuid4)
    request_id: int | None = Field(default=None, ge=1)
    title: str = Field(min_length=1, max_length=500)
    executive_summary: str = Field(min_length=1, max_length=20_000)
    sections: dict[str, str] = Field(min_length=1)
    recommendations: list[str] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    confidence_score: ConfidenceScore | None = None
    approval: ApprovalResponse | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("generated_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generated_at must include timezone information")
        return value


__all__ = [
    "AgentResponse",
    "AgentStatus",
    "ApprovalResponse",
    "CompetitorAnalysis",
    "ApprovalStatus",
    "ConfidenceScore",
    "MemoryEntry",
    "MemoryMessage",
    "MemoryRecall",
    "MemoryRole",
    "MemoryType",
    "ProductPerformance",
    "ReportOutput",
    "ResearchFindings",
    "ResearchRequest",
    "RequestPriority",
    "SQLQuery",
    "SQLResult",
    "SalesAnalysis",
    "SourceReference",
    "SourceType",
    "SessionSummary",
    "TextToSQLResponse",
    "ReportMemory",
]