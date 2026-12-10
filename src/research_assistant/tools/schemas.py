"""Pydantic contracts for agent tools."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import Field

from research_assistant.competitor_analysis import CompetitorAnalysis
from research_assistant.models import (
    MemoryEntry,
    MemoryMessage,
    MemoryRecall,
    ProductPerformance,
    ReportMemory,
    ReportOutput,
    SalesAnalysis,
    SourceReference,
    SQLResult,
    StrictModel,
    TextToSQLResponse,
)


class WebResearchInput(StrictModel):
    """Input for web research."""

    query: str = Field(min_length=1, max_length=10_000)
    urls: list[str] = Field(default_factory=list, max_length=10)
    max_results: int = Field(default=5, ge=1, le=10)


class WebResearchOutput(StrictModel):
    """One normalized external research result."""

    source: str = Field(min_length=1, max_length=1_000)
    title: str = Field(min_length=1, max_length=1_000)
    summary: str = Field(min_length=1, max_length=10_000)
    url: str = Field(min_length=1, max_length=2_000)


class KnowledgeBaseInput(StrictModel):
    """Input for enterprise knowledge-base retrieval."""

    query: str = Field(min_length=1, max_length=10_000)
    limit: int = Field(default=5, ge=1, le=5)


class KnowledgeBaseDocument(StrictModel):
    """Retrieved knowledge-base chunk."""

    content: str = Field(min_length=1, max_length=20_000)
    source: SourceReference
    retrieval_score: float = Field(default=0.0, ge=-1.0, le=1.0)


class KnowledgeBaseOutput(StrictModel):
    """Structured knowledge-base retrieval result."""

    query: str = Field(min_length=1, max_length=10_000)
    documents: list[KnowledgeBaseDocument] = Field(default_factory=list)


class CompetitorAnalysisInput(StrictModel):
    """Input for structured competitor and pricing analysis."""

    query: str = Field(default="", max_length=10_000)


class CompetitorAnalysisToolOutput(StrictModel):
    """Structured output returned by the competitor analysis tool."""

    analyses: list[CompetitorAnalysis] = Field(default_factory=list)
    records_processed: int = Field(ge=0)
    competitors_loaded: bool
    pricing_loaded: bool


class SalesAnalysisInput(StrictModel):
    """Input for structured quarterly sales analysis."""

    question: str = Field(min_length=1, max_length=10_000)


class SalesAnalysisToolOutput(StrictModel):
    """Validated SQL evidence and business insights for sales performance."""

    analyses: list[SalesAnalysis] = Field(default_factory=list)
    sql_results: list[SQLResult] = Field(default_factory=list)
    top_products: list[str] = Field(default_factory=list)
    product_performance: list[ProductPerformance] = Field(default_factory=list)
    total_revenue: float = Field(default=0.0, ge=0.0)
    best_quarter: str | None = None
    revenue_trend: str = Field(min_length=1)
    records_processed: int = Field(ge=0)
    csv_loaded: bool
    database_loaded: bool


class SQLToolInput(StrictModel):
    """Input for the safe Text-to-SQL tool."""

    question: str = Field(min_length=1, max_length=10_000)


class SQLToolOutput(StrictModel):
    """Structured safe SQL result."""

    result: TextToSQLResponse
    sales_analysis: SalesAnalysisToolOutput | None = None


class MemoryToolInput(StrictModel):
    """Input for episodic and semantic memory operations."""

    operation: Literal["recall", "save_message", "save_fact", "save_report"]
    session_id: str = Field(min_length=1, max_length=200)
    user_id: str = Field(min_length=1, max_length=200)
    query: str | None = Field(default=None, max_length=10_000)
    content: str | None = Field(default=None, max_length=100_000)
    role: Literal["user", "assistant", "system"] | None = None
    title: str | None = Field(default=None, max_length=500)
    report_id: UUID | None = None
    message_limit: int = Field(default=50, ge=1, le=200)
    result_limit: int = Field(default=10, ge=1, le=100)


class MemoryToolOutput(StrictModel):
    """Structured memory operation result."""

    operation: Literal["recall", "save_message", "save_fact", "save_report"]
    recall: MemoryRecall | None = None
    message: MemoryMessage | None = None
    entry: MemoryEntry | None = None
    report: ReportMemory | None = None


class ReportToolInput(StrictModel):
    """Input for report assembly and optional report-memory persistence."""

    title: str = Field(min_length=1, max_length=500)
    executive_summary: str = Field(min_length=1, max_length=20_000)
    sections: dict[str, str] = Field(min_length=1)
    recommendations: list[str] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    request_id: int | None = Field(default=None, ge=1)
    session_id: str | None = Field(default=None, max_length=200)
    user_id: str | None = Field(default=None, max_length=200)
    persist: bool = False


class ReportToolOutput(StrictModel):
    """Structured report result."""

    report: ReportOutput
    persisted: bool = False


__all__ = [
    "KnowledgeBaseDocument",
    "KnowledgeBaseInput",
    "KnowledgeBaseOutput",
    "CompetitorAnalysisInput",
    "CompetitorAnalysisToolOutput",
    "MemoryToolInput",
    "MemoryToolOutput",
    "ReportToolInput",
    "ReportToolOutput",
    "SalesAnalysisInput",
    "SalesAnalysisToolOutput",
    "SQLToolInput",
    "SQLToolOutput",
    "WebResearchInput",
    "WebResearchOutput",
]
