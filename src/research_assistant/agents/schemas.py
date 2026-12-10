"""Pydantic contracts for specialized research agents."""

from __future__ import annotations

from pydantic import Field

from research_assistant.models import (
    CompetitorAnalysis,
    MemoryRecall,
    ResearchFindings,
    SalesAnalysis,
    StrictModel,
)
from research_assistant.tools.schemas import (
    KnowledgeBaseOutput,
    SQLToolOutput,
    WebResearchOutput,
)

from .supervisor_schemas import ResearchTool


class ResearcherInput(StrictModel):
    """Research question provided to the Researcher Agent."""

    query: str = Field(min_length=1, max_length=10_000)
    request_id: int | None = Field(default=None, ge=1)
    web_result_limit: int = Field(default=5, ge=1, le=10)
    knowledge_base_limit: int = Field(default=5, ge=1, le=5)
    required_tools: list[ResearchTool] | None = None
    memory_context: MemoryRecall | None = None


class ResearcherOutput(StrictModel):
    """Combined evidence returned by the Researcher Agent."""

    findings: ResearchFindings
    web_research: list[WebResearchOutput] | None = None
    knowledge_base: KnowledgeBaseOutput | None = None
    sql: SQLToolOutput | None = None
    competitor_analysis: list[CompetitorAnalysis] = Field(default_factory=list)
    sales_analysis: list[SalesAnalysis] = Field(default_factory=list)
    completed_tools: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    required_tools: list[ResearchTool] | None = None


__all__ = ["ResearcherInput", "ResearcherOutput"]
