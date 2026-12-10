"""Pydantic contracts for the Supervisor Agent."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from research_assistant.models import StrictModel

ResearchTool = Literal[
    "web_research",
    "knowledge_base",
    "competitor_analysis_tool",
    "sql",
    "sales_analysis_tool",
]


class SupervisorInput(StrictModel):
    """User request and workflow state used for routing."""

    query: str = Field(min_length=1, max_length=10_000)
    research_complete: bool = False
    report_ready: bool = False
    approval_complete: bool = False


class SupervisorOutput(StrictModel):
    """Validated routing decision and execution plan."""

    next_agent: Literal["researcher", "writer", "approval", "end"]
    task_plan: list[str] = Field(min_length=1, max_length=20)
    required_tools: list[ResearchTool] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=2_000)

    @property
    def plan(self) -> list[str]:
        """Backward-compatible alias for the canonical task plan."""
        return self.task_plan


__all__ = ["ResearchTool", "SupervisorInput", "SupervisorOutput"]
