"""Pydantic contracts for the Writer Agent."""

from __future__ import annotations

from pydantic import Field

from research_assistant.models import ReportOutput, ResearchFindings, StrictModel


class WriterInput(StrictModel):
    """Research evidence supplied to the report writer."""

    findings: ResearchFindings
    title: str = Field(default="Executive Research Report", max_length=500)
    revision_comments: str | None = Field(default=None, min_length=1, max_length=5_000)


class WriterOutput(StrictModel):
    """Validated report object and its Markdown rendering."""

    report: ReportOutput
    markdown: str = Field(min_length=1, max_length=100_000)


__all__ = ["WriterInput", "WriterOutput"]
