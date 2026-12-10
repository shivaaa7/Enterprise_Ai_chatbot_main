"""Writer Agent for converting research evidence into executive Markdown reports."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

from research_assistant.citations import CitationManager
from research_assistant.logger import get_logger, log_event
from research_assistant.models import (
    ConfidenceScore,
    ReportOutput,
    ResearchFindings,
    SourceReference,
)
from research_assistant.vectorstore import deduplicate_documents

from . import report_synthesis
from .writer_schemas import WriterInput, WriterOutput

LOGGER = get_logger("agents.writer")
_SECTION_NAMES = (
    "Executive Summary",
    "Market Analysis",
    "Competitor Analysis",
    "Sales Insights",
    "Pricing Insights",
    "Risk Assessment",
    "Recommendations",
    "References",
)


class WriterAgent:
    """Create quantified, source-linked executive reports from structured findings."""

    def __init__(self, *, configure_logging: bool = True) -> None:
        if configure_logging:
            LOGGER.setLevel(logging.INFO)

    def run(self, request: WriterInput | ResearchFindings | dict[str, Any]) -> WriterOutput:
        """Render research findings as a validated report and Markdown document."""
        validated = self._validate_request(request)
        findings = _deduplicate_findings(validated.findings)
        citation_manager = CitationManager()
        citations = citation_manager.from_findings(findings)
        log_event(LOGGER, "report.generation.started", source_count=len(citations))
        sections = self._build_sections(findings, citations, citation_manager)
        if validated.revision_comments:
            sections["Risk Assessment"] += (
                "\n\n### Reviewer Revision\n"
                f"Revision request addressed: {validated.revision_comments}"
            )
        report = ReportOutput(
            request_id=findings.request_id,
            title=validated.title,
            executive_summary=sections["Executive Summary"],
            sections=sections,
            recommendations=report_synthesis.recommendations(findings, citations),
            sources=citations,
            confidence_score=_resolved_confidence(findings),
        )
        markdown = self._render_markdown(report)
        log_event(
            LOGGER,
            "report.generation.completed",
            section_count=len(sections),
            source_count=len(citations),
        )
        return WriterOutput(report=report, markdown=markdown)

    @staticmethod
    def _validate_request(
        request: WriterInput | ResearchFindings | dict[str, Any],
    ) -> WriterInput:
        if isinstance(request, WriterInput):
            return request
        if isinstance(request, ResearchFindings):
            return WriterInput(findings=request)
        return WriterInput.model_validate(request)

    @staticmethod
    def _build_sections(
        findings: ResearchFindings,
        citations: list[SourceReference],
        citation_manager: CitationManager,
    ) -> dict[str, str]:
        return report_synthesis.build_sections(
            findings,
            citations,
            citation_manager.render(citations),
        )

    @staticmethod
    def summarize_market_findings(findings: ResearchFindings) -> str:
        """Synthesize attributable web and RAG evidence into market findings."""
        return report_synthesis.market_section(
            findings, CitationManager().from_findings(findings)
        )

    @staticmethod
    def summarize_competitor_findings(findings: ResearchFindings) -> str:
        """Rank competitor evidence and summarize material threats."""
        return report_synthesis.competitor_section(
            findings, CitationManager().from_findings(findings)
        )

    @staticmethod
    def summarize_sales_findings(findings: ResearchFindings) -> str:
        """Turn validated SQL and CSV evidence into quantified sales insights."""
        return report_synthesis.sales_section(
            findings, CitationManager().from_findings(findings)
        )

    @staticmethod
    def _recommendations(findings: ResearchFindings) -> list[str]:
        """Return backward-compatible evidence-driven recommendations."""
        citations = CitationManager().from_findings(findings)
        return report_synthesis.recommendations(findings, citations)

    @staticmethod
    def _render_markdown(report: ReportOutput) -> str:
        lines = [f"# {report.title}", ""]
        for name in _SECTION_NAMES:
            lines.extend((f"## {name}", report.sections[name], ""))
        return "\n".join(lines).strip() + "\n"


def _deduplicate_findings(findings: ResearchFindings) -> ResearchFindings:
    unique = deduplicate_documents(
        [Document(page_content=value) for value in findings.key_findings],
        limit=len(findings.key_findings),
    )
    return findings.model_copy(
        update={"key_findings": [document.page_content for document in unique]}
    )


def _resolved_confidence(findings: ResearchFindings) -> ConfidenceScore:
    return findings.confidence_score or ConfidenceScore(
        score=findings.confidence,
        explanation=(
            "A legacy confidence value was supplied without component-level evidence details."
        ),
    )


def summarize_market_findings(findings: ResearchFindings) -> str:
    """Public helper for deterministic market synthesis."""
    return WriterAgent.summarize_market_findings(findings)


def summarize_competitor_findings(findings: ResearchFindings) -> str:
    """Public helper for deterministic competitor synthesis."""
    return WriterAgent.summarize_competitor_findings(findings)


def summarize_sales_findings(findings: ResearchFindings) -> str:
    """Public helper for deterministic sales synthesis."""
    return WriterAgent.summarize_sales_findings(findings)


__all__ = [
    "WriterAgent",
    "summarize_competitor_findings",
    "summarize_market_findings",
    "summarize_sales_findings",
]
