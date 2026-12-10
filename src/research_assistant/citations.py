"""Reusable citation normalization, deduplication, categorization, and rendering."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from research_assistant.models import ResearchFindings, SourceReference, SourceType

_CATEGORY_ORDER = (
    SourceType.KNOWLEDGE_BASE,
    SourceType.DATABASE,
    SourceType.WEB,
)
_CATEGORY_TITLES = {
    SourceType.KNOWLEDGE_BASE: "Knowledge Base Sources",
    SourceType.DATABASE: "Database Sources",
    SourceType.WEB: "Web Sources",
}
_CITATION_PREFIXES = {
    SourceType.KNOWLEDGE_BASE: "KB",
    SourceType.DATABASE: "DB",
    SourceType.WEB: "WEB",
}
_DATABASE_SUFFIXES = {".csv", ".db", ".sqlite", ".sqlite3"}


class CitationManager:
    """Create stable, unique citations from all evidence used by a report."""

    def from_findings(self, findings: ResearchFindings) -> list[SourceReference]:
        """Collect explicit and inferred evidence sources from research findings."""
        sources = list(findings.sources)
        if findings.competitor_analysis:
            sources.extend(
                self.database_sources("competitors.csv", "pricing_comparison.csv")
            )
        if findings.sales_analysis:
            sources.extend(self.database_sources("sales.db", "quarterly_sales.csv"))
        elif findings.sql_results:
            sources.extend(self.database_sources("research_assistant.db"))
        return self.normalize(sources)

    def normalize(
        self, sources: Sequence[SourceReference]
    ) -> list[SourceReference]:
        """Normalize metadata, remove duplicate references, and assign citation IDs."""
        grouped: dict[SourceType, list[SourceReference]] = {
            source_type: [] for source_type in _CATEGORY_ORDER
        }
        seen: set[tuple[SourceType, str]] = set()
        for source in sources:
            normalized = self._normalize_source(source)
            source_type = normalized.source_type
            if source_type is None:
                continue
            key = (source_type, self._dedupe_value(normalized))
            if key in seen:
                continue
            seen.add(key)
            grouped[source_type].append(normalized)

        citations: list[SourceReference] = []
        for source_type in _CATEGORY_ORDER:
            prefix = _CITATION_PREFIXES[source_type]
            for index, source in enumerate(grouped[source_type], start=1):
                citations.append(
                    source.model_copy(
                        update={"citation_id": f"{prefix}-{index:03d}"}
                    )
                )
        return citations

    def render(self, citations: Sequence[SourceReference]) -> str:
        """Render citations under clean, deterministic category headings."""
        if not citations:
            return "No references were provided."
        sections: list[str] = []
        for source_type in _CATEGORY_ORDER:
            category = [
                citation
                for citation in citations
                if citation.source_type is source_type
            ]
            if not category:
                continue
            lines = [f"### {_CATEGORY_TITLES[source_type]}"]
            lines.extend(self._render_citation(citation) for citation in category)
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    @staticmethod
    def database_sources(*file_names: str) -> list[SourceReference]:
        """Create database citations for structured files used in analysis."""
        return [
            SourceReference(
                source=f"database:{file_name}",
                title=file_name,
                locator=file_name,
                source_type=SourceType.DATABASE,
                file_name=file_name,
            )
            for file_name in file_names
        ]

    def _normalize_source(self, source: SourceReference) -> SourceReference:
        source_type = source.source_type or self._infer_source_type(source)
        file_name = source.file_name or self._infer_file_name(source, source_type)
        title = source.title or file_name or source.source
        locator = source.locator or source.source
        return SourceReference(
            source=source.source,
            title=title,
            locator=locator,
            source_type=source_type,
            file_name=file_name,
        )

    @staticmethod
    def _infer_source_type(source: SourceReference) -> SourceType:
        locator = (source.locator or "").strip()
        if locator.startswith(("http://", "https://")):
            return SourceType.WEB
        suffix = Path(source.file_name or source.source).suffix.casefold()
        if suffix in _DATABASE_SUFFIXES or source.source.startswith("database:"):
            return SourceType.DATABASE
        return SourceType.KNOWLEDGE_BASE

    @staticmethod
    def _infer_file_name(
        source: SourceReference, source_type: SourceType
    ) -> str:
        value = source.locator or source.source
        if source_type is SourceType.WEB:
            parsed = urlparse(value)
            return parsed.netloc.casefold() or source.source
        local_value = value.split("#", maxsplit=1)[0].split("?", maxsplit=1)[0]
        name = Path(local_value).name or Path(source.source).name
        return name or source.source

    @staticmethod
    def _dedupe_value(source: SourceReference) -> str:
        if source.source_type is SourceType.WEB:
            parsed = urlparse(source.locator or source.source)
            normalized = parsed._replace(fragment="", query="")
            return urlunparse(normalized).rstrip("/").casefold()
        return (source.file_name or source.locator or source.source).casefold()

    @staticmethod
    def _render_citation(citation: SourceReference) -> str:
        citation_id = citation.citation_id or "UNASSIGNED"
        source_type = citation.source_type or SourceType.KNOWLEDGE_BASE
        label = _CATEGORY_TITLES[source_type].removesuffix(" Sources")
        if source_type is SourceType.WEB:
            display = f"[{citation.title}]({citation.locator})"
        else:
            display = citation.title or citation.file_name or citation.source
        return (
            f"- [{citation_id}] {display} — Source type: {label}; "
            f"File: {citation.file_name or 'N/A'}"
        )


__all__ = ["CitationManager", "SourceType"]
