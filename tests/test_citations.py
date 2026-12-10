from __future__ import annotations

from research_assistant.citations import CitationManager
from research_assistant.models import (
    CompetitorAnalysis,
    ResearchFindings,
    SalesAnalysis,
    SourceReference,
    SourceType,
)


def test_citation_manager_deduplicates_and_assigns_stable_ids() -> None:
    manager = CitationManager()
    citations = manager.normalize(
        [
            SourceReference(
                source="documents/Market_Research_Report.docx",
                title="Market Research Report",
                locator="documents/Market_Research_Report.docx",
            ),
            SourceReference(
                source="documents/Market_Research_Report.docx",
                title="Duplicate chunk",
                locator="documents/Market_Research_Report.docx#page=2",
            ),
            SourceReference(
                source="example.com",
                title="Market update",
                locator="https://example.com/market?tracking=1",
            ),
            SourceReference(
                source="example.com",
                title="Duplicate market update",
                locator="https://example.com/market?tracking=2#summary",
            ),
            *manager.database_sources("sales.db", "sales.db"),
        ]
    )

    assert [citation.citation_id for citation in citations] == [
        "KB-001",
        "DB-001",
        "WEB-001",
    ]
    assert [citation.source_type for citation in citations] == [
        SourceType.KNOWLEDGE_BASE,
        SourceType.DATABASE,
        SourceType.WEB,
    ]
    assert citations[0].file_name == "Market_Research_Report.docx"
    assert citations[2].file_name == "example.com"
    assert all(citation.excerpt is None for citation in citations)


def test_citation_manager_renders_clean_categorized_references() -> None:
    manager = CitationManager()
    citations = manager.normalize(
        [
            SourceReference(
                source="Product_Manual_Enterprise_AI.pdf",
                title="Enterprise AI Product Manual",
            ),
            *manager.database_sources("quarterly_sales.csv"),
            SourceReference(
                source="example.com",
                title="Industry outlook",
                locator="https://example.com/outlook",
                source_type=SourceType.WEB,
            ),
        ]
    )

    rendered = manager.render(citations)

    assert rendered.index("### Knowledge Base Sources") < rendered.index(
        "### Database Sources"
    )
    assert rendered.index("### Database Sources") < rendered.index("### Web Sources")
    assert "[KB-001]" in rendered
    assert "Product_Manual_Enterprise_AI.pdf" in rendered
    assert "[DB-001]" in rendered
    assert "quarterly_sales.csv" in rendered
    assert "[WEB-001]" in rendered
    assert "[Industry outlook](https://example.com/outlook)" in rendered
    assert "Source type:" in rendered


def test_citation_manager_adds_only_database_sources_used_by_findings() -> None:
    findings = ResearchFindings(
        summary="Structured evidence was analyzed.",
        key_findings=["Structured evidence was analyzed."],
        competitor_analysis=[
            CompetitorAnalysis(
                competitor_name="Contoso",
                product_name="AI Suite",
                pricing="$10",
                strengths=["Enterprise support"],
            )
        ],
        sales_analysis=[
            SalesAnalysis(
                quarter="2025-Q1",
                revenue=10.0,
                growth_rate=2.0,
                key_insights=["Revenue increased"],
            )
        ],
        confidence=0.8,
    )

    citations = CitationManager().from_findings(findings)

    assert [citation.file_name for citation in citations] == [
        "competitors.csv",
        "pricing_comparison.csv",
        "sales.db",
        "quarterly_sales.csv",
    ]
    assert all(citation.source_type is SourceType.DATABASE for citation in citations)
