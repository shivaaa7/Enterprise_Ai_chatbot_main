from __future__ import annotations

import re

from research_assistant.agents import WriterAgent, WriterInput
from research_assistant.models import (
    CompetitorAnalysis,
    ConfidenceScore,
    ProductPerformance,
    ResearchFindings,
    SalesAnalysis,
    SourceReference,
    SQLQuery,
    SQLResult,
)


def test_writer_generates_all_required_markdown_sections() -> None:
    findings = ResearchFindings(
        request_id=12,
        summary="The market is expanding while competitors are adding enterprise plans.",
        key_findings=[
            "The market grew by 12 percent.",
            "Competitor pricing is lower for the standard plan.",
        ],
        sources=[
            SourceReference(
                source="market-report.pdf",
                title="Market Report",
                locator="market-report.pdf#page=3",
                excerpt="The market grew by 12 percent.",
            )
        ],
        sql_results=[
            SQLResult(
                columns=["region", "revenue"],
                rows=[{"region": "North", "revenue": 100}],
                row_count=1,
                query=SQLQuery(query="SELECT region, revenue FROM sales", purpose="Sales"),
            )
        ],
        confidence=0.85,
    )

    result = WriterAgent(configure_logging=False).run(
        WriterInput(findings=findings, title="Market Executive Report")
    )

    assert result.report.title == "Market Executive Report"
    assert list(result.report.sections) == [
        "Executive Summary",
        "Market Analysis",
        "Competitor Analysis",
        "Sales Insights",
        "Pricing Insights",
        "Risk Assessment",
        "Recommendations",
        "References",
    ]
    assert "1 aggregated record" in result.report.sections["Sales Insights"]
    assert "North" not in result.report.sections["Sales Insights"]
    assert result.report.sections["References"].find("Market Report") >= 0
    assert result.report.sources[0].excerpt is None
    assert result.markdown.startswith("# Market Executive Report")
    for section in result.report.sections:
        assert f"## {section}" in result.markdown
    for section in list(result.report.sections)[:-1]:
        content = result.report.sections[section]
        assert "**Key Findings**" in content
        assert "**Insights**" in content
        assert "**Business Impact**" in content
        assert "**Recommendations**" in content


def test_writer_accepts_research_findings_directly() -> None:
    result = WriterAgent(configure_logging=False).run(
        ResearchFindings(
            summary="Limited evidence was found.",
            key_findings=["Additional validation is needed."],
            confidence=0.3,
        )
    )

    assert result.report.request_id is None
    assert "below the 70% decision threshold" in result.report.sections["Recommendations"]
    assert "No quarterly SQL/CSV revenue series" in result.markdown


def test_writer_removes_repeated_evidence_defensively() -> None:
    repeated = "The enterprise AI market continues to expand rapidly."
    source = SourceReference(
        source="market-report.pdf",
        title="Market Report",
        locator="market-report.pdf#page=3",
        excerpt=repeated,
    )
    result = WriterAgent(configure_logging=False).run(
        ResearchFindings(
            summary="Enterprise AI adoption is expanding.",
            key_findings=[repeated, repeated, f"{repeated} Across industries."],
            sources=[source, source],
            confidence=0.8,
        )
    )

    assert result.report.sections["Market Analysis"].count(repeated) == 0
    assert len(result.report.sources) == 1
    assert result.report.sections["References"].count("Market Report") == 1


def test_writer_never_dumps_raw_retrieval_chunks_or_source_excerpts() -> None:
    raw_chunk = (
        "Knowledge-base evidence: This manual describes the confidential deployment "
        "sequence with sentinel-alpha instructions that must never appear verbatim."
    )
    raw_excerpt = (
        "Source excerpt sentinel-beta contains detailed document wording intended only "
        "for evidence verification."
    )
    findings = ResearchFindings(
        summary=raw_chunk,
        key_findings=[raw_chunk, raw_chunk],
        sources=[
            SourceReference(
                source="manual.pdf",
                title="Enterprise Manual",
                locator="https://docs.example/manual",
                excerpt=raw_excerpt,
            )
        ],
        confidence=0.75,
    )

    result = WriterAgent(configure_logging=False).run(findings)
    analysis_text = "\n".join(
        content
        for name, content in result.report.sections.items()
        if name != "References"
    )

    assert raw_chunk not in result.markdown
    assert raw_excerpt not in result.markdown
    assert "Knowledge-base evidence:" not in analysis_text
    assert "sentinel-alpha" not in analysis_text
    assert "sentinel-beta" not in analysis_text
    assert "Enterprise Manual" in result.report.sections["References"]
    assert "https://docs.example/manual" in result.report.sections["References"]
    assert result.report.sources[0].excerpt is None


def test_writer_synthesizes_structured_evidence_into_executive_insights() -> None:
    findings = ResearchFindings(
        summary="Raw operational summary that should be abstracted.",
        key_findings=[
            "Market demand and adoption increased.",
            "Pricing pressure is influencing enterprise plans.",
        ],
        competitor_analysis=[
            CompetitorAnalysis(
                competitor_name="Alpha AI",
                product_name="Enterprise Platform",
                pricing="Premium annual contract",
                strengths=["Integration", "Governance"],
                weaknesses=["Implementation complexity"],
                market_share=20.0,
                annual_revenue_million=1_200.0,
                monthly_price=99.0,
                annual_price=999.0,
                enterprise_support=True,
                threat_level="high",
                threat_rationale="20% share and enterprise support",
            ),
            CompetitorAnalysis(
                competitor_name="Beta AI",
                product_name="Business Suite",
                pricing="Usage-based contract",
                strengths=["Ease of use"],
                weaknesses=["Limited governance"],
                market_share=10.0,
                annual_revenue_million=2_000.0,
                monthly_price=49.0,
                annual_price=490.0,
                free_trial=True,
                threat_level="moderate",
                threat_rationale="$2,000M annual revenue",
            ),
        ],
        sales_analysis=[
            SalesAnalysis(
                quarter="Q1 2026",
                revenue=10.0,
                growth_rate=5.0,
                key_insights=["Raw Q1 sales commentary."],
            ),
            SalesAnalysis(
                quarter="Q2 2026",
                revenue=14.0,
                growth_rate=12.0,
                key_insights=["Raw Q2 sales commentary."],
            ),
        ],
        top_products=[ProductPerformance(product_name="Alpha Suite", revenue=12.0)],
        confidence=0.9,
    )

    result = WriterAgent(configure_logging=False).run(findings)

    competitor = result.report.sections["Competitor Analysis"]
    sales = result.report.sections["Sales Insights"]
    pricing = result.report.sections["Pricing Insights"]
    assert "2 competitor(s)" in competitor
    assert "Top 5 by Market Share" in competitor
    assert "Top 5 by Annual Revenue" in competitor
    assert "Q2 2026" in sales
    assert "$14.00M" in sales
    assert "8.50%" in sales
    assert "Alpha Suite" in sales
    assert "Raw Q1 sales commentary" not in sales
    assert "Raw Q2 sales commentary" not in sales
    assert "| Quarter | Revenue | Growth | Source |" in sales
    assert "Cheapest" in pricing
    assert "Most expensive" in pricing
    assert WriterAgent.summarize_market_findings(findings) == result.report.sections[
        "Market Analysis"
    ]
    assert WriterAgent.summarize_competitor_findings(findings) == competitor
    assert WriterAgent.summarize_sales_findings(findings) == sales
    for name, content in result.report.sections.items():
        if name == "References":
            continue
        for line in content.splitlines():
            if line.startswith("- "):
                assert re.search(r"\[(?:DB|WEB|KB)-\d{3}\]", line), line


def test_writer_includes_confidence_score_and_explanation() -> None:
    confidence = ConfidenceScore(
        score=0.82,
        explanation=(
            "Web, competitor, SQL, knowledge-base, and source-diversity evidence provide "
            "broad coverage."
        ),
    )
    findings = ResearchFindings(
        summary="Evidence was synthesized.",
        key_findings=["Market demand is increasing."],
        confidence=confidence.score,
        confidence_score=confidence,
    )

    result = WriterAgent(configure_logging=False).run(findings)

    assert result.report.confidence_score == confidence
    assert "Evidence confidence is 82%" in result.report.sections["Executive Summary"]
    assert "Evidence confidence is 82%" in result.report.sections["Risk Assessment"]
    assert confidence.explanation in result.report.sections["Risk Assessment"]
    assert confidence.explanation in result.markdown
