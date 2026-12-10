"""Evidence-driven executive report synthesis and visual Markdown tables."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from research_assistant.models import (
    CompetitorAnalysis,
    ProductPerformance,
    ResearchFindings,
    SalesAnalysis,
    SourceReference,
    SourceType,
)


class SalesMetrics:
    def __init__(
        self,
        periods: list[SalesAnalysis],
        products: list[ProductPerformance],
        total_revenue: float,
    ) -> None:
        self.periods = periods
        self.products = products
        self.total_revenue = total_revenue


class CompetitorRankings:
    def __init__(self, analyses: list[CompetitorAnalysis]) -> None:
        share = [item for item in analyses if item.market_share > 0]
        revenue = [item for item in analyses if item.annual_revenue_million > 0]
        self.by_share = sorted(share, key=lambda item: item.market_share, reverse=True)[:5]
        self.by_revenue = sorted(
            revenue, key=lambda item: item.annual_revenue_million, reverse=True
        )[:5]
        threat_rank = {"critical": 4, "high": 3, "moderate": 2, "low": 1}
        self.threats = sorted(
            analyses,
            key=lambda item: (
                threat_rank[item.threat_level],
                item.market_share,
                item.annual_revenue_million,
            ),
            reverse=True,
        )[:5]


def build_sections(
    findings: ResearchFindings,
    citations: list[SourceReference],
    references: str,
) -> dict[str, str]:
    """Build all report sections from actual evidence and stable citation IDs."""
    return {
        "Executive Summary": executive_summary(findings, citations),
        "Market Analysis": market_section(findings, citations),
        "Competitor Analysis": competitor_section(findings, citations),
        "Sales Insights": sales_section(findings, citations),
        "Pricing Insights": pricing_section(findings, citations),
        "Risk Assessment": risk_section(findings, citations),
        "Recommendations": recommendations_section(findings, citations),
        "References": references,
    }


def recommendations(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> list[str]:
    """Return specific actions tied to observed market and performance evidence."""
    sales = sales_metrics(findings)
    competitors = CompetitorRankings(findings.competitor_analysis)
    actions: list[str] = []
    if sales.periods:
        best = max(sales.periods, key=lambda item: item.revenue)
        weakest = min(sales.periods, key=lambda item: item.revenue)
        actions.append(
            cite(
                f"Replicate the commercial drivers behind {best.quarter} and create a "
                f"recovery plan for {weakest.quarter}.",
                reference(citations, "quarterly_sales.csv"),
            )
        )
    if sales.products:
        product_leader = sales.products[0]
        actions.append(
            cite(
                f"Prioritize {product_leader.product_name}, the highest SQL-attributed "
                f"product at ${product_leader.revenue:,.2f}M.",
                reference(citations, "sales.db"),
            )
        )
    if competitors.by_share:
        competitor_leader = competitors.by_share[0]
        actions.append(
            cite(
                f"Build a displacement play against {competitor_leader.competitor_name}, "
                f"the market-share leader at {competitor_leader.market_share:.2f}%.",
                reference(citations, "competitors.csv"),
            )
        )
    market = market_evidence(findings, citations)
    if market:
        actions.append(
            cite(
                "Validate product and go-to-market priorities against the retrieved market "
                f"signal: {market_fact('market evidence', market[0][0])}",
                market[0][1],
            )
        )
    if findings.confidence < 0.7:
        actions.insert(
            0,
            f"Acquire additional web, RAG, and structured evidence because confidence is "
            f"{findings.confidence:.0%}, below the 70% decision threshold.",
        )
    if not actions:
        actions.append(
            "Acquire quantified sales, competitor, and market evidence before approving "
            "capital allocation."
        )
    return actions


def executive_summary(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    confidence = findings.confidence_score
    score = confidence.score if confidence else findings.confidence
    explanation = confidence.explanation if confidence else "Legacy score without components."
    sales = sales_metrics(findings)
    ranks = CompetitorRankings(findings.competitor_analysis)
    refs = all_references(citations)
    key = [cite(f"Evidence confidence is {score:.0%}. {explanation}", refs)]
    if sales.periods:
        best = max(sales.periods, key=lambda item: item.revenue)
        key.append(
            cite(
                f"Total revenue is **${sales.total_revenue:,.2f}M**; {best.quarter} is "
                f"the best-performing quarter at **${best.revenue:,.2f}M**.",
                reference(citations, "quarterly_sales.csv"),
            )
        )
        key.append("### Quarterly Sales Snapshot\n" + quarterly_table(sales.periods, citations))
    if ranks.by_share:
        key.append(
            "### Top Competitors Snapshot\n"
            + top_competitor_table(ranks.by_share, citations)
        )
    extremes = pricing_extremes(findings.competitor_analysis)
    if extremes:
        key.append("### Pricing Comparison Snapshot\n" + pricing_table(extremes, citations))
    insights: list[str] = []
    if sales.periods:
        latest = sales.periods[-1]
        insights.append(
            cite(
                f"The latest period, {latest.quarter}, generated ${latest.revenue:,.2f}M "
                f"at {latest.growth_rate:.2f}% reported growth.",
                reference(citations, "quarterly_sales.csv"),
            )
        )
    if ranks.by_share:
        leader = ranks.by_share[0]
        insights.append(
            cite(
                f"{leader.competitor_name} sets the competitive benchmark with "
                f"{leader.market_share:.2f}% market share.",
                reference(citations, "competitors.csv"),
            )
        )
    if not insights:
        insights.append(cite("No quantified sales or competitor benchmark was available.", refs))
    impact = [
        cite(
            "The quantified evidence identifies where revenue concentration and competitive "
            "pressure should influence near-term resource allocation.",
            refs,
        )
    ]
    return format_section(key, insights, impact, recommendations(findings, citations)[:3])


def market_section(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    evidence = market_evidence(findings, citations)
    categories = {
        "Market size": ("market size", "valued", "billion", "million", "cagr"),
        "Growth driver": ("driver", "demand", "adoption", "investment", "growth"),
        "Emerging trend": ("trend", "emerging", "agent", "generative", "automation"),
    }
    selected: list[tuple[str, str, str]] = []
    used: set[str] = set()
    for label, terms in categories.items():
        match = next(
            (
                item
                for item in evidence
                if item[0] not in used
                and any(term in item[0].casefold() for term in terms)
            ),
            None,
        )
        if match:
            selected.append((label, match[0], match[1]))
            used.add(match[0])
    for item in evidence:
        if len(selected) >= 3:
            break
        if item[0] not in used:
            selected.append(("Market finding", item[0], item[1]))
            used.add(item[0])
    if not selected:
        refs = all_references(citations)
        return format_section(
            [cite("Retrieved evidence did not quantify market size, drivers, or trends.", refs)],
            [cite("A market position cannot be inferred without attributable evidence.", refs)],
            [cite("Market-led investment remains unsupported by current evidence.", refs)],
            [
                cite(
                    "Run targeted web and RAG research for market size, CAGR, drivers, "
                    "and trends.",
                    refs,
                )
            ],
        )
    key = [
        cite(f"**{label}:** {market_fact(label, text)}", citation)
        for label, text, citation in selected
    ]
    first, last = selected[0], selected[-1]
    insights = [
        cite(
            f"The strongest retrieved signal is the {first[0].casefold()}: "
            f"{market_fact(first[0], first[1])}",
            first[2],
        ),
        cite(
            f"The emerging direction is {market_fact(last[0], last[1])}",
            last[2],
        ),
    ]
    refs = combine_refs(item[2] for item in selected)
    impact = [
        cite(
            "The retrieved size, demand, and trend signals narrow product, capacity, and "
            "go-to-market decisions to observed market conditions.",
            refs,
        )
    ]
    actions = [
        cite(
            "Validate the identified market signal against customer pipeline and "
            "segment-level conversion before scaling investment.",
            first[2],
        ),
        cite(
            "Convert the emerging trend into one product experiment with adoption, revenue, "
            "and retention targets.",
            last[2],
        ),
    ]
    return format_section(key, insights, impact, actions)


def competitor_section(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    analyses = findings.competitor_analysis
    refs = all_references(citations)
    if not analyses:
        return format_section(
            [cite("No normalized competitor records were returned.", refs)],
            [cite("Competitive rank and threat intensity cannot be quantified.", refs)],
            [cite("Differentiation and pricing decisions lack a benchmark.", refs)],
            [
                cite(
                    "Load market share, annual revenue, price, strength, and weakness data.",
                    refs,
                )
            ],
        )
    ranks = CompetitorRankings(analyses)
    comp_ref = reference(citations, "competitors.csv")
    price_ref = reference(citations, "pricing_comparison.csv")
    key: list[str] = [
        cite(
            f"The normalized comparison covers {len(analyses)} competitor(s); only the "
            "top five per quantitative ranking are shown.",
            comp_ref,
        )
    ]
    if ranks.by_share:
        key.append(
            "### Top 5 by Market Share\n"
            + competitor_rank_table(ranks.by_share, "share", comp_ref)
        )
    if ranks.by_revenue:
        key.append(
            "### Top 5 by Annual Revenue\n"
            + competitor_rank_table(ranks.by_revenue, "revenue", comp_ref)
        )
    threats = [item for item in ranks.threats if item.threat_level != "low"]
    if threats:
        key.append(
            cite(
                "**Major threats:** "
                + "; ".join(
                    f"{item.competitor_name} ({item.threat_level}: {item.threat_rationale})"
                    for item in threats[:3]
                ),
                comp_ref,
            )
        )
    benchmark = (ranks.by_share or ranks.by_revenue or analyses)[:3]
    strengths = "; ".join(
        f"{item.competitor_name}: {item.strengths[0]}" for item in benchmark if item.strengths
    )
    weaknesses = "; ".join(
        f"{item.competitor_name}: {item.weaknesses[0]}" for item in benchmark if item.weaknesses
    )
    insights = [
        cite(f"**Key strengths:** {strengths}", comp_ref),
        cite(f"**Key weaknesses:** {weaknesses}", price_ref or comp_ref),
    ]
    leader = (ranks.by_share or analyses)[0]
    impact = [
        cite(
            f"Competing with {leader.competitor_name} requires differentiation against its "
            f"{leader.market_share:.2f}% share position and documented strengths.",
            comp_ref,
        )
    ]
    actions = [
        cite(
            "Prioritize battlecards for "
            + ", ".join(item.competitor_name for item in (threats or benchmark)[:3])
            + " and tie each response to a documented weakness.",
            comp_ref,
        ),
        cite(
            f"Benchmark proof, support, and pricing against ranked leaders rather than all "
            f"{len(analyses)} records.",
            combine_refs((comp_ref, price_ref)),
        ),
    ]
    return format_section(key, insights, impact, actions)


def sales_section(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    sales = sales_metrics(findings)
    ref = reference(citations, "quarterly_sales.csv") or reference(citations, "sales.db")
    if not sales.periods:
        refs = all_references(citations)
        row_count = sum(result.row_count for result in findings.sql_results)
        sql_observation = (
            f" {row_count} aggregated record(s) were returned, but the result lacks "
            "quarter, revenue, and growth columns."
            if row_count
            else ""
        )
        return format_section(
            [cite("No quarterly SQL/CSV revenue series was returned." + sql_observation, refs)],
            [cite("Revenue, growth, and best-quarter performance cannot be calculated.", refs)],
            [cite("Commercial allocation is unsupported by measured performance.", refs)],
            [cite("Run the sales tool against quarterly_sales.csv and sales.db.", refs)],
        )
    best = max(sales.periods, key=lambda item: item.revenue)
    weakest = min(sales.periods, key=lambda item: item.revenue)
    latest, earliest = sales.periods[-1], sales.periods[0]
    average_growth = sum(item.growth_rate for item in sales.periods) / len(sales.periods)
    change = latest.revenue - earliest.revenue
    key = [
        cite(f"**Total Revenue:** ${sales.total_revenue:,.2f}M", ref),
        cite(
            f"**Best Performing Quarter:** {best.quarter} at ${best.revenue:,.2f}M "
            f"with {best.growth_rate:.2f}% growth.",
            ref,
        ),
        "### Quarterly Revenue and Growth\n" + quarterly_table(sales.periods, citations),
    ]
    if sales.products:
        key.append(
            "### Top Products by Attributed Revenue\n"
            + product_table(sales.products, citations)
        )
    direction = "increased" if change >= 0 else "decreased"
    insights = [
        cite(
            f"Revenue {direction} by ${abs(change):,.2f}M from {earliest.quarter} to "
            f"{latest.quarter}; average growth was {average_growth:.2f}%.",
            ref,
        )
    ]
    if sales.products:
        leader = sales.products[0]
        insights.append(
            cite(
                f"{leader.product_name} is the top SQL-attributed product at "
                f"${leader.revenue:,.2f}M.",
                reference(citations, "sales.db"),
            )
        )
    impact = [
        cite(
            f"The ${best.revenue - weakest.revenue:,.2f}M spread between {best.quarter} and "
            f"{weakest.quarter} quantifies the opportunity from closing execution gaps.",
            ref,
        )
    ]
    actions = [
        cite(
            f"Identify the product, segment, and channel mix behind {best.quarter}, then "
            f"apply validated drivers to {weakest.quarter}.",
            ref,
        ),
        cite(
            f"Protect {latest.quarter} with pipeline and retention targets anchored to its "
            f"{latest.growth_rate:.2f}% growth rate.",
            ref,
        ),
    ]
    return format_section(key, insights, impact, actions)


def pricing_section(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    extremes = pricing_extremes(findings.competitor_analysis)
    refs = all_references(citations)
    if not extremes:
        return format_section(
            [cite("No normalized monthly competitor prices were available.", refs)],
            [cite("Cheapest and most expensive offerings cannot be identified.", refs)],
            [cite("Price-position decisions lack a numeric market anchor.", refs)],
            [cite("Load normalized monthly and annual competitor prices.", refs)],
        )
    low, high = extremes
    ref = reference(citations, "pricing_comparison.csv")
    spread = (high.monthly_price or 0.0) - (low.monthly_price or 0.0)
    key = [
        "### Pricing Comparison Summary\n" + pricing_table(extremes, citations),
        cite(
            f"The monthly price spread is **${spread:,.2f}**, from "
            f"{low.competitor_name} to {high.competitor_name}.",
            ref,
        ),
    ]
    insights = [
        cite(
            f"{low.competitor_name} is the price-floor benchmark, while "
            f"{high.competitor_name} tests the premium ceiling.",
            ref,
        )
    ]
    impact = [
        cite(
            f"Any offer outside the ${low.monthly_price:,.2f}–${high.monthly_price:,.2f} "
            "monthly range requires explicit value proof.",
            ref,
        )
    ]
    actions = [
        cite(
            f"Test packaging against both {low.product_name} and {high.product_name}; "
            "measure conversion and margin before changing list price.",
            ref,
        ),
        cite(
            "Use free-trial and enterprise-support differences to explain price rather than "
            "competing on monthly cost alone.",
            ref,
        ),
    ]
    return format_section(key, insights, impact, actions)


def risk_section(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    confidence = findings.confidence_score
    score = confidence.score if confidence else findings.confidence
    explanation = confidence.explanation if confidence else "Legacy score without components."
    refs = all_references(citations)
    threats = [
        item
        for item in CompetitorRankings(findings.competitor_analysis).threats
        if item.threat_level in {"critical", "high"}
    ]
    key = [cite(f"Evidence confidence is {score:.0%}. {explanation}", refs)]
    if threats:
        key.append(
            cite(
                f"{len(threats)} high-priority threat(s) lead the monitored set: "
                + ", ".join(item.competitor_name for item in threats),
                reference(citations, "competitors.csv"),
            )
        )
    insights = [
        cite(
            "The score is capped below certainty and reflects evidence coverage rather than "
            "tool completion.",
            refs,
        )
    ]
    impact = [
        cite(
            f"Decisions should scale with the {score:.0%} evidence level; unsupported market "
            "or performance gaps remain explicit execution risk.",
            refs,
        )
    ]
    actions = [
        cite(
            "Refresh web and knowledge-base evidence before irreversible decisions and rerun "
            "SQL after each quarterly close.",
            refs,
        )
    ]
    return format_section(key, insights, impact, actions)


def recommendations_section(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> str:
    refs = all_references(citations)
    return format_section(
        [cite("Priorities derive from quantified sales, competitor, and market evidence.", refs)],
        [cite("Highest-value actions address measured performance gaps and ranked threats.", refs)],
        [cite("Execution links investment to observable revenue and market outcomes.", refs)],
        recommendations(findings, citations),
    )


def sales_metrics(findings: ResearchFindings) -> SalesMetrics:
    periods = list(findings.sales_analysis)
    products = list(findings.top_products)
    if not periods:
        for result in findings.sql_results:
            if not {"quarter", "revenue"}.issubset(result.columns):
                continue
            periods.extend(
                SalesAnalysis(
                    quarter=str(row.get("quarter") or "Unknown"),
                    revenue=float(row.get("revenue") or 0.0),
                    growth_rate=float(row.get("growth_rate") or 0.0),
                    key_insights=["Derived from validated SQL output."],
                )
                for row in result.rows
            )
    if not products:
        for result in findings.sql_results:
            if not {"product_name", "revenue"}.issubset(result.columns):
                continue
            products.extend(
                ProductPerformance(
                    product_name=str(row.get("product_name") or "Unknown"),
                    revenue=float(row.get("revenue") or 0.0),
                )
                for row in result.rows
            )
    total = findings.total_revenue
    if total is None:
        total = round(sum(item.revenue for item in periods), 2)
    return SalesMetrics(periods, products[:5], total)


def market_evidence(
    findings: ResearchFindings, citations: Sequence[SourceReference]
) -> list[tuple[str, str]]:
    citation_by_source = {
        item.source.casefold(): item.citation_id for item in citations if item.citation_id
    }
    evidence: list[tuple[str, str]] = []
    market_terms = (
        "market",
        "billion",
        "million",
        "cagr",
        "growth",
        "demand",
        "adoption",
        "trend",
        "emerging",
        "agentic",
        "generative",
        "automation",
    )
    for source in findings.sources:
        if source.source_type not in {SourceType.WEB, SourceType.KNOWLEDGE_BASE, None}:
            continue
        citation_id = citation_by_source.get(source.source.casefold())
        if not source.excerpt or not citation_id:
            continue
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(source.excerpt.split()))
        source_count = 0
        for sentence in sentences:
            if len(sentence.strip()) >= 40 and any(
                term in sentence.casefold() for term in market_terms
            ):
                evidence.append((sentence.strip(), f"[{citation_id}]"))
                source_count += 1
                if source_count == 3:
                    break
    return evidence


def quarterly_table(
    periods: Sequence[SalesAnalysis], citations: Sequence[SourceReference]
) -> str:
    ref = reference(citations, "quarterly_sales.csv") or reference(citations, "sales.db")
    return markdown_table(
        ["Quarter", "Revenue", "Growth", "Source"],
        [
            [item.quarter, f"${item.revenue:,.2f}M", f"{item.growth_rate:.2f}%", ref]
            for item in periods
        ],
    )


def product_table(
    products: Sequence[ProductPerformance], citations: Sequence[SourceReference]
) -> str:
    ref = reference(citations, "sales.db")
    return markdown_table(
        ["Rank", "Product", "Attributed Revenue", "Source"],
        [
            [str(index), item.product_name, f"${item.revenue:,.2f}M", ref]
            for index, item in enumerate(products[:5], start=1)
        ],
    )


def top_competitor_table(
    competitors: Sequence[CompetitorAnalysis], citations: Sequence[SourceReference]
) -> str:
    ref = reference(citations, "competitors.csv")
    return markdown_table(
        ["Rank", "Competitor", "Market Share", "Annual Revenue", "Source"],
        [
            [
                str(index),
                item.competitor_name,
                f"{item.market_share:.2f}%",
                f"${item.annual_revenue_million:,.0f}M",
                ref,
            ]
            for index, item in enumerate(competitors[:5], start=1)
        ],
    )


def competitor_rank_table(
    competitors: Sequence[CompetitorAnalysis], metric: str, ref: str
) -> str:
    heading = "Market Share" if metric == "share" else "Annual Revenue"
    rows = []
    for index, item in enumerate(competitors, start=1):
        value = (
            f"{item.market_share:.2f}%"
            if metric == "share"
            else f"${item.annual_revenue_million:,.0f}M"
        )
        rows.append([str(index), item.competitor_name, value, ref])
    return markdown_table(["Rank", "Competitor", heading, "Source"], rows)


def pricing_extremes(
    analyses: Sequence[CompetitorAnalysis],
) -> tuple[CompetitorAnalysis, CompetitorAnalysis] | None:
    priced = [item for item in analyses if item.monthly_price is not None]
    if not priced:
        return None
    return (
        min(priced, key=lambda item: item.monthly_price or 0.0),
        max(priced, key=lambda item: item.monthly_price or 0.0),
    )


def pricing_table(
    extremes: tuple[CompetitorAnalysis, CompetitorAnalysis],
    citations: Sequence[SourceReference],
) -> str:
    ref = reference(citations, "pricing_comparison.csv")
    rows = []
    for label, item in zip(("Cheapest", "Most expensive"), extremes, strict=True):
        monthly = f"${item.monthly_price:,.2f}" if item.monthly_price is not None else "N/A"
        annual = f"${item.annual_price:,.2f}" if item.annual_price is not None else "N/A"
        rows.append([label, item.competitor_name, item.product_name, monthly, annual, ref])
    return markdown_table(
        ["Position", "Competitor", "Offering", "Monthly", "Annual", "Source"], rows
    )


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def format_section(
    key_findings: Sequence[str],
    insights: Sequence[str],
    impact: Sequence[str],
    actions: Sequence[str],
) -> str:
    groups = (
        ("Key Findings", key_findings),
        ("Insights", insights),
        ("Business Impact", impact),
        ("Recommendations", actions),
    )
    sections: list[str] = []
    for heading, values in groups:
        rendered = "\n".join(
            value if value.startswith("### ") else f"- {value}" for value in values
        )
        sections.append(f"**{heading}**\n{rendered}")
    return "\n\n".join(sections)


def reference(citations: Sequence[SourceReference], file_name: str) -> str:
    for citation in citations:
        if citation.file_name and citation.file_name.casefold() == file_name.casefold():
            return f"[{citation.citation_id}]"
    return ""


def all_references(citations: Sequence[SourceReference]) -> str:
    return " ".join(f"[{item.citation_id}]" for item in citations if item.citation_id)


def combine_refs(references: Iterable[str]) -> str:
    return " ".join(dict.fromkeys(reference for reference in references if reference))


def cite(statement: str, references: str) -> str:
    return f"{statement.rstrip()} {references}".strip()


def shorten(value: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rsplit(" ", maxsplit=1)[0] + "…"


def market_fact(label: str, sentence: str) -> str:
    """Convert a source sentence into a compact fact without copying the excerpt."""
    normalized = " ".join(sentence.split())
    metrics = re.findall(
        r"(?:\$|USD\s*)?\d[\d,.]*(?:\s*(?:trillion|billion|million|%|percent|CAGR))?",
        normalized,
        flags=re.IGNORECASE,
    )
    metrics = [metric for metric in metrics if not metric.isdigit() or len(metric) != 4]
    concepts = [
        concept
        for concept in (
            "enterprise AI",
            "generative AI",
            "agentic AI",
            "automation",
            "adoption",
            "demand",
            "investment",
            "governance",
            "security",
            "cloud",
            "analytics",
        )
        if concept.casefold() in normalized.casefold()
    ]
    details = [*dict.fromkeys(metrics[:4]), *dict.fromkeys(concepts[:4])]
    if details:
        return f"Retrieved evidence identifies {', '.join(details)} for {label.casefold()}."
    return f"Retrieved evidence identifies a source-supported {label.casefold()} signal."


__all__ = [
    "build_sections",
    "competitor_section",
    "market_section",
    "recommendations",
    "sales_section",
]
