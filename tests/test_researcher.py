from __future__ import annotations

import pytest
from langchain_core.documents import Document
from sqlalchemy import create_engine, text

from research_assistant.agents import ResearcherAgent, ResearcherInput
from research_assistant.agents.researcher import (
    build_external_research_query,
    requires_external_research,
)
from research_assistant.agents.supervisor import required_tools_for_query
from research_assistant.agents.supervisor_schemas import ResearchTool
from research_assistant.models import SQLQuery
from research_assistant.text_to_sql import TextToSQLService
from research_assistant.tools import AgentTools
from research_assistant.tools.schemas import WebResearchOutput


class FakeWebProvider:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, max_results: int) -> list[WebResearchOutput]:
        self.queries.append(query)
        return [
            WebResearchOutput(
                source="competitor.example",
                url="https://competitor.example",
                title="Competitor update",
                summary="Competitor launched a new enterprise plan.",
            )
        ][:max_results]

    def fetch(self, url: str) -> WebResearchOutput:
        return WebResearchOutput(
            source="competitor.example",
            url=url,
            title="Fetched",
            summary="Market information.",
        )


class FakeRetriever:
    def invoke(self, query: str) -> list[Document]:
        document = Document(
            page_content="The market grew by 12 percent.",
            metadata={"source": "market-report.pdf", "page": 3},
        )
        return [document, document]


class FakeGenerator:
    def generate(self, question: str, schema: str) -> SQLQuery:
        return SQLQuery(query="SELECT region, revenue FROM sales", purpose=question)


def test_researcher_routes_sales_intent_to_structured_analysis() -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sales (region TEXT, revenue INTEGER)"))
        connection.execute(text("INSERT INTO sales VALUES ('North', 100)"))
    web_provider = FakeWebProvider()
    tools = AgentTools(
        web_provider=web_provider,
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        sql_service=TextToSQLService(engine, FakeGenerator()),
        configure_logging=False,
    )

    result = ResearcherAgent(tools, configure_logging=False).run(
        ResearcherInput(query="Compare competitors and sales", request_id=7)
    )

    assert result.completed_tools == [
        "web_research",
        "knowledge_base",
        "competitor_analysis_tool",
        "sales_analysis_tool",
    ]
    assert result.errors == []
    assert result.findings.request_id == 7
    assert 0.0 < result.findings.confidence <= 0.95
    assert result.findings.confidence_score is not None
    assert result.findings.confidence == result.findings.confidence_score.score
    assert "Web sources:" in result.findings.confidence_score.explanation
    assert web_provider.queries
    assert "latest external research sources" in web_provider.queries[0]
    assert len(result.findings.sources) == 2
    assert result.knowledge_base is not None
    assert len(result.knowledge_base.documents) == 1
    assert (
        sum(
            "Knowledge-base evidence: The market grew by 12 percent." == finding
            for finding in result.findings.key_findings
        )
        == 1
    )
    assert result.sales_analysis
    assert result.findings.sql_results
    assert result.findings.sales_analysis == result.sales_analysis
    assert result.findings.total_revenue is not None
    assert result.findings.total_revenue > 0
    assert result.findings.best_performing_quarter is not None
    assert result.findings.top_products
    assert any(source.locator == "https://competitor.example" for source in result.findings.sources)
    assert any(
        source.source == "market-report.pdf"
        and source.excerpt == "The market grew by 12 percent."
        for source in result.findings.sources
    )
    assert any("Best quarter" in finding for finding in result.findings.key_findings)
    assert any("Competitor" in finding for finding in result.findings.key_findings)


def test_researcher_returns_structured_partial_results() -> None:
    class FailingRetriever:
        def invoke(self, query: str) -> list[Document]:
            raise RuntimeError("retriever unavailable")

    tools = AgentTools(
        web_provider=FakeWebProvider(),
        retriever=FailingRetriever(),  # type: ignore[arg-type]
        configure_logging=False,
    )

    result = ResearcherAgent(tools, configure_logging=False).run({"query": "market outlook"})

    assert result.completed_tools == ["web_research", "competitor_analysis_tool"]
    assert result.knowledge_base is None
    assert result.sql is None
    assert result.errors == [
        "knowledge_base: RuntimeError: source execution failed",
        "sql: RuntimeError: source execution failed",
    ]
    assert result.findings.confidence_score is not None
    assert result.findings.confidence == result.findings.confidence_score.score
    assert "SQL results: unavailable" in result.findings.confidence_score.explanation


def test_researcher_redacts_chained_authentication_failure_detail() -> None:
    """A wrapped API-key failure must not expose provider details."""

    class InvalidKeySQLService:
        def run(self, question: str) -> None:
            try:
                raise RuntimeError("Incorrect API key provided")
            except RuntimeError as cause:
                raise RuntimeError("SQL generation failed") from cause

    tools = AgentTools(
        web_provider=FakeWebProvider(),
        sql_service=InvalidKeySQLService(),  # type: ignore[arg-type]
        configure_logging=False,
    )

    result = ResearcherAgent(tools, configure_logging=False).run(
        {"query": "market outlook", "required_tools": ["sql"]}
    )

    assert result.errors == [
        "sql: RuntimeError: source execution failed"
    ]


@pytest.mark.parametrize(
    ("query", "expected_tools"),
    [
        (
            "Compare competitor capabilities",
            ["competitor_analysis_tool", "web_research"],
        ),
        (
            "Analyze quarterly sales trends and revenue",
            ["sql", "sales_analysis_tool"],
        ),
        (
            "Summarize enterprise AI market trends",
            ["web_research", "knowledge_base"],
        ),
        (
            "Compare competitors with market trends",
            ["web_research", "competitor_analysis_tool", "sql", "knowledge_base"],
        ),
    ],
)
def test_researcher_executes_only_supervisor_selected_tools(
    query: str, expected_tools: list[ResearchTool]
) -> None:
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sales (region TEXT, revenue INTEGER)"))
        connection.execute(text("INSERT INTO sales VALUES ('North', 100)"))
    tools = AgentTools(
        web_provider=FakeWebProvider(),
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        sql_service=TextToSQLService(engine, FakeGenerator()),
        configure_logging=False,
    )
    required_tools = required_tools_for_query(query)

    result = ResearcherAgent(tools, configure_logging=False).run(
        ResearcherInput(query=query, required_tools=required_tools)
    )

    assert required_tools == expected_tools
    assert result.required_tools == expected_tools
    assert result.completed_tools == expected_tools
    assert result.errors == []
    assert result.findings.confidence_score is not None
    assert result.findings.confidence == result.findings.confidence_score.score


@pytest.mark.parametrize(
    "query",
    [
        "Run a competitor analysis",
        "Summarize market trends",
        "What are the industry trends?",
        "Analyze the AI market",
    ],
)
def test_market_topics_automatically_request_current_external_research(query: str) -> None:
    assert requires_external_research(query) is True
    expanded = build_external_research_query(query)
    assert expanded.startswith(query)
    assert "latest external research sources" in expanded
