from __future__ import annotations

import sqlite3

import pytest

from research_assistant.sales_analysis import SalesAnalysisService, is_sales_intent
from research_assistant.tools import AgentTools


@pytest.mark.parametrize(
    "question",
    [
        "Show sales by quarter",
        "Analyze revenue trends",
        "What is our growth?",
        "Summarize quarterly performance",
        "Review business performance",
    ],
)
def test_sales_intents_are_detected(question: str) -> None:
    assert is_sales_intent(question) is True


def _create_sales_sources(tmp_path):
    csv_path = tmp_path / "quarterly_sales.csv"
    csv_path.write_text(
        "sales_id,competitor_id,year,quarter,revenue_million,growth_percent,"
        "new_customers,renewals,churn_rate\n"
        "1,1,2025,Q1,100,5,10,20,2\n"
        "2,1,2025,Q2,150,10,15,25,1\n"
        "3,2,2025,Q1,200,8,20,30,3\n"
        "4,2,2025,Q2,250,12,25,35,2\n",
        encoding="utf-8",
    )
    database_path = tmp_path / "sales.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TABLE products (product_id TEXT, competitor_id INTEGER, "
            "product_name TEXT)"
        )
        connection.executemany(
            "INSERT INTO products VALUES (?, ?, ?)",
            [("p1", 1, "Alpha"), ("p2", 2, "Beta")],
        )
        connection.commit()
    return csv_path, database_path


def test_sales_analysis_runs_validated_sql_and_builds_insights(tmp_path) -> None:
    csv_path, database_path = _create_sales_sources(tmp_path)
    service = SalesAnalysisService(csv_path, database_path)

    result = service.analyze("Compare quarterly revenue and growth")

    assert result.csv_loaded is True
    assert result.database_loaded is True
    assert result.records_processed == 4
    assert len(result.analyses) == 2
    assert result.analyses[0].quarter == "2025 Q1"
    assert result.analyses[0].revenue == 300.0
    assert result.analyses[1].growth_rate == 11.0
    assert result.best_quarter == "2025 Q2"
    assert result.top_products[0] == "Beta"
    assert result.product_performance[0].product_name == "Beta"
    assert result.product_performance[0].revenue == 450.0
    assert result.total_revenue == 700.0
    assert "upward" in result.revenue_trend
    assert len(result.sql_results) == 2


def test_sales_analysis_tool_and_sql_tool_route_sales_questions(tmp_path) -> None:
    csv_path, database_path = _create_sales_sources(tmp_path)
    service = SalesAnalysisService(csv_path, database_path)
    tools = AgentTools(sales_analysis_service=service, configure_logging=False)

    analysis = tools.sales_analysis_tool.invoke(
        {"question": "Show quarterly business performance"}
    )
    sql = tools.sql.invoke({"question": "Show quarterly revenue"})

    assert analysis.best_quarter == "2025 Q2"
    assert analysis.analyses[0].key_insights
    assert sql.result.result.rows[0]["quarter"] == "2025 Q1"
    assert sql.sales_analysis is not None
    assert sql.sales_analysis.total_revenue == 700.0
    assert sql.sales_analysis.product_performance[0].product_name == "Beta"


def test_sales_analysis_loads_products_csv_without_prebuilt_table(tmp_path) -> None:
    csv_path, database_path = _create_sales_sources(tmp_path)
    with sqlite3.connect(database_path) as connection:
        connection.execute("DROP TABLE products")
        connection.commit()
    (tmp_path / "products.csv").write_text(
        "product_id,competitor_id,product_name\n"
        "p1,1,Alpha\n"
        "p2,2,Beta\n",
        encoding="utf-8",
    )

    result = SalesAnalysisService(csv_path, database_path).analyze("Show revenue")

    assert result.total_revenue == 700.0
    assert [item.product_name for item in result.product_performance] == ["Beta", "Alpha"]
