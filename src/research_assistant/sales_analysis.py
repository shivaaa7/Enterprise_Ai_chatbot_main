"""Structured sales analysis backed by quarterly CSV and SQLite data."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from pydantic import Field
from sqlalchemy import create_engine

from research_assistant.logger import get_logger, log_event
from research_assistant.models import (
    ProductPerformance,
    SalesAnalysis,
    SQLQuery,
    SQLResult,
    StrictModel,
    TextToSQLResponse,
)
from research_assistant.text_to_sql.service import SQLGenerator, TextToSQLService

LOGGER = get_logger("sales_analysis")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SALES_INTENTS = (
    "sales",
    "revenue",
    "growth",
    "quarterly performance",
    "business performance",
)


class SalesAnalysisResult(StrictModel):
    """Complete structured sales analysis and its SQL evidence."""

    analyses: list[SalesAnalysis] = Field(default_factory=list)
    sql_results: list[SQLResult] = Field(default_factory=list)
    top_products: list[str] = Field(default_factory=list)
    product_performance: list[ProductPerformance] = Field(default_factory=list)
    total_revenue: float = Field(default=0.0, ge=0.0)
    best_quarter: str | None = None
    revenue_trend: str = Field(min_length=1)
    records_processed: int = Field(ge=0)
    csv_loaded: bool
    database_loaded: bool


class SalesSQLGenerator(SQLGenerator):
    """Generate a deterministic aggregate sales query for business questions."""

    def generate(self, question: str, schema: str) -> SQLQuery:
        if "quarterly_sales" not in schema:
            raise ValueError("quarterly_sales table is unavailable")
        return SQLQuery(
            query=(
                "SELECT CAST(year AS TEXT) || CHAR(32) || quarter AS quarter, "
                "ROUND(SUM(revenue_million), 2) AS revenue, "
                "ROUND(AVG(growth_percent), 2) AS growth_rate "
                "FROM quarterly_sales GROUP BY year, quarter "
                "ORDER BY year, CASE quarter WHEN :q1 THEN 1 WHEN :q2 THEN 2 "
                "WHEN :q3 THEN 3 ELSE 4 END"
            ),
            parameters={"q1": "Q1", "q2": "Q2", "q3": "Q3"},
            purpose=f"Analyze quarterly revenue and growth for: {question}",
        )


class SalesAnalysisService:
    """Run validated SQL analysis and derive business performance insights."""

    def __init__(
        self,
        quarterly_sales_path: str | Path | None = None,
        database_path: str | Path | None = None,
        text_to_sql_service: TextToSQLService | None = None,
        products_path: str | Path | None = None,
    ) -> None:
        data_directory = PROJECT_ROOT / "data" / "sqlite"
        self.quarterly_sales_path = Path(
            quarterly_sales_path or data_directory / "quarterly_sales.csv"
        )
        self.database_path = Path(database_path or data_directory / "sales.db")
        self.products_path = Path(
            products_path or self.quarterly_sales_path.with_name("products.csv")
        )
        self._text_to_sql = text_to_sql_service

    def run_sql(self, question: str) -> TextToSQLResponse:
        """Run question to SQL generation, validation, and execution."""
        self._prepare_sources()
        return self._service().run(question)

    def analyze(self, question: str) -> SalesAnalysisResult:
        """Execute sales SQL and convert the results into business insights."""
        csv_rows = self._prepare_sources()
        response = self._service().run(question)
        quarterly_result = response.result
        top_product_result = self._service().execute(
            SQLQuery(
                query=(
                    "SELECT p.product_name, ROUND(SUM(q.revenue_million / "
                    "(SELECT COUNT(*) FROM products p2 "
                    "WHERE p2.competitor_id = q.competitor_id)), 2) AS revenue "
                    "FROM products p JOIN quarterly_sales q "
                    "ON p.competitor_id = q.competitor_id "
                    "GROUP BY p.product_name ORDER BY revenue DESC LIMIT 5"
                ),
                purpose="Find products associated with the highest-revenue competitors",
            )
        )
        top_products = [
            str(row["product_name"])
            for row in top_product_result.rows
            if row.get("product_name") is not None
        ]
        product_performance = [
            ProductPerformance(
                product_name=str(row["product_name"]),
                revenue=float(row.get("revenue") or 0.0),
            )
            for row in top_product_result.rows
            if row.get("product_name") is not None
        ]
        analyses = self._build_analyses(quarterly_result, top_products)
        best = max(analyses, key=lambda item: item.revenue, default=None)
        total_revenue = round(sum(item.revenue for item in analyses), 2)
        trend = _revenue_trend(analyses)
        log_event(
            LOGGER,
            "sales_analysis",
            status="success",
            records_processed=len(csv_rows),
        )
        return SalesAnalysisResult(
            analyses=analyses,
            sql_results=[quarterly_result, top_product_result],
            top_products=top_products,
            product_performance=product_performance,
            total_revenue=total_revenue,
            best_quarter=best.quarter if best else None,
            revenue_trend=trend,
            records_processed=len(csv_rows),
            csv_loaded=self.quarterly_sales_path.is_file(),
            database_loaded=self.database_path.is_file(),
        )

    def _service(self) -> TextToSQLService:
        if self._text_to_sql is None:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(f"sqlite:///{self.database_path.as_posix()}", future=True)
            self._text_to_sql = TextToSQLService(engine, SalesSQLGenerator())
        return self._text_to_sql

    def _prepare_sources(self) -> list[dict[str, str]]:
        rows = self._read_csv()
        product_rows = self._read_csv(self.products_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS quarterly_sales ("
                "sales_id INTEGER PRIMARY KEY, competitor_id INTEGER, year INTEGER, "
                "quarter TEXT, revenue_million REAL, growth_percent REAL, "
                "new_customers INTEGER, renewals INTEGER, churn_rate REAL)"
            )
            if rows and self._table_count(connection, "quarterly_sales") != len(rows):
                connection.execute("DELETE FROM quarterly_sales")
                connection.executemany(
                    "INSERT INTO quarterly_sales VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            int(row["sales_id"]),
                            int(row["competitor_id"]),
                            int(row["year"]),
                            row["quarter"],
                            float(row["revenue_million"]),
                            float(row["growth_percent"]),
                            int(row["new_customers"]),
                            int(row["renewals"]),
                            float(row["churn_rate"]),
                        )
                        for row in rows
                    ],
                )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS products ("
                "product_id TEXT PRIMARY KEY, competitor_id INTEGER, product_name TEXT)"
            )
            if product_rows and self._table_count(connection, "products") != len(product_rows):
                connection.execute("DELETE FROM products")
                connection.executemany(
                    "INSERT INTO products (product_id, competitor_id, product_name) "
                    "VALUES (?, ?, ?)",
                    [
                        (
                            row["product_id"],
                            int(row["competitor_id"]),
                            row["product_name"],
                        )
                        for row in product_rows
                    ],
                )
            connection.commit()
        return rows

    def _read_csv(self, path: Path | None = None) -> list[dict[str, str]]:
        source_path = path or self.quarterly_sales_path
        if not source_path.is_file():
            return []
        with source_path.open("r", encoding="utf-8-sig", newline="") as source:
            return [dict(row) for row in csv.DictReader(source)]

    @staticmethod
    def _table_count(connection: sqlite3.Connection, table: str) -> int:
        return int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    @staticmethod
    def _build_analyses(
        result: SQLResult, top_products: list[str]
    ) -> list[SalesAnalysis]:
        rows = result.rows
        revenues = [float(row.get("revenue") or 0.0) for row in rows]
        best_revenue = max(revenues, default=0.0)
        analyses: list[SalesAnalysis] = []
        for index, row in enumerate(rows):
            quarter = str(row.get("quarter") or "Unknown quarter")
            revenue = float(row.get("revenue") or 0.0)
            growth = float(row.get("growth_rate") or 0.0)
            insights = [
                f"Quarterly revenue was ${revenue:,.2f}M.",
                f"Average growth was {growth:.2f}%.",
            ]
            if revenue == best_revenue and revenue > 0:
                insights.append("This was the best quarter by revenue.")
            if index > 0:
                previous = revenues[index - 1]
                direction = "increased" if revenue >= previous else "decreased"
                insights.append(
                    f"Revenue {direction} by ${abs(revenue - previous):,.2f}M "
                    "from the previous quarter."
                )
            if top_products:
                insights.append(
                    "Top products associated with leading revenue contributors: "
                    + ", ".join(top_products)
                    + "."
                )
            analyses.append(
                SalesAnalysis(
                    quarter=quarter,
                    revenue=revenue,
                    growth_rate=growth,
                    key_insights=insights,
                )
            )
        return analyses


def is_sales_intent(question: str) -> bool:
    """Return whether a question requests sales or business performance analysis."""
    normalized = " ".join(question.lower().split())
    return any(intent in normalized for intent in SALES_INTENTS)


def _revenue_trend(analyses: list[SalesAnalysis]) -> str:
    if len(analyses) < 2:
        return "Insufficient quarterly history to determine a revenue trend."
    change = analyses[-1].revenue - analyses[0].revenue
    direction = "upward" if change > 0 else "downward" if change < 0 else "flat"
    return (
        f"Revenue trend is {direction}; the latest quarter differs from the earliest "
        f"quarter by ${abs(change):,.2f}M."
    )


__all__ = [
    "SALES_INTENTS",
    "SalesAnalysisResult",
    "SalesAnalysisService",
    "SalesSQLGenerator",
    "is_sales_intent",
]
