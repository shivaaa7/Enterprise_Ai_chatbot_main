"""Dataset schemas and lightweight validation primitives.

The ingestion layer deliberately validates CSV files before writing them to
SQLite. This keeps downstream agents independent from file-format details and
makes malformed source data visible at ingestion time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

Coercer = Callable[[str], Any]


def as_text(value: str) -> str:
    return value.strip()


def as_int(value: str) -> int:
    return int(value.strip())


def as_float(value: str) -> float:
    return float(value.strip())


def as_date(value: str) -> date:
    return date.fromisoformat(value.strip())


@dataclass(frozen=True)
class ColumnSchema:
    """Expected CSV column and its conversion function."""

    name: str
    coerce: Coercer
    sqlite_type: str
    nullable: bool = False


@dataclass(frozen=True)
class DatasetSchema:
    """Expected structure for one source dataset."""

    name: str
    columns: tuple[ColumnSchema, ...]
    description: str
    primary_key: str | None = None

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


SCHEMAS: dict[str, DatasetSchema] = {
    "competitors": DatasetSchema(
        name="competitors",
        description="Competitor/company master data and market indicators.",
        primary_key="competitor_id",
        columns=(
            ColumnSchema("competitor_id", as_int, "INTEGER"),
            ColumnSchema("company_name", as_text, "TEXT"),
            ColumnSchema("industry", as_text, "TEXT"),
            ColumnSchema("headquarters", as_text, "TEXT"),
            ColumnSchema("CEO", as_text, "TEXT"),
            ColumnSchema("website", as_text, "TEXT"),
            ColumnSchema("market_share", as_float, "REAL"),
            ColumnSchema("employee_count", as_int, "INTEGER"),
            ColumnSchema("annual_revenue_million", as_float, "REAL"),
        ),
    ),
    "products": DatasetSchema(
        name="products",
        description="Products offered by competitors and their commercial attributes.",
        primary_key="product_id",
        columns=(
            ColumnSchema("product_id", as_text, "TEXT"),
            ColumnSchema("competitor_id", as_int, "INTEGER"),
            ColumnSchema("product_name", as_text, "TEXT"),
            ColumnSchema("category", as_text, "TEXT"),
            ColumnSchema("launch_date", as_date, "TEXT"),
            ColumnSchema("pricing_model", as_text, "TEXT"),
            ColumnSchema("subscription_price", as_float, "REAL"),
            ColumnSchema("ai_features", as_text, "TEXT"),
            ColumnSchema("target_market", as_text, "TEXT"),
        ),
    ),
    "pricing_comparison": DatasetSchema(
        name="pricing_comparison",
        description="Comparable product pricing and enterprise support attributes.",
        columns=(
            ColumnSchema("company_name", as_text, "TEXT"),
            ColumnSchema("product_name", as_text, "TEXT"),
            ColumnSchema("monthly_price", as_float, "REAL"),
            ColumnSchema("annual_price", as_float, "REAL"),
            ColumnSchema("free_trial", as_text, "TEXT"),
            ColumnSchema("enterprise_support", as_text, "TEXT"),
        ),
    ),
    "quarterly_sales": DatasetSchema(
        name="quarterly_sales",
        description="Quarterly competitor revenue, customer movement, and churn metrics.",
        primary_key="sales_id",
        columns=(
            ColumnSchema("sales_id", as_int, "INTEGER"),
            ColumnSchema("competitor_id", as_int, "INTEGER"),
            ColumnSchema("year", as_int, "INTEGER"),
            ColumnSchema("quarter", as_text, "TEXT"),
            ColumnSchema("revenue_million", as_float, "REAL"),
            ColumnSchema("growth_percent", as_float, "REAL"),
            ColumnSchema("new_customers", as_int, "INTEGER"),
            ColumnSchema("renewals", as_int, "INTEGER"),
            ColumnSchema("churn_rate", as_float, "REAL"),
        ),
    ),
    "market_news": DatasetSchema(
        name="market_news",
        description="Dated market events and sentiment signals associated with companies.",
        primary_key="news_id",
        columns=(
            ColumnSchema("news_id", as_int, "INTEGER"),
            ColumnSchema("date", as_date, "TEXT"),
            ColumnSchema("company_name", as_text, "TEXT"),
            ColumnSchema("headline", as_text, "TEXT"),
            ColumnSchema("category", as_text, "TEXT"),
            ColumnSchema("sentiment", as_text, "TEXT"),
            ColumnSchema("source", as_text, "TEXT"),
            ColumnSchema("url", as_text, "TEXT"),
        ),
    ),
    "research_requests": DatasetSchema(
        name="research_requests",
        description="Research questions submitted to the assistant.",
        primary_key="request_id",
        columns=(
            ColumnSchema("request_id", as_int, "INTEGER"),
            ColumnSchema("request", as_text, "TEXT"),
        ),
    ),
}
