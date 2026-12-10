"""Structured competitor and pricing dataset analysis."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

from pydantic import Field

from research_assistant.logger import get_logger, log_event
from research_assistant.models import CompetitorAnalysis, StrictModel

LOGGER = get_logger("competitor_analysis")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class CompetitorAnalysisResult(StrictModel):
    """Complete result from the competitor dataset analysis."""

    analyses: list[CompetitorAnalysis] = Field(default_factory=list)
    records_processed: int = Field(ge=0)
    competitors_loaded: bool
    pricing_loaded: bool


class _CompetitorRecord(StrictModel):
    """Normalized record containing all extracted dataset attributes."""

    competitor_name: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    features: list[str] = Field(default_factory=list)
    pricing: str = Field(min_length=1)
    strengths: list[str] = Field(min_length=1)
    weaknesses: list[str] = Field(default_factory=list)
    market_position: str = Field(min_length=1)
    market_share: float = Field(ge=0.0)
    annual_revenue_million: float = Field(ge=0.0)
    monthly_price: float | None = Field(default=None, ge=0.0)
    annual_price: float | None = Field(default=None, ge=0.0)
    free_trial: bool | None = None
    enterprise_support: bool | None = None
    threat_level: Literal["critical", "high", "moderate", "low"]
    threat_rationale: str = Field(min_length=1)


class CompetitorAnalysisService:
    """Load and compare competitor and pricing CSV datasets."""

    def __init__(
        self,
        competitors_path: str | Path | None = None,
        pricing_path: str | Path | None = None,
    ) -> None:
        data_directory = PROJECT_ROOT / "data" / "sqlite"
        self.competitors_path = Path(competitors_path or data_directory / "competitors.csv")
        self.pricing_path = Path(pricing_path or data_directory / "pricing_comparison.csv")

    def analyze(self, query: str = "") -> CompetitorAnalysisResult:
        """Check both files, normalize matching rows, and create insights."""
        competitor_rows = self._read_csv(self.competitors_path)
        pricing_rows = self._read_csv(self.pricing_path)
        pricing_by_company = {
            row.get("company_name", "").strip(): row for row in pricing_rows
        }
        records: list[_CompetitorRecord] = []
        for row in competitor_rows:
            company = row.get("company_name", "").strip()
            if not company:
                continue
            pricing_row = pricing_by_company.get(company, {})
            records.append(self._normalize(row, pricing_row))

        analyses = [
            CompetitorAnalysis(
                competitor_name=record.competitor_name,
                product_name=record.product_name,
                pricing=record.pricing,
                strengths=record.strengths,
                weaknesses=record.weaknesses,
                market_share=record.market_share,
                annual_revenue_million=record.annual_revenue_million,
                monthly_price=record.monthly_price,
                annual_price=record.annual_price,
                free_trial=record.free_trial,
                enterprise_support=record.enterprise_support,
                threat_level=record.threat_level,
                threat_rationale=record.threat_rationale,
            )
            for record in records
        ]
        status = "success" if records else "no_data"
        log_event(
            LOGGER,
            "competitor_analysis",
            status=status,
            records_processed=len(records),
        )
        return CompetitorAnalysisResult(
            analyses=analyses,
            records_processed=len(records),
            competitors_loaded=self.competitors_path.is_file(),
            pricing_loaded=self.pricing_path.is_file(),
        )

    @staticmethod
    def _read_csv(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            return [dict(row) for row in csv.DictReader(source)]

    @staticmethod
    def _normalize(
        competitor: dict[str, str], pricing: dict[str, str]
    ) -> _CompetitorRecord:
        company = competitor["company_name"].strip()
        industry = competitor.get("industry", "").strip() or "Unspecified"
        market_share = _as_float(competitor.get("market_share", "0"))
        revenue = _as_float(competitor.get("annual_revenue_million", "0"))
        monthly = pricing.get("monthly_price", "N/A").strip() or "N/A"
        annual = pricing.get("annual_price", "N/A").strip() or "N/A"
        trial = pricing.get("free_trial", "Unknown").strip() or "Unknown"
        enterprise = pricing.get("enterprise_support", "Unknown").strip() or "Unknown"
        product = pricing.get("product_name", "Platform")
        product = product.strip() or "Platform"
        position = _market_position(market_share)
        monthly_price = _as_optional_float(monthly)
        annual_price = _as_optional_float(annual)
        free_trial = _as_optional_bool(trial)
        enterprise_support = _as_optional_bool(enterprise)
        threat_level, threat_rationale = _threat_assessment(
            market_share, revenue, enterprise_support
        )
        features = [industry, f"Free trial: {trial}", f"Enterprise support: {enterprise}"]
        strengths = [
            f"{position} market position with {market_share:.2f}% market share",
            f"Annual revenue of ${revenue:.0f} million",
            f"Features: {', '.join(features)}",
        ]
        if enterprise.lower() == "yes":
            strengths.append("Enterprise support available")
        weaknesses: list[str] = []
        if trial.lower() != "yes":
            weaknesses.append("No free trial")
        if market_share < 5:
            weaknesses.append("Limited market share")
        if monthly != "N/A" and _as_float(monthly) >= 70:
            weaknesses.append("Higher monthly price point")
        if not weaknesses:
            weaknesses.append("Limited weaknesses identified in the supplied datasets")
        return _CompetitorRecord(
            competitor_name=company,
            product_name=product,
            features=features,
            pricing=(
                f"${monthly}/month; ${annual}/year; free trial: {trial}; "
                f"enterprise support: {enterprise}"
            ),
            strengths=strengths,
            weaknesses=weaknesses,
            market_position=position,
            market_share=market_share,
            annual_revenue_million=revenue,
            monthly_price=monthly_price,
            annual_price=annual_price,
            free_trial=free_trial,
            enterprise_support=enterprise_support,
            threat_level=threat_level,
            threat_rationale=threat_rationale,
        )


def _as_float(value: str) -> float:
    try:
        return float(value.replace("$", "").replace(",", "").strip())
    except (AttributeError, ValueError):
        return 0.0


def _as_optional_float(value: str) -> float | None:
    if value.strip().casefold() in {"", "n/a", "unknown"}:
        return None
    return _as_float(value)


def _as_optional_bool(value: str) -> bool | None:
    normalized = value.strip().casefold()
    if normalized == "yes":
        return True
    if normalized == "no":
        return False
    return None


def _threat_assessment(
    market_share: float, revenue: float, enterprise_support: bool | None
) -> tuple[Literal["critical", "high", "moderate", "low"], str]:
    level: Literal["critical", "high", "moderate", "low"]
    if market_share >= 15 and revenue >= 2_500:
        level = "critical"
    elif market_share >= 15 or revenue >= 2_500:
        level = "high"
    elif market_share >= 10 or revenue >= 1_000:
        level = "moderate"
    else:
        level = "low"
    support = "with" if enterprise_support else "without confirmed"
    rationale = (
        f"{market_share:.2f}% market share, ${revenue:.0f}M annual revenue, "
        f"{support} enterprise support"
    )
    return level, rationale


def _market_position(market_share: float) -> str:
    if market_share >= 15:
        return "Leader"
    if market_share >= 10:
        return "Established"
    return "Emerging"


__all__ = ["CompetitorAnalysis", "CompetitorAnalysisResult", "CompetitorAnalysisService"]
