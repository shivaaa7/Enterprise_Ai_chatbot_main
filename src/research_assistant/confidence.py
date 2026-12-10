"""Configurable evidence-based confidence scoring for research findings."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field, model_validator

from research_assistant.models import ConfidenceScore, StrictModel


class ConfidenceConfig(StrictModel):
    """Weights and coverage targets used by the confidence formula."""

    web_sources_weight: float = Field(default=0.25, ge=0.0)
    competitor_coverage_weight: float = Field(default=0.20, ge=0.0)
    sql_results_weight: float = Field(default=0.20, ge=0.0)
    knowledge_base_weight: float = Field(default=0.20, ge=0.0)
    source_diversity_weight: float = Field(default=0.15, ge=0.0)
    target_web_sources: int = Field(default=3, ge=1)
    target_competitor_records: int = Field(default=3, ge=1)
    target_knowledge_documents: int = Field(default=3, ge=1)
    target_source_diversity: int = Field(default=4, ge=1)
    max_confidence: float = Field(default=0.95, gt=0.0, le=0.95)

    @model_validator(mode="after")
    def require_positive_total_weight(self) -> ConfidenceConfig:
        if self.total_weight <= 0:
            raise ValueError("at least one confidence weight must be greater than zero")
        return self

    @property
    def total_weight(self) -> float:
        """Return the denominator used to normalize configured weights."""
        return (
            self.web_sources_weight
            + self.competitor_coverage_weight
            + self.sql_results_weight
            + self.knowledge_base_weight
            + self.source_diversity_weight
        )


def calculate_confidence(
    *,
    web_sources_found: int,
    competitor_records_found: int,
    sql_rows_found: int,
    knowledge_documents_found: int,
    source_identifiers: Sequence[str],
    config: ConfidenceConfig | None = None,
) -> ConfidenceScore:
    """Calculate normalized confidence from evidence availability and diversity."""
    values = {
        "web_sources_found": web_sources_found,
        "competitor_records_found": competitor_records_found,
        "sql_rows_found": sql_rows_found,
        "knowledge_documents_found": knowledge_documents_found,
    }
    if any(value < 0 for value in values.values()):
        raise ValueError("evidence counts cannot be negative")

    resolved = config or ConfidenceConfig()
    distinct_sources = len(
        {
            " ".join(identifier.casefold().split())
            for identifier in source_identifiers
            if identifier.strip()
        }
    )
    component_scores = {
        "web": min(web_sources_found / resolved.target_web_sources, 1.0),
        "competitor": min(
            competitor_records_found / resolved.target_competitor_records, 1.0
        ),
        "sql": 1.0 if sql_rows_found > 0 else 0.0,
        "knowledge": min(
            knowledge_documents_found / resolved.target_knowledge_documents, 1.0
        ),
        "diversity": min(
            distinct_sources / resolved.target_source_diversity, 1.0
        ),
    }
    weighted_score = (
        component_scores["web"] * resolved.web_sources_weight
        + component_scores["competitor"] * resolved.competitor_coverage_weight
        + component_scores["sql"] * resolved.sql_results_weight
        + component_scores["knowledge"] * resolved.knowledge_base_weight
        + component_scores["diversity"] * resolved.source_diversity_weight
    ) / resolved.total_weight
    score = round(min(weighted_score, resolved.max_confidence), 4)
    explanation = (
        f"Web sources: {web_sources_found}/{resolved.target_web_sources}; "
        f"competitor coverage: {competitor_records_found}/"
        f"{resolved.target_competitor_records}; "
        f"SQL results: {'available' if sql_rows_found else 'unavailable'} "
        f"({sql_rows_found} row(s)); knowledge-base evidence: "
        f"{knowledge_documents_found}/{resolved.target_knowledge_documents}; "
        f"source diversity: {distinct_sources} distinct source(s) "
        f"(target {resolved.target_source_diversity}). "
        f"The configured weighted confidence score is {score:.0%} after applying "
        f"the {resolved.max_confidence:.0%} evidence ceiling."
    )
    return ConfidenceScore(score=score, explanation=explanation)


__all__ = ["ConfidenceConfig", "ConfidenceScore", "calculate_confidence"]
