from __future__ import annotations

import pytest
from pydantic import ValidationError

from research_assistant.confidence import ConfidenceConfig, calculate_confidence
from research_assistant.models import ConfidenceScore


def test_confidence_score_uses_all_evidence_components() -> None:
    result = calculate_confidence(
        web_sources_found=3,
        competitor_records_found=3,
        sql_rows_found=5,
        knowledge_documents_found=3,
        source_identifiers=["web:a", "web:b", "knowledge:policy", "sql:data"],
    )

    assert isinstance(result, ConfidenceScore)
    assert result.score == 0.95
    assert "Web sources: 3/3" in result.explanation
    assert "competitor coverage: 3/3" in result.explanation
    assert "SQL results: available" in result.explanation
    assert "knowledge-base evidence: 3/3" in result.explanation
    assert "source diversity: 4 distinct source(s) (target 4)" in result.explanation
    assert "95% evidence ceiling" in result.explanation


def test_confidence_score_is_zero_without_evidence() -> None:
    result = calculate_confidence(
        web_sources_found=0,
        competitor_records_found=0,
        sql_rows_found=0,
        knowledge_documents_found=0,
        source_identifiers=[],
    )

    assert result.score == 0.0
    assert "SQL results: unavailable" in result.explanation


def test_confidence_formula_weights_and_targets_are_configurable() -> None:
    web_only = ConfidenceConfig(
        web_sources_weight=1.0,
        competitor_coverage_weight=0.0,
        sql_results_weight=0.0,
        knowledge_base_weight=0.0,
        source_diversity_weight=0.0,
        target_web_sources=4,
    )
    diversity_only = ConfidenceConfig(
        web_sources_weight=0.0,
        competitor_coverage_weight=0.0,
        sql_results_weight=0.0,
        knowledge_base_weight=0.0,
        source_diversity_weight=1.0,
        target_source_diversity=4,
    )

    web_result = calculate_confidence(
        web_sources_found=2,
        competitor_records_found=0,
        sql_rows_found=0,
        knowledge_documents_found=0,
        source_identifiers=["web:a", "web:b"],
        config=web_only,
    )
    diversity_result = calculate_confidence(
        web_sources_found=0,
        competitor_records_found=0,
        sql_rows_found=0,
        knowledge_documents_found=0,
        source_identifiers=["web:a", "web:a", "knowledge:b"],
        config=diversity_only,
    )

    assert web_result.score == 0.5
    assert diversity_result.score == 0.5


def test_confidence_configuration_requires_positive_weight() -> None:
    with pytest.raises(ValidationError):
        ConfidenceConfig(
            web_sources_weight=0.0,
            competitor_coverage_weight=0.0,
            sql_results_weight=0.0,
            knowledge_base_weight=0.0,
            source_diversity_weight=0.0,
        )


def test_confidence_rejects_negative_evidence_counts() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_confidence(
            web_sources_found=-1,
            competitor_records_found=0,
            sql_rows_found=0,
            knowledge_documents_found=0,
            source_identifiers=[],
        )
