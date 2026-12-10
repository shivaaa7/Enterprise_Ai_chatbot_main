from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from research_assistant.models import (
    AgentResponse,
    AgentStatus,
    ApprovalResponse,
    ApprovalStatus,
    ConfidenceScore,
    MemoryEntry,
    MemoryType,
    ReportOutput,
    ResearchFindings,
    ResearchRequest,
    SQLQuery,
    SQLResult,
)


def test_models_accept_valid_strict_payloads() -> None:
    query = SQLQuery(query="SELECT company_name FROM competitors", purpose="Find competitors")
    result = SQLResult(
        columns=["company_name"],
        rows=[{"company_name": "Example Inc."}],
        row_count=1,
        query=query,
    )
    request = ResearchRequest(query="Compare enterprise pricing")
    findings = ResearchFindings(
        request_id=request.request_id,
        summary="Pricing was compared.",
        key_findings=["Example Inc. has enterprise support."],
        confidence=0.9,
        confidence_score=ConfidenceScore(
            score=0.9,
            explanation="Multiple independent evidence categories were available.",
        ),
        sql_results=[result],
    )
    report = ReportOutput(
        title="Pricing comparison",
        executive_summary=findings.summary,
        sections={"Findings": findings.key_findings[0]},
        confidence_score=findings.confidence_score,
    )

    assert report.title == "Pricing comparison"
    assert report.confidence_score is not None
    assert report.confidence_score.score == 0.9
    assert MemoryEntry(memory_type=MemoryType.SEMANTIC, content="A saved fact").importance == 0.5
    assert AgentResponse(
        agent_name="researcher",
        status=AgentStatus.SUCCESS,
        response="Done",
        confidence=1.0,
    ).status is AgentStatus.SUCCESS
    assert ApprovalResponse(
        status=ApprovalStatus.APPROVED,
        reviewer_id="reviewer-1",
        reviewed_at=datetime.now(UTC),
    ).status is ApprovalStatus.APPROVED


def test_models_reject_coercion_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ResearchRequest(query=123)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ResearchRequest(query="Valid", unexpected="not allowed")  # type: ignore[call-arg]


def test_sql_query_rejects_writes() -> None:
    with pytest.raises(ValidationError):
        SQLQuery(query="DELETE FROM competitors", purpose="not allowed")


def test_cross_field_validation_is_enforced() -> None:
    with pytest.raises(ValidationError):
        ApprovalResponse(status=ApprovalStatus.REJECTED, reviewer_id="reviewer-1")
    with pytest.raises(ValidationError):
        SQLResult(
            columns=["name"],
            rows=[{"name": "Example"}],
            row_count=0,
            query=SQLQuery(query="SELECT name FROM products", purpose="Find products"),
        )
    with pytest.raises(ValidationError, match="confidence must equal"):
        ResearchFindings(
            summary="Evidence summary.",
            key_findings=["Finding"],
            confidence=0.4,
            confidence_score=ConfidenceScore(
                score=0.8,
                explanation="Evidence indicates a higher confidence value.",
            ),
        )