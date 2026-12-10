"""Strict contracts for Enterprise LLM evaluation runs and dashboard views."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from research_assistant.data_ingestion.json_schemas import EvaluationCase
from research_assistant.models import StrictModel


class EvaluationMetric(StrEnum):
    CORRECTNESS = "correctness"
    FAITHFULNESS = "faithfulness"
    GROUNDEDNESS = "groundedness"
    HALLUCINATION = "hallucination"
    ANSWER_RELEVANCY = "answer_relevancy"


class EvaluationStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    PARTIAL = "partial"


class EvaluationInput(StrictModel):
    """Answer and optional retrieved context to evaluate for one golden case."""

    case: EvaluationCase
    answer: str = Field(min_length=1, max_length=100_000)
    contexts: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("contexts")
    @classmethod
    def _clean_contexts(cls, value: list[str]) -> list[str]:
        return [context.strip() for context in value if context.strip()]


class MetricScore(StrictModel):
    """A normalized metric score and its evaluation evidence."""

    metric: EvaluationMetric
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    passed: bool
    source: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class CaseEvaluation(StrictModel):
    """All metric results for one evaluation-dataset case."""

    case_id: int = Field(ge=1)
    prompt: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    scores: list[MetricScore] = Field(min_length=1)
    status: EvaluationStatus

    @property
    def score_by_metric(self) -> dict[EvaluationMetric, MetricScore]:
        return {score.metric: score for score in self.scores}


class EvaluationReport(StrictModel):
    """Production evaluation report suitable for persistence and dashboards."""

    report_id: UUID = Field(default_factory=uuid4)
    dataset_name: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cases: list[CaseEvaluation] = Field(min_length=1)
    metric_averages: dict[EvaluationMetric, float]
    pass_rate: float = Field(ge=0.0, le=1.0)
    status: EvaluationStatus
    integrations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @field_validator("generated_at")
    @classmethod
    def _timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("generated_at must include timezone information")
        return value


class DashboardMetric(StrictModel):
    """Aggregated metric card model for a dashboard."""

    metric: EvaluationMetric
    average: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    trend: float | None = None


class EvaluationDashboard(StrictModel):
    """Dashboard projection; contains no provider-specific SDK objects."""

    report_id: UUID
    dataset_name: str = Field(min_length=1)
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    metrics: list[DashboardMetric] = Field(min_length=1)
    status: EvaluationStatus
    integration_status: dict[str, str] = Field(default_factory=dict)
    generated_at: datetime

    @classmethod
    def from_report(cls, report: EvaluationReport) -> EvaluationDashboard:
        metric_cards: list[DashboardMetric] = []
        for metric, average in report.metric_averages.items():
            metric_scores = [case.score_by_metric[metric] for case in report.cases]
            threshold = metric_scores[0].threshold
            metric_cards.append(
                DashboardMetric(
                    metric=metric,
                    average=average,
                    threshold=threshold,
                    pass_rate=sum(score.passed for score in metric_scores) / len(metric_scores),
                )
            )
        return cls(
            report_id=report.report_id,
            dataset_name=report.dataset_name,
            total_cases=len(report.cases),
            passed_cases=sum(case.status is EvaluationStatus.PASSED for case in report.cases),
            failed_cases=sum(case.status is EvaluationStatus.FAILED for case in report.cases),
            metrics=metric_cards,
            status=report.status,
            integration_status={name: "enabled" for name in report.integrations},
            generated_at=report.generated_at,
        )


__all__ = [
    "CaseEvaluation",
    "DashboardMetric",
    "EvaluationDashboard",
    "EvaluationInput",
    "EvaluationMetric",
    "EvaluationReport",
    "EvaluationStatus",
    "MetricScore",
]
