"""Evaluation orchestration over the Milestone 4 evaluation dataset."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from research_assistant.data_ingestion import load_evaluation_dataset
from research_assistant.data_ingestion.json_schemas import EvaluationCase
from research_assistant.logger import get_logger, log_event

from .integrations import (
    EvaluationIntegrationError,
    LangSmithAdapter,
    PromptfooAdapter,
    RAGASAdapter,
    SemanticJudgeAdapter,
)
from .metrics import DEFAULT_THRESHOLDS, score_case
from .schemas import (
    CaseEvaluation,
    EvaluationInput,
    EvaluationMetric,
    EvaluationReport,
    EvaluationStatus,
    MetricScore,
)

logger = get_logger("evaluation")


def _merge_provider_scores(
    case_id: int, baseline: list[MetricScore], provider_results: list[Any]
) -> list[MetricScore]:
    """Overlay provider (RAGAS/Promptfoo) scores onto the deterministic baseline."""
    merged = {score.metric: score for score in baseline}
    for result in provider_results:
        for metric, value in result.scores.get(case_id, {}).items():
            existing = merged[metric]
            merged[metric] = existing.model_copy(
                update={
                    "score": round(value, 4),
                    "passed": value >= existing.threshold,
                    "source": result.provider,
                    "explanation": result.explanations.get(case_id, {}).get(
                        metric, existing.explanation
                    ),
                }
            )
    return [merged[metric] for metric in EvaluationMetric]


def evaluate_live_report(
    *,
    query: str,
    answer: str,
    reference: str,
    contexts: Iterable[str],
    thresholds: Mapping[EvaluationMetric, float] | None = None,
    semantic_judge: SemanticJudgeAdapter | None = None,
    ragas: RAGASAdapter | None = None,
) -> EvaluationReport:
    """Semantically score the generated report against its query and evidence.

    Live evaluation does not fall back to lexical overlap. A missing, failed,
    or partial semantic result produces an explicit failed report so the UI can
    never represent an unevaluated answer as having passed its quality gate.
    ``ragas`` remains accepted for backward compatibility but must return all
    required metrics to satisfy this contract.
    """
    resolved_contexts = list(contexts)
    resolved_thresholds = {**DEFAULT_THRESHOLDS, **dict(thresholds or {})}
    sample = EvaluationInput(
        case=EvaluationCase(
            id=1,
            prompt=query,
            expected_answer=answer,
            ground_truth=reference,
            retrieved_contexts=resolved_contexts,
            correctness=0.0,
            groundedness=0.0,
            faithfulness=0.0,
            hallucination=False,
        ),
        answer=answer,
        contexts=resolved_contexts,
    )
    judge = semantic_judge or ragas
    if judge is None or not judge.available:
        return _failed_live_report(
            sample,
            resolved_thresholds,
            integration="semantic_judge (unavailable)",
            error="Semantic judge is unavailable",
        )
    try:
        result = judge.evaluate([sample])
    except EvaluationIntegrationError as exc:
        return _failed_live_report(
            sample,
            resolved_thresholds,
            integration=f"{judge.provider_name} (failed)",
            error=f"Semantic judge failed: {exc}",
        )
    except Exception:
        logger.exception("Unexpected semantic judge failure")
        return _failed_live_report(
            sample,
            resolved_thresholds,
            integration=f"{judge.provider_name} (failed)",
            error="Semantic judge failed unexpectedly",
        )

    metric_values = result.scores.get(1, {})
    missing_metrics = set(EvaluationMetric) - set(metric_values)
    if missing_metrics:
        missing = ", ".join(sorted(metric.value for metric in missing_metrics))
        return _failed_live_report(
            sample,
            resolved_thresholds,
            integration=f"{result.provider} (incomplete)",
            error=f"Semantic judge omitted required metrics: {missing}",
        )
    explanations = result.explanations.get(1, {})
    scores = [
        MetricScore(
            metric=metric,
            score=round(metric_values[metric], 4),
            threshold=resolved_thresholds[metric],
            passed=metric_values[metric] >= resolved_thresholds[metric],
            source=result.provider,
            explanation=explanations.get(metric, "Semantic judge assessment"),
        )
        for metric in EvaluationMetric
    ]
    failed = [score for score in scores if not score.passed]
    status = EvaluationStatus.PASSED if not failed else EvaluationStatus.FAILED
    case = CaseEvaluation(case_id=1, prompt=query, answer=answer, scores=scores, status=status)
    return EvaluationReport(
        dataset_name="live_query",
        dataset_path="live",
        cases=[case],
        metric_averages={score.metric: score.score for score in scores},
        pass_rate=1.0 if status is EvaluationStatus.PASSED else 0.0,
        status=status,
        integrations=[f"{result.provider} (live query)"],
    )


def _failed_live_report(
    sample: EvaluationInput,
    thresholds: Mapping[EvaluationMetric, float],
    *,
    integration: str,
    error: str,
) -> EvaluationReport:
    """Build an auditable fail-closed result when semantic scoring cannot complete."""
    scores = [
        MetricScore(
            metric=metric,
            score=0.0,
            threshold=thresholds[metric],
            passed=False,
            source="semantic_judge_unavailable",
            explanation=error,
        )
        for metric in EvaluationMetric
    ]
    case = CaseEvaluation(
        case_id=sample.case.id,
        prompt=sample.case.prompt,
        answer=sample.answer,
        scores=scores,
        status=EvaluationStatus.FAILED,
    )
    return EvaluationReport(
        dataset_name="live_query",
        dataset_path="live",
        cases=[case],
        metric_averages={score.metric: score.score for score in scores},
        pass_rate=0.0,
        status=EvaluationStatus.FAILED,
        integrations=[integration],
        errors=[error],
    )


class EvaluationService:
    """Run deterministic evaluation with optional provider score enrichment."""

    def __init__(
        self,
        dataset_path: str | Path,
        *,
        promptfoo: PromptfooAdapter | None = None,
        ragas: RAGASAdapter | None = None,
        langsmith: LangSmithAdapter | None = None,
        thresholds: Mapping[EvaluationMetric, float] | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.promptfoo = promptfoo
        self.ragas = ragas
        self.langsmith = langsmith
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)

    def load_inputs(
        self, answers: Mapping[int, str], contexts: Mapping[int, Iterable[str]] | None = None
    ) -> list[EvaluationInput]:
        """Load golden cases and pair them with generated answers by case id."""
        cases = load_evaluation_dataset(self.dataset_path)
        context_map = contexts or {}
        missing = [case.id for case in cases if case.id not in answers]
        if missing:
            raise ValueError(f"Missing generated answers for evaluation case(s): {missing}")
        return [
            EvaluationInput(
                case=case,
                answer=answers[case.id],
                contexts=list(context_map.get(case.id, [])),
            )
            for case in cases
        ]

    def evaluate(
        self,
        answers: Mapping[int, str],
        contexts: Mapping[int, Iterable[str]] | None = None,
    ) -> EvaluationReport:
        """Evaluate answers and return a validated, serializable report."""
        samples = self.load_inputs(answers, contexts)
        provider_results = []
        integrations: list[str] = ["deterministic_baseline"]
        if self.ragas is not None:
            provider_results.append(self.ragas.evaluate(samples))
            if self.ragas.available:
                integrations.append(self.ragas.provider_name)
        if self.promptfoo is not None:
            provider_results.append(self.promptfoo.evaluate(samples))
            if self.promptfoo.available:
                integrations.append(self.promptfoo.provider_name)

        case_reports: list[CaseEvaluation] = []
        for sample in samples:
            baseline = score_case(sample, self.thresholds)
            scores = _merge_provider_scores(sample.case.id, baseline, provider_results)
            failed = [score for score in scores if not score.passed]
            status = EvaluationStatus.PASSED if not failed else EvaluationStatus.FAILED
            case_reports.append(
                CaseEvaluation(
                    case_id=sample.case.id,
                    prompt=sample.case.prompt,
                    answer=sample.answer,
                    scores=scores,
                    status=status,
                )
            )

        averages = {
            metric: round(
                sum(case.score_by_metric[metric].score for case in case_reports)
                / len(case_reports),
                4,
            )
            for metric in EvaluationMetric
        }
        report = EvaluationReport(
            dataset_name=self.dataset_path.stem,
            dataset_path=str(self.dataset_path),
            cases=case_reports,
            metric_averages=averages,
            pass_rate=sum(case.status is EvaluationStatus.PASSED for case in case_reports)
            / len(case_reports),
            status=(
                EvaluationStatus.PASSED
                if all(case.status is EvaluationStatus.PASSED for case in case_reports)
                else EvaluationStatus.FAILED
            ),
            integrations=integrations,
        )
        if self.langsmith is not None and self.langsmith.publish(
            str(report.report_id), samples, {case.case_id: case.scores for case in case_reports}
        ):
            report.integrations.append(self.langsmith.provider_name)
        log_event(
            logger,
            "evaluation.completed",
            report_id=str(report.report_id),
            case_count=len(report.cases),
            pass_rate=report.pass_rate,
            score=report.pass_rate,
            hallucination_score=report.metric_averages[EvaluationMetric.HALLUCINATION],
            integrations=report.integrations,
        )
        return report


__all__ = ["EvaluationService", "evaluate_live_report"]
