"""Evaluation-Driven Development workflow orchestration.

The workflow makes an evaluation plan a prerequisite for development and
requires the validation report to pass both quality and regression gates.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from research_assistant.logger import get_logger, log_event
from research_assistant.models import StrictModel

from .integrations import LangSmithAdapter, PromptfooAdapter, RAGASAdapter
from .schemas import EvaluationMetric, EvaluationReport
from .service import EvaluationService

LOGGER = get_logger("evaluation.edd")


class EvaluationWorkflowError(RuntimeError):
    """Raised when the evaluation-first workflow cannot continue."""


class EvaluationGateError(EvaluationWorkflowError):
    """Raised when an evaluation quality or regression gate fails."""


class RequirementSpec(StrictModel):
    """Versioned product requirement that owns an evaluation plan."""

    requirement_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    acceptance_criteria: list[str] = Field(min_length=1)


class EvaluationDefinition(StrictModel):
    """Versioned definition of the evaluation used by a requirement."""

    evaluation_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    dataset_path: str = Field(min_length=1)
    integrations: list[str] = Field(default_factory=list)

    @field_validator("integrations")
    @classmethod
    def normalize_integrations(cls, value: list[str]) -> list[str]:
        return sorted({integration.strip().lower() for integration in value if integration.strip()})


class EvaluationVersion(StrictModel):
    """Persistable audit record for an evaluation definition version."""

    version_id: UUID = Field(default_factory=uuid4)
    evaluation_id: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    requirement_id: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    integrations: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value


class EvaluationVersionStore:
    """Small JSON-backed version store suitable for CI and local deployments."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._versions: dict[tuple[str, str], EvaluationVersion] = {}
        self._load()

    def save(self, version: EvaluationVersion) -> EvaluationVersion:
        key = (version.evaluation_id, version.version)
        if key in self._versions:
            raise EvaluationWorkflowError(
                f"evaluation version already exists: {version.evaluation_id}@{version.version}"
            )
        self._versions[key] = version
        self._persist()
        return version

    def get(self, evaluation_id: str, version: str) -> EvaluationVersion:
        try:
            return self._versions[(evaluation_id, version)]
        except KeyError as exc:
            raise EvaluationWorkflowError(
                f"evaluation version not found: {evaluation_id}@{version}"
            ) from exc

    def list(self, evaluation_id: str | None = None) -> tuple[EvaluationVersion, ...]:
        values: Iterable[EvaluationVersion] = self._versions.values()
        if evaluation_id is not None:
            values = (item for item in values if item.evaluation_id == evaluation_id)
        return tuple(sorted(values, key=lambda item: (item.evaluation_id, item.version)))

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise EvaluationWorkflowError("evaluation version store must contain a JSON array")
        for item in payload:
            version = EvaluationVersion.model_validate_json(json.dumps(item))
            self._versions[(version.evaluation_id, version.version)] = version

    def _persist(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [item.model_dump(mode="json") for item in self.list()]
        fd, temporary = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=2, sort_keys=True)
                file.write("\n")
            Path(temporary).replace(self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)


class EvaluationGate(StrictModel):
    """Quality and regression thresholds applied before promotion."""

    minimum_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    metric_thresholds: dict[EvaluationMetric, float] = Field(default_factory=dict)
    maximum_regression_drop: float = Field(default=0.0, ge=0.0, le=1.0)

    def check(
        self,
        report: EvaluationReport,
        baseline: EvaluationReport | None = None,
    ) -> GateResult:
        failures: list[str] = []
        if report.pass_rate < self.minimum_pass_rate:
            failures.append(
                f"pass_rate {report.pass_rate:.4f} < {self.minimum_pass_rate:.4f}"
            )
        for metric, threshold in self.metric_thresholds.items():
            actual = report.metric_averages.get(metric, 0.0)
            if actual < threshold:
                failures.append(f"{metric.value} {actual:.4f} < {threshold:.4f}")
        regression = RegressionEvaluation.from_reports(baseline, report)
        if regression.maximum_drop > self.maximum_regression_drop:
            failures.append(
                f"regression_drop {regression.maximum_drop:.4f} > "
                f"{self.maximum_regression_drop:.4f}"
            )
        return GateResult(passed=not failures, failures=failures, regression=regression)


class RegressionEvaluation(StrictModel):
    """Comparison between a baseline report and a candidate report."""

    baseline_report_id: UUID | None = None
    candidate_report_id: UUID
    pass_rate_delta: float = 0.0
    metric_deltas: dict[EvaluationMetric, float] = Field(default_factory=dict)
    maximum_drop: float = Field(default=0.0, ge=0.0)

    @classmethod
    def from_reports(
        cls, baseline: EvaluationReport | None, candidate: EvaluationReport
    ) -> RegressionEvaluation:
        if baseline is None:
            return cls(candidate_report_id=candidate.report_id)
        deltas = {
            metric: round(
                candidate.metric_averages.get(metric, 0.0)
                - baseline.metric_averages.get(metric, 0.0),
                4,
            )
            for metric in EvaluationMetric
        }
        return cls(
            baseline_report_id=baseline.report_id,
            candidate_report_id=candidate.report_id,
            pass_rate_delta=round(candidate.pass_rate - baseline.pass_rate, 4),
            metric_deltas=deltas,
            maximum_drop=max(
                [0.0, -(candidate.pass_rate - baseline.pass_rate)]
                + [-deltas.get(metric, 0.0) for metric in EvaluationMetric]
            ),
        )


class GateResult(StrictModel):
    """Serializable outcome of an evaluation gate check."""

    passed: bool
    failures: list[str] = Field(default_factory=list)
    regression: RegressionEvaluation


class EvaluationPlan(StrictModel):
    """Requirement plus the immutable evaluation version used to test it."""

    requirement: RequirementSpec
    evaluation: EvaluationVersion
    gate: EvaluationGate


class EvaluationWorkflowResult(StrictModel):
    """Evidence produced by the complete Requirement → Validation flow."""

    plan: EvaluationPlan
    baseline_report: EvaluationReport
    validation_report: EvaluationReport
    baseline_gate: GateResult
    validation_gate: GateResult
    developed_answers: dict[int, str]
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("completed_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("completed_at must include timezone information")
        return value


class EvaluationFirstWorkflow:
    """Orchestrate Requirement → Evaluation → Development → Validation."""

    def __init__(
        self,
        service: EvaluationService,
        *,
        versions: EvaluationVersionStore | None = None,
        gate: EvaluationGate | None = None,
    ) -> None:
        self.service = service
        self.versions = versions or EvaluationVersionStore()
        self.gate = gate or EvaluationGate()

    @classmethod
    def with_integrations(
        cls,
        dataset_path: str | Path,
        *,
        promptfoo_config: str | Path | None = None,
        enable_ragas: bool = True,
        enable_langsmith: bool = True,
        versions: EvaluationVersionStore | None = None,
        gate: EvaluationGate | None = None,
    ) -> EvaluationFirstWorkflow:
        """Build a workflow using the optional Promptfoo, RAGAS, and LangSmith adapters."""
        config = Path(promptfoo_config) if promptfoo_config is not None else None
        service = EvaluationService(
            dataset_path,
            promptfoo=PromptfooAdapter(config) if config is not None else None,
            ragas=RAGASAdapter() if enable_ragas else None,
            langsmith=LangSmithAdapter() if enable_langsmith else None,
        )
        return cls(service, versions=versions, gate=gate)

    def prepare(
        self,
        requirement: RequirementSpec,
        definition: EvaluationDefinition,
        *,
        gate: EvaluationGate | None = None,
    ) -> EvaluationPlan:
        version = self.versions.save(
            EvaluationVersion(
                evaluation_id=definition.evaluation_id,
                version=definition.version,
                requirement_id=requirement.requirement_id,
                dataset_path=definition.dataset_path,
                integrations=definition.integrations,
            )
        )
        plan = EvaluationPlan(requirement=requirement, evaluation=version, gate=gate or self.gate)
        log_event(
            LOGGER,
            "evaluation.plan.created",
            requirement_id=requirement.requirement_id,
            evaluation_id=version.evaluation_id,
            evaluation_version=version.version,
        )
        return plan

    def evaluate(
        self,
        plan: EvaluationPlan,
        answers: Mapping[int, str],
        contexts: Mapping[int, Iterable[str]] | None = None,
        *,
        baseline: EvaluationReport | None = None,
    ) -> tuple[EvaluationReport, GateResult]:
        report = self.service.evaluate(answers, contexts)
        result = plan.gate.check(report, baseline)
        log_event(
            LOGGER,
            "evaluation.gate.checked",
            report_id=str(report.report_id),
            passed=result.passed,
            failures=result.failures,
        )
        return report, result

    def run(
        self,
        requirement: RequirementSpec,
        definition: EvaluationDefinition,
        baseline_answers: Mapping[int, str],
        develop: Callable[[EvaluationReport], Mapping[int, str]],
        *,
        baseline_contexts: Mapping[int, Iterable[str]] | None = None,
        validation_contexts: Mapping[int, Iterable[str]] | None = None,
    ) -> EvaluationWorkflowResult:
        """Run all four EDD stages and block development on a failed baseline gate."""
        plan = self.prepare(requirement, definition)
        baseline_report, baseline_gate = self.evaluate(plan, baseline_answers, baseline_contexts)
        if not baseline_gate.passed:
            raise EvaluationGateError(
                "baseline evaluation gate failed: " + "; ".join(baseline_gate.failures)
            )

        log_event(
            LOGGER,
            "evaluation.development.started",
            requirement_id=requirement.requirement_id,
        )
        developed_answers = dict(develop(baseline_report))
        log_event(
            LOGGER,
            "evaluation.development.completed",
            requirement_id=requirement.requirement_id,
            answer_count=len(developed_answers),
        )
        validation_report, validation_gate = self.evaluate(
            plan,
            developed_answers,
            validation_contexts,
            baseline=baseline_report,
        )
        if not validation_gate.passed:
            raise EvaluationGateError(
                "validation evaluation gate failed: " + "; ".join(validation_gate.failures)
            )
        log_event(
            LOGGER,
            "evaluation.workflow.completed",
            requirement_id=requirement.requirement_id,
            evaluation_version=plan.evaluation.version,
        )
        return EvaluationWorkflowResult(
            plan=plan,
            baseline_report=baseline_report,
            validation_report=validation_report,
            baseline_gate=baseline_gate,
            validation_gate=validation_gate,
            developed_answers=developed_answers,
        )


__all__ = [
    "EvaluationDefinition",
    "EvaluationFirstWorkflow",
    "EvaluationGate",
    "EvaluationGateError",
    "EvaluationPlan",
    "EvaluationVersion",
    "EvaluationVersionStore",
    "EvaluationWorkflowError",
    "EvaluationWorkflowResult",
    "GateResult",
    "RegressionEvaluation",
    "RequirementSpec",
]
