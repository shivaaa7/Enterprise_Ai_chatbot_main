from pathlib import Path

import pytest

from research_assistant.evaluation import (
    EvaluationDefinition,
    EvaluationFirstWorkflow,
    EvaluationGate,
    EvaluationGateError,
    EvaluationMetric,
    EvaluationVersion,
    EvaluationVersionStore,
    EvaluationWorkflowError,
    RequirementSpec,
)
from research_assistant.evaluation.service import EvaluationService

DATASET = Path(__file__).parents[1] / "data" / "documents" / "evaluation_dataset.json"


def requirement() -> RequirementSpec:
    return RequirementSpec(
        requirement_id="REQ-SALES-001",
        title="Sales summary",
        description="Provide an accurate quarterly sales summary.",
        acceptance_criteria=["The answer matches the evaluation ground truth."],
    )


def definition(version: str = "1.0.0") -> EvaluationDefinition:
    return EvaluationDefinition(
        evaluation_id="sales-summary-eval",
        version=version,
        dataset_path=str(DATASET),
        integrations=["Promptfoo", "ragas", "langsmith", "ragas"],
    )


def good_answers() -> dict[int, str]:
    return {1: "Summary of quarterly sales", 2: "Acme Corp"}


def test_version_store_persists_immutable_evaluation_versions(tmp_path: Path) -> None:
    path = tmp_path / "evaluation-versions.json"
    store = EvaluationVersionStore(path)
    version = EvaluationVersion(
        evaluation_id="eval-1",
        version="1.0.0",
        requirement_id="REQ-1",
        dataset_path=str(DATASET),
    )
    store.save(version)

    loaded = EvaluationVersionStore(path)
    assert loaded.get("eval-1", "1.0.0").version_id == version.version_id
    with pytest.raises(EvaluationWorkflowError, match="already exists"):
        loaded.save(version)


def test_workflow_enforces_requirement_evaluation_development_validation() -> None:
    workflow = EvaluationFirstWorkflow(
        EvaluationService(DATASET),
        gate=EvaluationGate(minimum_pass_rate=0.0, maximum_regression_drop=0.0),
    )
    result = workflow.run(
        requirement(),
        definition(),
        good_answers(),
        lambda baseline: good_answers(),
    )

    assert result.plan.requirement.requirement_id == "REQ-SALES-001"
    assert result.plan.evaluation.version == "1.0.0"
    assert result.baseline_gate.passed
    assert result.validation_gate.passed
    assert result.validation_gate.regression.maximum_drop == 0.0


def test_failed_baseline_gate_blocks_development() -> None:
    workflow = EvaluationFirstWorkflow(
        EvaluationService(DATASET),
        gate=EvaluationGate(minimum_pass_rate=1.0),
    )
    developed = False

    def develop(baseline: object) -> dict[int, str]:
        nonlocal developed
        developed = True
        return good_answers()

    with pytest.raises(EvaluationGateError, match="baseline evaluation gate failed"):
        workflow.run(requirement(), definition(), {1: "wrong", 2: "wrong"}, develop)
    assert not developed


def test_regression_gate_detects_metric_drop() -> None:
    workflow = EvaluationFirstWorkflow(
        EvaluationService(DATASET),
        gate=EvaluationGate(minimum_pass_rate=0.0, maximum_regression_drop=0.0),
    )
    plan = workflow.prepare(requirement(), definition("2.0.0"))
    baseline, _ = workflow.evaluate(plan, good_answers())
    candidate, gate = workflow.evaluate(plan, {1: "wrong", 2: "wrong"}, baseline=baseline)

    assert candidate.metric_averages[EvaluationMetric.CORRECTNESS] < baseline.metric_averages[
        EvaluationMetric.CORRECTNESS
    ]
    assert not gate.passed
    assert gate.regression.maximum_drop > 0.0
