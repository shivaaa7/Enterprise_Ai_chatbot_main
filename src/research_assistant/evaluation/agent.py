"""EvaluationAgent public API.

This agent owns evaluation only. It does not route research, invoke tools, or
implement Safety, MCP, or A2A behavior.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from .schemas import EvaluationDashboard, EvaluationReport
from .service import EvaluationService


class EvaluationAgent:
    """Evaluate generated answers against the configured golden dataset."""

    name = "EvaluationAgent"

    def __init__(self, service: EvaluationService) -> None:
        self.service = service

    def run(
        self,
        answers: Mapping[int, str],
        contexts: Mapping[int, Iterable[str]] | None = None,
    ) -> EvaluationReport:
        """Run evaluation and return the validated report."""
        return self.service.evaluate(answers, contexts)

    def dashboard(
        self,
        answers: Mapping[int, str],
        contexts: Mapping[int, Iterable[str]] | None = None,
    ) -> EvaluationDashboard:
        """Run evaluation and return the dashboard projection."""
        return EvaluationDashboard.from_report(self.run(answers, contexts))


def create_evaluation_agent(
    dataset_path: str | Path,
    *,
    service: EvaluationService | None = None,
) -> EvaluationAgent:
    """Create an agent using the supplied dataset and optional service override."""
    return EvaluationAgent(service or EvaluationService(dataset_path))


__all__ = ["EvaluationAgent", "create_evaluation_agent"]
