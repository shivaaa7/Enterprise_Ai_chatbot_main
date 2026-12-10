"""Generate evaluation samples from real production workflow executions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from research_assistant.agents import ResearcherAgent, SupervisorAgent, WriterAgent
from research_assistant.data_ingestion.json_schemas import EvaluationCase
from research_assistant.models import ApprovalResponse, ApprovalStatus, ResearchFindings
from research_assistant.tools import AgentTools

from .schemas import EvaluationInput


class OfflineWebProvider:
    """Disable external web access while retaining the production web-tool contract."""

    def search(self, query: str, max_results: int) -> list[dict[str, str]]:
        return []

    def fetch(self, url: str) -> dict[str, str]:
        raise RuntimeError("web access is disabled for deterministic evaluation")


def generate_workflow_samples(cases: Sequence[EvaluationCase]) -> list[EvaluationInput]:
    """Run each golden prompt through the production graph and collect its report."""
    from research_assistant.graph import create_research_workflow

    tools = AgentTools(web_provider=OfflineWebProvider(), configure_logging=False)  # type: ignore[arg-type]
    workflow = create_research_workflow(
        SupervisorAgent(configure_logging=False),
        ResearcherAgent(tools, configure_logging=False),
        WriterAgent(configure_logging=False),
        approval_handler=lambda _report: ApprovalResponse(
            status=ApprovalStatus.APPROVED,
            reviewer_id="ci-evaluation",
        ),
    )
    samples: list[EvaluationInput] = []
    for case in cases:
        result: dict[str, Any] = workflow.invoke(
            {
                "user_query": case.prompt,
                "session_id": f"evaluation-{uuid4()}",
                "user_id": "ci-evaluation",
            }
        )
        report = result.get("final_report") or result.get("report")
        findings = result.get("research_findings") or result.get("findings")
        if report is None or not isinstance(findings, ResearchFindings):
            errors = result.get("research_errors", [])
            raise RuntimeError(f"workflow did not generate a report for case {case.id}: {errors}")
        answer = "\n\n".join(report.sections.values())
        contexts = [source.excerpt for source in findings.sources if source.excerpt]
        contexts.extend(result_item.model_dump_json() for result_item in findings.sql_results)
        samples.append(EvaluationInput(case=case, answer=answer, contexts=contexts))
    return samples


__all__ = ["generate_workflow_samples"]
