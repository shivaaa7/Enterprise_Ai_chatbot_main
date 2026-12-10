from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from research_assistant.data_ingestion import load_evaluation_dataset
from research_assistant.evaluation.service import EvaluationService
from research_assistant.models import (
    ApprovalResponse,
    ApprovalStatus,
    ReportOutput,
    SourceReference,
    SourceType,
)
from research_assistant.ui.components import (
    _evidence_row,
    _quality_gate_status,
    report_to_markdown,
    report_to_pdf,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_report_markdown_contains_sections_and_approval() -> None:
    report = ReportOutput(
        title="Executive Report",
        executive_summary="Summary",
        sections={
            "Executive Summary": "Summary",
            "Recommendations": "- Validate pricing",
        },
        approval=ApprovalResponse(
            status=ApprovalStatus.APPROVED,
            reviewer_id="manager-1",
            comments="Approved.",
        ),
    )

    markdown = report_to_markdown(report)

    assert "# Executive Report" in markdown
    assert "## Executive Summary" in markdown
    assert "## Recommendations" in markdown
    assert "Status: approved" in markdown
    assert "Reviewer: manager-1" in markdown


def test_report_pdf_is_downloadable() -> None:
    report = ReportOutput(
        title="Executive Report",
        executive_summary="Summary",
        sections={"Executive Summary": "Summary"},
    )

    pdf = report_to_pdf(report)

    assert pdf.startswith(b"%PDF-")


def test_evidence_row_preserves_citation_and_provenance() -> None:
    source = SourceReference(
        source="knowledge-base://pricing",
        title="Pricing policy",
        locator="page 4",
        excerpt="The standard plan costs $99 per month.",
        source_type=SourceType.KNOWLEDGE_BASE,
        citation_id="KB-01",
    )

    row = _evidence_row(source, 1)

    assert row == {
        "citation": "KB-01",
        "type": "knowledge_base",
        "source": "Pricing policy",
        "locator": "page 4",
        "retrieved context": "The standard plan costs $99 per month.",
    }


def test_quality_gate_requires_every_metric_to_pass() -> None:
    dataset = PROJECT_ROOT / "data" / "documents" / "evaluation_dataset.json"
    cases = load_evaluation_dataset(dataset)
    answers = {case.id: case.expected_answer for case in cases}
    contexts = {case.id: case.retrieved_contexts for case in cases}

    report = EvaluationService(dataset).evaluate(answers, contexts)

    assert report.status.value == "failed"
    assert _quality_gate_status(report) == "FAILED"


def test_streamlit_entrypoint_imports_without_pythonpath() -> None:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import runpy; "
                "runpy.run_path('src/research_assistant/ui/app.py', run_name='ui_import_test')"
            ),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
