"""Generate a consolidated Milestone 4 data + knowledge-base profiling report.

Runs two independent, reusable ingestion/profiling passes and merges the
results into a single JSON report:

1. JSON/config/database artifacts under ``data/documents`` (evaluation dataset,
   guardrail dataset, MCP config, agent registry, sales.db).
2. Knowledge-base documents: the Milestone 4 manifest under
   ``data/knowledge_base`` plus the legacy PDF/DOCX documents under
   ``data/documents``.

The existing Milestone 3 CSV-to-SQLite pipeline (``competitors.csv``,
``products.csv``, ``quarterly_sales.csv``, etc.) is unaffected; run
``scripts/ingest_datasets.py`` separately to refresh ``data/dataset_summary.json``,
which is merged into this report when present.

Run from the repository root after installing project dependencies:

    python scripts/generate_data_profile.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from research_assistant.data_ingestion import Milestone4DatasetIngestionService  # noqa: E402
from research_assistant.knowledge_base import (  # noqa: E402
    KB_MANIFEST,
    load_directory,
    profile_documents,
    profile_manifest,
)


def main() -> None:
    milestone4_service = Milestone4DatasetIngestionService(
        data_directory=ROOT / "data" / "documents"
    )
    milestone4_report = milestone4_service.ingest_all()

    kb_manifest_profiles = profile_manifest(ROOT / "data" / "knowledge_base", KB_MANIFEST)
    legacy_documents = load_directory(ROOT / "data" / "documents")
    legacy_profiles = profile_documents(legacy_documents)

    csv_summary_path = ROOT / "data" / "dataset_summary.json"
    csv_summary = (
        json.loads(csv_summary_path.read_text(encoding="utf-8"))
        if csv_summary_path.is_file()
        else None
    )

    report = {
        "generated_at": milestone4_report.generated_at,
        "csv_datasets": csv_summary,
        "json_and_database_artifacts": milestone4_report.to_dict(),
        "knowledge_base": {
            "manifest_documents": [asdict(profile) for profile in kb_manifest_profiles],
            "legacy_documents": [asdict(profile) for profile in legacy_profiles],
        },
    }

    output_path = ROOT / "data" / "profiling_report.json"
    output_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    missing_kb_docs = [
        p["file_name"]
        for p in report["knowledge_base"]["manifest_documents"]
        if not p["present"]
    ]
    print(f"Profiling report written to {output_path}")
    if missing_kb_docs:
        print(
            "Note: the following Milestone 4 knowledge-base documents are not yet "
            f"present in data/knowledge_base/: {', '.join(missing_kb_docs)}"
        )


if __name__ == "__main__":
    main()
