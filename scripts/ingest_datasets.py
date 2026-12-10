"""Ingest project CSV datasets into SQLite and write a JSON summary.

Run from the repository root after installing project dependencies. The script
uses only the standard library and the reusable data_ingestion module.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    from research_assistant.data_ingestion import DataIngestionService

    service = DataIngestionService(
        data_directory=ROOT / "data" / "sqlite",
        database_url=f"sqlite:///{ROOT / 'data' / 'sqlite' / 'research_assistant.db'}",
    )
    report = service.ingest_all()
    output_path = ROOT / "data" / "dataset_summary.json"
    report.write_json(output_path)
    print(f"Ingested {len(report.datasets)} datasets; summary written to {output_path}")
