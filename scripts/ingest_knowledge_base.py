"""Index governed enterprise documents for the production RAG retriever."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    """Build a fresh persisted index from the enterprise knowledge base."""
    from research_assistant.rag import build_index

    count = build_index(
        ROOT / "data" / "knowledge_base",
        persist_directory=ROOT / "data" / "sqlite" / "vectors",
        collection_name="research_documents",
        reset=True,
    )
    print(f"Indexed {count} governed knowledge-base chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
