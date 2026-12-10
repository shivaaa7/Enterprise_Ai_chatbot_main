"""Profiling utilities for knowledge-base documents.

Complements ``research_assistant.data_ingestion.profiling`` (structured
dataset profiling) with unstructured-document profiling: word/character
counts, Markdown heading counts, and manifest presence checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from .loaders import load_documents
from .manifest import KB_MANIFEST, KBDocumentSpec


@dataclass(frozen=True)
class DocumentProfile:
    """Presence and size/structure profile for one knowledge-base document."""

    file_name: str
    category: str
    present: bool
    file_type: str | None
    word_count: int
    char_count: int
    heading_count: int
    source_path: str | None


def profile_manifest(
    directory: str | Path, manifest: tuple[KBDocumentSpec, ...] = KB_MANIFEST
) -> tuple[DocumentProfile, ...]:
    """Profile each manifest document, reporting missing files instead of failing.

    This allows the ingestion layer to run before all knowledge-base files
    have been uploaded, while still surfacing gaps in the profiling report.
    """
    root = Path(directory)
    profiles: list[DocumentProfile] = []
    for spec in manifest:
        path = root / spec.file_name
        if not path.is_file():
            profiles.append(
                DocumentProfile(
                    file_name=spec.file_name,
                    category=spec.category,
                    present=False,
                    file_type=None,
                    word_count=0,
                    char_count=0,
                    heading_count=0,
                    source_path=None,
                )
            )
            continue

        documents = load_documents([path])
        text = "\n".join(document.page_content for document in documents)
        words, chars, headings = _profile_text(text)
        profiles.append(
            DocumentProfile(
                file_name=spec.file_name,
                category=spec.category,
                present=True,
                file_type=path.suffix.lstrip("."),
                word_count=words,
                char_count=chars,
                heading_count=headings,
                source_path=str(path),
            )
        )
    return tuple(profiles)


def profile_documents(documents: list[Document]) -> tuple[DocumentProfile, ...]:
    """Profile already-loaded documents grouped by source file (e.g. legacy PDFs/DOCX)."""
    by_source: dict[str, list[Document]] = {}
    for document in documents:
        source = document.metadata.get("source", "unknown")
        by_source.setdefault(source, []).append(document)

    profiles: list[DocumentProfile] = []
    for source, docs in by_source.items():
        text = "\n".join(document.page_content for document in docs)
        words, chars, headings = _profile_text(text)
        profiles.append(
            DocumentProfile(
                file_name=docs[0].metadata.get("file_name", Path(source).name),
                category="legacy",
                present=True,
                file_type=docs[0].metadata.get("file_type"),
                word_count=words,
                char_count=chars,
                heading_count=headings,
                source_path=source,
            )
        )
    return tuple(profiles)


def _profile_text(text: str) -> tuple[int, int, int]:
    words = len(text.split())
    chars = len(text)
    headings = sum(1 for line in text.splitlines() if line.strip().startswith("#"))
    return words, chars, headings
