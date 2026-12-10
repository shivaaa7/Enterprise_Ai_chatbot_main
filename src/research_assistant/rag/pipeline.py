"""End-to-end knowledge-base indexing helpers."""

from __future__ import annotations

from pathlib import Path

from research_assistant.knowledge_base import load_directory
from research_assistant.vectorstore.sqlite_store import (
    SQLiteRetriever,
    create_retriever,
    index_documents,
    open_sqlite_store,
)

from .embeddings import create_openai_embeddings
from .splitter import split_documents


def build_index(
    documents_directory: str | Path,
    *,
    chunk_size: int = 1_000,
    chunk_overlap: int = 150,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> int:
    """Load, split, embed, and persist a knowledge-base directory.

    Returns the number of chunks written to SQLite. The OpenAI API key is read
    from ``OPENAI_API_KEY`` via the application settings.
    """
    documents = load_directory(documents_directory)
    chunks = split_documents(documents, chunk_size, chunk_overlap)
    embeddings = create_openai_embeddings()
    index_documents(chunks, embeddings, persist_directory, collection_name, reset)
    return len(chunks)


def build_retriever(
    *,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    k: int = 5,
) -> SQLiteRetriever:
    """Open the persisted OpenAI-backed index and return its retriever."""
    embeddings = create_openai_embeddings()
    store = open_sqlite_store(persist_directory, collection_name)
    return create_retriever(store, embeddings, k=k)