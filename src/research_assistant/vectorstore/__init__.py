"""SQLite vector-store utilities."""

from .sqlite_store import (
    SQLiteRetriever,
    SQLiteVectorStore,
    create_retriever,
    create_sqlite_store,
    deduplicate_documents,
    index_documents,
    open_sqlite_store,
)

__all__ = [
    "SQLiteRetriever",
    "SQLiteVectorStore",
    "create_sqlite_store",
    "create_retriever",
    "deduplicate_documents",
    "index_documents",
    "open_sqlite_store",
]