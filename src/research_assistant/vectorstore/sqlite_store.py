"""SQLite-backed vector storage and retrieval using only the Python standard library."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from research_assistant.config.settings import get_settings
from research_assistant.logger import get_logger, log_event

LOGGER = get_logger("vectorstore")
MAX_RETRIEVAL_RESULTS = 5
DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD = 0.8
DEFAULT_MMR_RELEVANCE_WEIGHT = 0.7


class SQLiteVectorStore:
    """Persist document chunks and their embeddings in a SQLite database."""

    def __init__(self, database_path: str | Path, collection_name: str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._initialize()

    def add_documents(
        self,
        documents: Sequence[Document],
        embeddings: Sequence[Sequence[float]],
        ids: Sequence[str],
    ) -> None:
        """Insert documents and precomputed embeddings into the collection."""
        if not (len(documents) == len(embeddings) == len(ids)):
            raise ValueError("documents, embeddings, and ids must have the same length")
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT OR IGNORE INTO vector_documents
                    (id, collection_name, content, metadata, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        document_id,
                        self.collection_name,
                        document.page_content,
                        json.dumps(document.metadata, default=str),
                        json.dumps(list(embedding)),
                    )
                    for document_id, document, embedding in zip(
                        ids, documents, embeddings, strict=True
                    )
                ],
            )

    def delete_collection(self) -> None:
        """Delete all vectors belonging to this collection."""
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM vector_documents WHERE collection_name = ?",
                (self.collection_name,),
            )

    def similarity_search_with_score(
        self,
        query_embedding: Sequence[float],
        k: int = MAX_RETRIEVAL_RESULTS,
        *,
        similarity_threshold: float = DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    ) -> list[tuple[Document, float]]:
        """Return unique, scored documents after diversity-aware reranking."""
        _validate_retrieval_settings(k, similarity_threshold)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT content, metadata, embedding
                FROM vector_documents
                WHERE collection_name = ?
                """,
                (self.collection_name,),
            ).fetchall()

        ranked = sorted(
            (
                (
                    _cosine_similarity(query_embedding, embedding),
                    Document(
                        page_content=row["content"],
                        metadata=json.loads(row["metadata"]),
                    ),
                    embedding,
                )
                for row in rows
                for embedding in [json.loads(row["embedding"])]
            ),
            reverse=True,
            key=lambda item: item[0],
        )
        unique_documents = deduplicate_documents(
            [document for _, document, _ in ranked],
            embeddings=[embedding for _, _, embedding in ranked],
            scores=[score for score, _, _ in ranked],
            similarity_threshold=similarity_threshold,
            limit=k,
        )
        log_event(
            LOGGER,
            "rag_retrieval",
            documents_before=len(ranked),
            documents_after=len(unique_documents),
        )
        return [
            (document, float(document.metadata["retrieval_score"]))
            for document in unique_documents
        ]

    def similarity_search(
        self, query_embedding: Sequence[float], k: int = MAX_RETRIEVAL_RESULTS
    ) -> list[Document]:
        """Return at most five unique documents with retrieval scores in metadata."""
        return [
            document
            for document, _ in self.similarity_search_with_score(query_embedding, k)
        ]

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_documents (
                    id TEXT PRIMARY KEY,
                    collection_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vector_documents_collection
                ON vector_documents (collection_name)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection


class SQLiteRetriever:
    """LangChain-style retriever backed by ``SQLiteVectorStore``."""

    def __init__(self, store: SQLiteVectorStore, embeddings: Embeddings, k: int) -> None:
        self.store = store
        self.embeddings = embeddings
        self.k = k

    def invoke(self, query: str) -> list[Document]:
        """Embed a query with OpenAI and return relevant documents."""
        query_embedding = self.embeddings.embed_query(query)
        return self.store.similarity_search(query_embedding, self.k)

    def get_relevant_documents(self, query: str) -> list[Document]:
        """Compatibility alias for older LangChain calling conventions."""
        return self.invoke(query)


def create_sqlite_store(
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
) -> SQLiteVectorStore:
    """Open the local SQLite vector database, creating it when necessary."""
    if persist_directory is None or collection_name is None:
        settings = get_settings()
        directory = Path(
            persist_directory or settings.vectorstore_persist_directory
        )
        resolved_collection_name = collection_name or settings.vectorstore_collection_name
    else:
        directory = Path(persist_directory)
        resolved_collection_name = collection_name
    database_path = directory if directory.suffix.lower() == ".db" else directory / "vectors.db"
    return SQLiteVectorStore(database_path, resolved_collection_name)


def index_documents(
    documents: Sequence[Document],
    embeddings: Embeddings,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> SQLiteVectorStore:
    """Embed and persist exact-duplicate-free document chunks in SQLite."""
    store = create_sqlite_store(persist_directory, collection_name)
    if reset:
        store.delete_collection()
    unique_documents = deduplicate_documents(documents, limit=len(documents)) if documents else []
    if unique_documents:
        vectors = embeddings.embed_documents(
            [document.page_content for document in unique_documents]
        )
        store.add_documents(
            unique_documents,
            vectors,
            [_document_id(store.collection_name, document) for document in unique_documents],
        )
    return store


def open_sqlite_store(
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
) -> SQLiteVectorStore:
    """Open an existing SQLite vector collection."""
    return create_sqlite_store(persist_directory, collection_name)


def create_retriever(
    store: SQLiteVectorStore,
    embeddings: Embeddings,
    k: int = MAX_RETRIEVAL_RESULTS,
    **_: Any,
) -> SQLiteRetriever:
    """Create a retriever that uses cosine similarity over stored vectors."""
    _validate_retrieval_settings(k, DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD)
    return SQLiteRetriever(store, embeddings, k)


def deduplicate_documents(
    documents: Sequence[Document],
    *,
    embeddings: Sequence[Sequence[float]] | None = None,
    scores: Sequence[float] | None = None,
    similarity_threshold: float = DEFAULT_DUPLICATE_SIMILARITY_THRESHOLD,
    limit: int = MAX_RETRIEVAL_RESULTS,
    relevance_weight: float = DEFAULT_MMR_RELEVANCE_WEIGHT,
) -> list[Document]:
    """Remove duplicate chunks and rerank unique evidence for relevance and diversity.

    Exact normalized text is always removed. Near duplicates are removed when either
    embedding cosine similarity or lexical token similarity is greater than the
    configured threshold. When retrieval scores are supplied, maximal marginal
    relevance (MMR) balances query relevance with novelty.
    """
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between zero and one")
    if not 0.0 <= relevance_weight <= 1.0:
        raise ValueError("relevance_weight must be between zero and one")
    if embeddings is not None and len(embeddings) != len(documents):
        raise ValueError("embeddings and documents must have the same length")
    if scores is not None and len(scores) != len(documents):
        raise ValueError("scores and documents must have the same length")
    if not documents:
        return []

    relevance_scores = list(scores) if scores is not None else [0.0] * len(documents)
    ordered_indices = sorted(
        range(len(documents)), key=lambda index: relevance_scores[index], reverse=True
    )
    remaining: list[int] = []
    exact_contents: set[str] = set()
    for index in ordered_indices:
        normalized = _normalize_content(documents[index].page_content)
        if normalized in exact_contents:
            continue
        exact_contents.add(normalized)
        remaining.append(index)

    selected: list[int] = []
    rerank_scores: dict[int, float] = {}
    while remaining and len(selected) < limit:
        eligible: list[tuple[float, float, int, int]] = []
        for index in remaining:
            max_similarity = max(
                (
                    _document_similarity(
                        documents[index],
                        documents[selected_index],
                        embeddings[index] if embeddings is not None else None,
                        embeddings[selected_index] if embeddings is not None else None,
                    )
                    for selected_index in selected
                ),
                default=0.0,
            )
            if max_similarity > similarity_threshold:
                continue
            rerank_score = (
                relevance_scores[index]
                if not selected
                else relevance_weight * relevance_scores[index]
                - (1.0 - relevance_weight) * max_similarity
            )
            eligible.append((rerank_score, relevance_scores[index], -index, index))
        if not eligible:
            break
        rerank_score, _, _, best_index = max(eligible)
        selected.append(best_index)
        rerank_scores[best_index] = rerank_score
        remaining = [
            index
            for index in remaining
            if index != best_index
            and _document_similarity(
                documents[index],
                documents[best_index],
                embeddings[index] if embeddings is not None else None,
                embeddings[best_index] if embeddings is not None else None,
            )
            <= similarity_threshold
        ]

    results: list[Document] = []
    for index in selected:
        metadata = dict(documents[index].metadata)
        if scores is not None:
            metadata["retrieval_score"] = float(relevance_scores[index])
            metadata["rerank_score"] = float(rerank_scores[index])
        results.append(
            Document(page_content=documents[index].page_content, metadata=metadata)
        )
    return results


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def _document_similarity(
    left: Document,
    right: Document,
    left_embedding: Sequence[float] | None,
    right_embedding: Sequence[float] | None,
) -> float:
    lexical_similarity = _token_cosine_similarity(left.page_content, right.page_content)
    if left_embedding is None or right_embedding is None:
        return lexical_similarity
    return max(
        lexical_similarity,
        _cosine_similarity(left_embedding, right_embedding),
    )


def _token_cosine_similarity(left: str, right: str) -> float:
    left_tokens = Counter(re.findall(r"\w+", left.casefold()))
    right_tokens = Counter(re.findall(r"\w+", right.casefold()))
    if not left_tokens or not right_tokens:
        return 0.0
    shared = left_tokens.keys() & right_tokens.keys()
    dot_product = sum(left_tokens[token] * right_tokens[token] for token in shared)
    left_norm = math.sqrt(sum(count * count for count in left_tokens.values()))
    right_norm = math.sqrt(sum(count * count for count in right_tokens.values()))
    return dot_product / (left_norm * right_norm)


def _normalize_content(content: str) -> str:
    return " ".join(content.casefold().split())


def _document_id(collection_name: str, document: Document) -> str:
    content = f"{collection_name}\0{_normalize_content(document.page_content)}"
    return sha256(content.encode("utf-8")).hexdigest()


def _validate_retrieval_settings(k: int, similarity_threshold: float) -> None:
    if not 1 <= k <= MAX_RETRIEVAL_RESULTS:
        raise ValueError(f"k must be between one and {MAX_RETRIEVAL_RESULTS}")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between zero and one")