from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from research_assistant.knowledge_base import load_docx, load_text
from research_assistant.rag.splitter import split_documents
from research_assistant.vectorstore.sqlite_store import (
    SQLiteVectorStore,
    create_retriever,
    deduplicate_documents,
    index_documents,
)


class KeywordEmbeddings(Embeddings):
    """Small deterministic embedding implementation for tests only."""

    keywords = ("pricing", "sales", "security")

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(keyword)) for keyword in self.keywords]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_docx_loader_preserves_text_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "faq.docx"
    source = DocxDocument()
    source.add_paragraph("Pricing is reviewed quarterly.")
    source.add_paragraph("Contact the sales team for a quote.")
    source.save(path)

    documents = load_docx(path)

    assert len(documents) == 1
    assert "Pricing" in documents[0].page_content
    assert documents[0].metadata["file_type"] == "docx"


def test_text_loader_and_splitter_keep_source_metadata(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("Security policy. " * 30, encoding="utf-8")

    chunks = split_documents(load_text(path), chunk_size=40, chunk_overlap=5)

    assert len(chunks) > 1
    assert all(chunk.metadata["file_name"] == "notes.txt" for chunk in chunks)
    assert all(len(chunk.page_content) <= 40 for chunk in chunks)


def test_retriever_returns_relevant_document(tmp_path: Path) -> None:
    documents = [
        Document(
            page_content="Pricing comparison for enterprise plans.", metadata={"id": "pricing"}
        ),
        Document(
            page_content="Quarterly sales performance report.", metadata={"id": "sales"}
        ),
        Document(
            page_content="Security and compliance policy.", metadata={"id": "security"}
        ),
    ]
    store = index_documents(
        documents,
        KeywordEmbeddings(),
        persist_directory=tmp_path / "sqlite",
        collection_name="retrieval_validation",
        reset=True,
    )
    retriever = create_retriever(store, KeywordEmbeddings(), k=1)

    results = retriever.invoke("What are the enterprise pricing plans?")

    assert len(results) == 1
    assert results[0].metadata["id"] == "pricing"
    assert 0.0 <= results[0].metadata["retrieval_score"] <= 1.0


def test_deduplicate_documents_removes_exact_and_overlapping_chunks() -> None:
    documents = [
        Document(page_content="The enterprise AI market continues to expand rapidly."),
        Document(page_content="The enterprise AI market continues to expand rapidly."),
        Document(
            page_content=(
                "The enterprise AI market continues to expand rapidly across industries."
            )
        ),
        Document(page_content="Pricing pressure is increasing."),
        Document(page_content="Sales growth remains strong."),
        Document(page_content="Security requirements are evolving."),
        Document(page_content="New competitors entered the market."),
        Document(page_content="Customers prefer integrated platforms."),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.99, 0.01, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]

    results = deduplicate_documents(
        documents,
        embeddings=embeddings,
        scores=[1.0, 0.99, 0.98, 0.8, 0.7, 0.6, 0.5, 0.4],
        similarity_threshold=0.8,
        limit=5,
    )

    assert len(results) == 5
    assert sum("continues to expand" in result.page_content for result in results) == 1
    assert all("retrieval_score" in result.metadata for result in results)
    assert all("rerank_score" in result.metadata for result in results)


def test_retriever_returns_five_unique_scored_chunks_and_logs_counts(
    tmp_path: Path, monkeypatch
) -> None:
    store = SQLiteVectorStore(tmp_path / "vectors.db", "deduplication")
    documents = [
        Document(page_content="Enterprise AI demand continues to grow."),
        Document(page_content="Enterprise AI demand continues to grow."),
        Document(page_content="Enterprise AI demand continues to grow across industries."),
        Document(page_content="Pricing models are changing."),
        Document(page_content="Sales pipelines are expanding."),
        Document(page_content="Security controls remain important."),
        Document(page_content="Competitor launches accelerated."),
        Document(page_content="Platform adoption increased."),
    ]
    vectors = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.99, 0.01, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    store.add_documents(documents, vectors, [f"document-{index}" for index in range(8)])
    events: list[tuple[str, dict[str, int]]] = []

    def capture_event(logger, event: str, **fields: int) -> None:
        events.append((event, fields))

    monkeypatch.setattr(
        "research_assistant.vectorstore.sqlite_store.log_event", capture_event
    )

    results = store.similarity_search([1.0] * 6, k=5)

    assert len(results) == 5
    assert len({result.page_content for result in results}) == 5
    assert sum("continues to grow" in result.page_content for result in results) == 1
    assert all(isinstance(result.metadata["retrieval_score"], float) for result in results)
    assert events == [
        (
            "rag_retrieval",
            {"documents_before": 8, "documents_after": 5},
        )
    ]


def test_indexing_does_not_accumulate_duplicate_chunks(tmp_path: Path) -> None:
    documents = [
        Document(page_content="A stable enterprise policy.", metadata={"source": "policy"}),
        Document(page_content="A stable enterprise policy.", metadata={"source": "policy"}),
    ]
    store = index_documents(
        documents,
        KeywordEmbeddings(),
        persist_directory=tmp_path / "sqlite",
        collection_name="stable_index",
        reset=True,
    )
    index_documents(
        documents,
        KeywordEmbeddings(),
        persist_directory=tmp_path / "sqlite",
        collection_name="stable_index",
    )

    results = store.similarity_search([0.0, 0.0, 0.0], k=5)

    assert len(results) == 1