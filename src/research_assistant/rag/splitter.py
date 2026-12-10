"""Document chunking for retrieval-augmented generation."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_text_splitter(
    chunk_size: int = 1_000, chunk_overlap: int = 150
) -> RecursiveCharacterTextSplitter:
    """Create the standard recursive splitter used by the RAG pipeline."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def split_documents(
    documents: Sequence[Document], chunk_size: int = 1_000, chunk_overlap: int = 150
) -> list[Document]:
    """Split documents into retrievable chunks and retain source metadata."""
    return create_text_splitter(chunk_size, chunk_overlap).split_documents(list(documents))