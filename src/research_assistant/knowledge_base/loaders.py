"""Load PDF, DOCX, and plain-text knowledge-base documents."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader


class KnowledgeBaseLoaderError(ValueError):
    """Raised when a knowledge-base document cannot be loaded."""


def load_pdf(path: str | Path) -> list[Document]:
    """Load a PDF into one LangChain document per page."""
    source = _existing_file(path)
    if source.suffix.lower() != ".pdf":
        raise KnowledgeBaseLoaderError(f"Expected a PDF file, received: {source.name}")

    reader = PdfReader(str(source))
    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(source),
                        "file_name": source.name,
                        "file_type": "pdf",
                        "page": page_number,
                    },
                )
            )
    return documents


def load_docx(path: str | Path) -> list[Document]:
    """Load a DOCX file as a single document while preserving paragraph order."""
    source = _existing_file(path)
    if source.suffix.lower() != ".docx":
        raise KnowledgeBaseLoaderError(f"Expected a DOCX file, received: {source.name}")

    document = DocxDocument(str(source))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    text = "\n".join(paragraph for paragraph in paragraphs if paragraph)
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={
                "source": str(source),
                "file_name": source.name,
                "file_type": "docx",
            },
        )
    ]


def load_text(path: str | Path) -> list[Document]:
    """Load a UTF-8 text or Markdown file as a single document."""
    source = _existing_file(path)
    if source.suffix.lower() not in {".txt", ".md"}:
        raise KnowledgeBaseLoaderError(f"Expected a text or Markdown file, received: {source.name}")
    text = source.read_text(encoding="utf-8").strip()
    return [
        Document(
            page_content=text,
            metadata={"source": str(source), "file_name": source.name, "file_type": "text"},
        )
    ] if text else []


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    """Load supported knowledge-base files in deterministic input order."""
    documents: list[Document] = []
    for path in paths:
        suffix = Path(path).suffix.lower()
        if suffix == ".pdf":
            documents.extend(load_pdf(path))
        elif suffix == ".docx":
            documents.extend(load_docx(path))
        elif suffix in {".txt", ".md"}:
            documents.extend(load_text(path))
        else:
            raise KnowledgeBaseLoaderError(f"Unsupported document type: {Path(path).name}")
    return documents


def load_directory(directory: str | Path) -> list[Document]:
    """Load all supported documents from a directory."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = sorted(
        (
            path
            for path in root.iterdir()
            if path.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}
        ),
        key=lambda path: path.name.lower(),
    )
    return load_documents(paths)


def _existing_file(path: str | Path) -> Path:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return source