"""Knowledge-base document loading, manifest, and profiling utilities."""

from .loaders import (
    KnowledgeBaseLoaderError,
    load_directory,
    load_documents,
    load_docx,
    load_pdf,
    load_text,
)
from .manifest import KB_MANIFEST, KBDocumentSpec
from .profiling import DocumentProfile, profile_documents, profile_manifest

__all__ = [
    "KBDocumentSpec",
    "KB_MANIFEST",
    "DocumentProfile",
    "KnowledgeBaseLoaderError",
    "load_directory",
    "load_docx",
    "load_documents",
    "load_pdf",
    "load_text",
    "profile_documents",
    "profile_manifest",
]