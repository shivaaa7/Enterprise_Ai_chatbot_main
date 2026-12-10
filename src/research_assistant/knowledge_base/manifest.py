"""Manifest of expected Milestone 4 knowledge-base documents.

These are governance/evaluation/safety reference documents that live under
``data/knowledge_base/`` (created alongside this manifest). The manifest lets
the ingestion layer validate presence/absence and profile each document
without hard-failing when a file has not been uploaded yet.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KBDocumentSpec:
    """One expected knowledge-base document and its governance category."""

    file_name: str
    category: str
    description: str


KB_MANIFEST: tuple[KBDocumentSpec, ...] = (
    KBDocumentSpec(
        "Architecture_Documents.md",
        "architecture",
        "Platform and Milestone 4 architecture reference material.",
    ),
    KBDocumentSpec(
        "Coding_Standards.md",
        "engineering",
        "Coding conventions, review standards, and contribution guidelines.",
    ),
    KBDocumentSpec(
        "Evaluation_Dataset_README.md",
        "evaluation",
        "Field definitions and usage notes for evaluation_dataset.json.",
    ),
    KBDocumentSpec(
        "Industry_Reports.md",
        "market_research",
        "Industry and competitive market research summaries.",
    ),
    KBDocumentSpec(
        "Prompt_Libraries.md",
        "prompts",
        "Reusable prompt templates for agents and evaluation.",
    ),
    KBDocumentSpec(
        "Enterprise_Policies.md",
        "governance",
        "Enterprise governance, data-access, and compliance policies.",
    ),
    KBDocumentSpec(
        "Guardrail_Dataset_README.md",
        "safety",
        "Field definitions and usage notes for guardrail_dataset.json.",
    ),
    KBDocumentSpec(
        "Product_Documentation.md",
        "product",
        "Product feature and capability documentation.",
    ),
)
