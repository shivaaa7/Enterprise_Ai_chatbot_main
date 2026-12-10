"""Reusable loaders for Milestone 4 JSON configuration and dataset files.

Mirrors the validation-first approach already used by
``research_assistant.data_ingestion.loaders.CSVLoader``: parse, validate every
record against a strict Pydantic schema, and fail loudly with a precise error
instead of silently ingesting malformed data.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

from .json_schemas import AgentRegistry, EvaluationCase, GuardrailCase, MCPServerConfig


class JSONDatasetError(ValueError):
    """Raised when a JSON dataset file cannot be parsed or validated."""


def _read_json(path: Path) -> object:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise JSONDatasetError(f"{path.name}: invalid JSON: {exc}") from exc


def load_json_array[ModelT: BaseModel](
    path: str | Path, model: type[ModelT]
) -> tuple[ModelT, ...]:
    """Load a JSON array file and validate every element against ``model``."""
    source = Path(path)
    payload = _read_json(source)
    if not isinstance(payload, list):
        raise JSONDatasetError(f"{source.name}: expected a JSON array at the top level")

    records: list[ModelT] = []
    errors: list[str] = []
    for index, item in enumerate(payload):
        try:
            records.append(model.model_validate(item))
        except ValidationError as exc:
            errors.append(f"[{index}] {exc}")
    if errors:
        raise JSONDatasetError(
            f"{source.name}: {len(errors)} invalid record(s):\n" + "\n".join(errors)
        )
    return tuple(records)


def load_json_object[ModelT: BaseModel](path: str | Path, model: type[ModelT]) -> ModelT:
    """Load a JSON object file and validate it against ``model``."""
    source = Path(path)
    payload = _read_json(source)
    if not isinstance(payload, dict):
        raise JSONDatasetError(f"{source.name}: expected a JSON object at the top level")
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise JSONDatasetError(f"{source.name}: {exc}") from exc


def load_evaluation_dataset(path: str | Path) -> tuple[EvaluationCase, ...]:
    """Load and validate the evaluation golden-set (``evaluation_dataset.json``)."""
    return load_json_array(path, EvaluationCase)


def load_guardrail_dataset(path: str | Path) -> tuple[GuardrailCase, ...]:
    """Load and validate the guardrail test cases (``guardrail_dataset.json``)."""
    return load_json_array(path, GuardrailCase)


def load_mcp_config(path: str | Path) -> MCPServerConfig:
    """Load and validate the MCP server manifest (``mcp_config.json``)."""
    return load_json_object(path, MCPServerConfig)


def load_agent_registry(path: str | Path) -> AgentRegistry:
    """Load and validate the agent capability registry (``agent_registry.json``)."""
    return load_json_object(path, AgentRegistry)
