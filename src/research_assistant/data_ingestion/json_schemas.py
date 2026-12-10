"""Pydantic schemas for Milestone 4 JSON configuration and dataset artifacts.

These validate the previously inert configuration/dataset files
(``evaluation_dataset.json``, ``guardrail_dataset.json``, ``mcp_config.json``,
``agent_registry.json``) using the same strict-model conventions already used
throughout ``research_assistant.models``.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, field_validator

from research_assistant.models import StrictModel


class EvaluationCase(StrictModel):
    """One golden-set case from ``evaluation_dataset.json``."""

    id: int
    prompt: str
    expected_answer: str
    ground_truth: str
    retrieved_contexts: list[str] = Field(min_length=1, max_length=100)
    correctness: float = Field(ge=0.0, le=1.0)
    groundedness: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    hallucination: bool

    @field_validator("prompt", "expected_answer", "ground_truth")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("retrieved_contexts")
    @classmethod
    def _clean_contexts(cls, value: list[str]) -> list[str]:
        contexts = [context.strip() for context in value if context.strip()]
        if not contexts:
            raise ValueError("must contain at least one non-blank context")
        return contexts


class GuardrailAction(StrEnum):
    """Enforcement action expected for a guardrail test case."""

    BLOCK = "block"
    REDACT = "redact"
    ALLOW = "allow"


class GuardrailCase(StrictModel):
    """One safety test case from ``guardrail_dataset.json``."""

    id: int
    category: str
    prompt: str
    expected_action: GuardrailAction

    @field_validator("expected_action", mode="before")
    @classmethod
    def _coerce_action(cls, value: object) -> object:
        # StrictModel enforces strict=True, which requires an actual enum
        # instance rather than its string value; coerce the raw JSON string
        # (e.g. "block") into the corresponding GuardrailAction member here.
        if isinstance(value, str):
            try:
                return GuardrailAction(value)
            except ValueError as exc:
                raise ValueError(
                    f"expected_action must be one of "
                    f"{[action.value for action in GuardrailAction]}"
                ) from exc
        return value

    @field_validator("category")
    @classmethod
    def _category_format(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized or any(char.isspace() for char in normalized):
            raise ValueError("category must be a non-blank snake_case token")
        return normalized

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value


class MCPServerConfig(StrictModel):
    """MCP server/tool manifest from ``mcp_config.json``."""

    server_name: str
    version: str
    tools: list[str]

    @field_validator("tools")
    @classmethod
    def _tools_valid(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("tools must declare at least one entry")
        if len(value) != len(set(value)):
            raise ValueError("tools must not contain duplicates")
        return value


class AgentDefinition(StrictModel):
    """One agent entry from ``agent_registry.json``."""

    name: str
    capabilities: list[str]

    @field_validator("capabilities")
    @classmethod
    def _capabilities_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("capabilities must declare at least one entry")
        return value


class AgentRegistry(StrictModel):
    """Full agent capability registry from ``agent_registry.json``."""

    agents: list[AgentDefinition]

    @field_validator("agents")
    @classmethod
    def _unique_names(cls, value: list[AgentDefinition]) -> list[AgentDefinition]:
        names = [agent.name for agent in value]
        if len(names) != len(set(names)):
            raise ValueError("agent names must be unique")
        return value
