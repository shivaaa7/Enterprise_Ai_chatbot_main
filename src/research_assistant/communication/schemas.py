"""Pydantic contracts for agent-to-agent communication."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from research_assistant.models import RequestPriority, StrictModel


class AgentMessageStatus(StrEnum):
    """Lifecycle status for a routed agent message."""

    ACCEPTED = "accepted"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentDescriptor(StrictModel):
    """Discoverable agent and its supported capabilities."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    capabilities: list[str] = Field(min_length=1)

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, value: list[str]) -> list[str]:
        normalized = [capability.strip().lower() for capability in value]
        if any(not capability for capability in normalized):
            raise ValueError("capabilities must not contain blank values")
        if len(normalized) != len(set(normalized)):
            raise ValueError("capabilities must be unique")
        return normalized


class AgentMessage(StrictModel):
    """Immutable request envelope exchanged between agents."""

    message_id: UUID = Field(default_factory=uuid4)
    correlation_id: UUID = Field(default_factory=uuid4)
    sender: str = Field(min_length=1)
    recipient: str | None = Field(default=None, min_length=1)
    capability: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    priority: RequestPriority = RequestPriority.NORMAL
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("capability")
    @classmethod
    def normalize_capability(cls, value: str) -> str:
        return value.lower()

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value


class AgentResponse(StrictModel):
    """Validated response envelope returned by an agent handler."""

    message_id: UUID
    correlation_id: UUID
    agent: str = Field(min_length=1)
    status: AgentMessageStatus
    payload: dict[str, Any] = Field(default_factory=dict)
    error: str | None = Field(default=None, min_length=1)
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("completed_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("completed_at must include timezone information")
        return value

    @classmethod
    def completed(cls, message: AgentMessage, agent: str, payload: dict[str, Any]) -> AgentResponse:
        return cls(
            message_id=message.message_id,
            correlation_id=message.correlation_id,
            agent=agent,
            status=AgentMessageStatus.COMPLETED,
            payload=payload,
        )

    @classmethod
    def failed(cls, message: AgentMessage, agent: str, error: str) -> AgentResponse:
        return cls(
            message_id=message.message_id,
            correlation_id=message.correlation_id,
            agent=agent,
            status=AgentMessageStatus.FAILED,
            error=error,
        )


__all__ = [
    "AgentDescriptor",
    "AgentMessage",
    "AgentMessageStatus",
    "AgentResponse",
]
