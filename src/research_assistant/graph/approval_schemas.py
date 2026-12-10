"""Pydantic contracts for human approval interrupts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from research_assistant.models import StrictModel


class HumanApprovalInput(StrictModel):
    """Decision returned when a paused graph is resumed."""

    decision: Literal["APPROVE", "REJECT", "REQUEST_CHANGES"]
    reviewer_id: str = Field(default="human-reviewer", min_length=1, max_length=200)
    comments: str | None = Field(default=None, max_length=5_000)

    @model_validator(mode="after")
    def require_feedback_for_non_approval(self) -> HumanApprovalInput:
        if self.decision != "APPROVE" and not self.comments:
            raise ValueError("comments are required for REJECT or REQUEST_CHANGES")
        return self


__all__ = ["HumanApprovalInput"]
