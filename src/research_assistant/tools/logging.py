"""Structured JSON logging helpers for agent tools."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar

from pydantic import BaseModel

from research_assistant.logger import configure_logging, get_logger, log_event

LOGGER = get_logger("tools")
F = TypeVar("F", bound=Callable[..., Any])


def configure_tool_logging(level: int = logging.INFO) -> None:
    """Configure a JSON stream handler once for tool events."""
    configure_logging(level)
    LOGGER.setLevel(level)


def log_tool_call(name: str, input_model: BaseModel) -> None:
    """Log a safe, metadata-only tool start event."""
    log_event(LOGGER, "tool.started", tool=name, input_fields=list(input_model.model_fields))


def logged_tool(name: str) -> Callable[[F], F]:
    """Add start, success, failure, and duration events to a tool function."""

    def decorator(function: F) -> F:
        @wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            log_event(LOGGER, "tool.started", tool=name)
            try:
                result = function(*args, **kwargs)
            except Exception as error:
                log_event(
                    LOGGER,
                    "tool.failed",
                    tool=name,
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                    error_type=type(error).__name__,
                )
                raise
            log_event(
                LOGGER,
                "tool.completed",
                tool=name,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


__all__ = ["configure_tool_logging", "log_tool_call", "logged_tool"]
