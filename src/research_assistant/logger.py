"""Application-wide structured JSON logging."""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Callable
from typing import Any

ROOT_LOGGER_NAME = "research_assistant"
_event_sink: Callable[[str, dict[str, Any]], None] | None = None
_SENSITIVE_KEY = re.compile(r"(api[_-]?key|authorization|cookie|password|secret|token)", re.I)
_SENSITIVE_VALUE = re.compile(r"(?:sk|pk|api)[_-][A-Za-z0-9_-]{8,}", re.I)


def set_event_sink(sink: Callable[[str, dict[str, Any]], None] | None) -> None:
    """Install an optional observer for structured events.

    Observer failures are isolated in ``log_event`` so telemetry can never stop
    the research workflow.
    """
    global _event_sink
    _event_sink = sink


def redact_sensitive(value: Any, *, key: str | None = None) -> Any:
    """Redact secrets by field name and common credential-like value patterns."""
    if key is not None and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(item_key): redact_sensitive(item_value, key=str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, str) and _SENSITIVE_VALUE.search(value):
        return _SENSITIVE_VALUE.sub("[REDACTED]", value)
    return value


def configure_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Configure one JSON stream handler for the application logger."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    if not any(getattr(handler, "_research_assistant_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler._research_assistant_json = True  # type: ignore[attr-defined]
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    return logger


def get_logger(component: str) -> logging.Logger:
    """Return a child logger that participates in application JSON logging."""
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{component}")


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Emit a structured event without serializing secrets or full payloads."""
    payload: dict[str, Any] = redact_sensitive({"event": event, **fields})
    logger.info(json.dumps(payload, sort_keys=True, default=str))
    if _event_sink is not None:
        try:
            _event_sink(event, {key: value for key, value in payload.items() if key != "event"})
        except Exception:
            logger.debug("observability sink failed", exc_info=True)


class JsonLogFormatter(logging.Formatter):
    """Ensure non-event log records are also valid JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        try:
            parsed = json.loads(message)
            if isinstance(parsed, dict):
                return json.dumps(parsed, sort_keys=True, default=str)
        except (TypeError, json.JSONDecodeError):
            pass
        return json.dumps(
            {
                "event": "application.log",
                "level": record.levelname,
                "logger": record.name,
                "message": message,
            },
            sort_keys=True,
            default=str,
        )


def initialize_observability() -> logging.Logger:
    """Initialize application logging and optional LangSmith tracing."""
    logger = configure_logging()
    from research_assistant.config.langsmith import configure_langsmith
    from research_assistant.observability import LangSmithPublisher, configure_observability

    tracing_enabled = configure_langsmith()
    configure_observability(LangSmithPublisher() if tracing_enabled else None)
    log_event(logger, "observability.initialized", langsmith_enabled=tracing_enabled)
    return logger


__all__ = [
    "JsonLogFormatter",
    "configure_logging",
    "get_logger",
    "initialize_observability",
    "log_event",
    "redact_sensitive",
    "set_event_sink",
]
