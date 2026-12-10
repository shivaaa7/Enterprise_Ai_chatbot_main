from __future__ import annotations

import json
import logging
import os

from research_assistant.config import Settings, configure_langsmith
from research_assistant.logger import JsonLogFormatter, configure_logging, log_event


def test_configure_langsmith_sets_tracing_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "test-project")
    monkeypatch.setenv("LANGCHAIN_ENDPOINT", "https://example.test")
    settings = Settings(_env_file=None)

    assert configure_langsmith(settings) is True
    assert os.getenv("LANGCHAIN_TRACING_V2") == "true"
    assert os.getenv("LANGCHAIN_PROJECT") == "test-project"
    assert os.getenv("LANGCHAIN_ENDPOINT") == "https://example.test"
    assert os.getenv("LANGCHAIN_API_KEY") == "test-langsmith-key"


def test_configure_langsmith_disables_without_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    settings = Settings(_env_file=None)

    assert configure_langsmith(settings) is False
    assert os.getenv("LANGCHAIN_TRACING_V2") == "false"
    assert os.getenv("LANGCHAIN_API_KEY") is None


def test_json_logger_emits_valid_json() -> None:
    record = logging.LogRecord("test", logging.INFO, "", 0, "plain message", (), None)
    formatted = JsonLogFormatter().format(record)
    assert json.loads(formatted)["message"] == "plain message"

    logger = configure_logging()
    log_event(logger, "test.event", item_count=2)
