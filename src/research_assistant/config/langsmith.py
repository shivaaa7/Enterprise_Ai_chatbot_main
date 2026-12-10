"""LangSmith tracing configuration."""

from __future__ import annotations

import os

from research_assistant.config.settings import Settings, get_settings


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Configure LangChain's environment-based LangSmith tracing.

    Returns ``True`` only when tracing is enabled and an API key is available.
    The key is written only to the process environment and is never logged.
    """
    resolved = settings or get_settings()
    api_key = resolved.langchain_api_key
    enabled = bool(resolved.langchain_tracing_v2 and api_key)
    os.environ["LANGCHAIN_TRACING_V2"] = "true" if enabled else "false"
    os.environ["LANGCHAIN_PROJECT"] = resolved.langchain_project
    os.environ["LANGCHAIN_ENDPOINT"] = resolved.langchain_endpoint
    if enabled and api_key is not None:
        os.environ["LANGCHAIN_API_KEY"] = api_key.get_secret_value()
    else:
        os.environ.pop("LANGCHAIN_API_KEY", None)
    return enabled


__all__ = ["configure_langsmith"]
