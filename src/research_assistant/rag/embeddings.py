"""OpenAI embedding factory used by the RAG pipeline."""

from __future__ import annotations

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from research_assistant.config.settings import get_settings


def create_openai_embeddings(
    api_key: str | None = None,
    model: str | None = None,
) -> OpenAIEmbeddings:
    """Create embeddings backed exclusively by the OpenAI API.

    ``api_key`` is optional because the normal path reads ``OPENAI_API_KEY``
    from the project settings or ``.env`` file. No local or third-party model
    is used as a fallback.
    """
    settings = get_settings()
    resolved_key = api_key or settings.openai_api_key.get_secret_value()
    return OpenAIEmbeddings(
        model=model or settings.openai_embedding_model,
        api_key=SecretStr(resolved_key),
    )