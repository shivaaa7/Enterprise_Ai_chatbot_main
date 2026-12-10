"""Centralized, environment-driven application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Validated runtime configuration for the research assistant.

    Values are loaded from environment variables and, for local development,
    from a project-root ``.env`` file. Secrets are represented as ``SecretStr``
    so they are not accidentally exposed in logs or repr output.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_env: str = Field(default="development", validation_alias="APP_ENV")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    # OpenAI
    openai_api_key: SecretStr = Field(validation_alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", validation_alias="OPENAI_EMBEDDING_MODEL"
    )

    # External web research
    tavily_api_key: SecretStr | None = Field(
        default=None, validation_alias="TAVILY_API_KEY"
    )
    tavily_search_depth: str = Field(
        default="advanced", validation_alias="TAVILY_SEARCH_DEPTH"
    )

    # Evidence confidence formula
    confidence_web_sources_weight: float = Field(
        default=0.25, validation_alias="CONFIDENCE_WEB_SOURCES_WEIGHT", ge=0.0
    )
    confidence_competitor_coverage_weight: float = Field(
        default=0.20, validation_alias="CONFIDENCE_COMPETITOR_COVERAGE_WEIGHT", ge=0.0
    )
    confidence_sql_results_weight: float = Field(
        default=0.20, validation_alias="CONFIDENCE_SQL_RESULTS_WEIGHT", ge=0.0
    )
    confidence_knowledge_base_weight: float = Field(
        default=0.20, validation_alias="CONFIDENCE_KNOWLEDGE_BASE_WEIGHT", ge=0.0
    )
    confidence_source_diversity_weight: float = Field(
        default=0.15, validation_alias="CONFIDENCE_SOURCE_DIVERSITY_WEIGHT", ge=0.0
    )
    confidence_target_web_sources: int = Field(
        default=3, validation_alias="CONFIDENCE_TARGET_WEB_SOURCES", ge=1
    )
    confidence_target_competitor_records: int = Field(
        default=3, validation_alias="CONFIDENCE_TARGET_COMPETITOR_RECORDS", ge=1
    )
    confidence_target_knowledge_documents: int = Field(
        default=3, validation_alias="CONFIDENCE_TARGET_KNOWLEDGE_DOCUMENTS", ge=1
    )
    confidence_target_source_diversity: int = Field(
        default=4, validation_alias="CONFIDENCE_TARGET_SOURCE_DIVERSITY", ge=1
    )
    confidence_max_score: float = Field(
        default=0.95, validation_alias="CONFIDENCE_MAX_SCORE", gt=0.0, le=0.95
    )

    # LangSmith
    langchain_tracing_v2: bool = Field(default=True, validation_alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: SecretStr | None = Field(
        default=None, validation_alias="LANGCHAIN_API_KEY"
    )
    langchain_project: str = Field(
        default="multi-agent-research-assistant", validation_alias="LANGCHAIN_PROJECT"
    )
    langchain_endpoint: str = Field(
        default="https://api.smith.langchain.com", validation_alias="LANGCHAIN_ENDPOINT"
    )

    # Persistence
    sqlite_database_url: str = Field(
        default="sqlite:///./data/sqlite/research_assistant.db",
        validation_alias="SQLITE_DATABASE_URL",
    )
    vectorstore_persist_directory: Path = Field(
        default=PROJECT_ROOT / "data" / "sqlite" / "vectors",
        validation_alias="VECTORSTORE_PERSIST_DIRECTORY",
    )
    vectorstore_collection_name: str = Field(
        default="research_documents", validation_alias="VECTORSTORE_COLLECTION_NAME"
    )

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    redis_ttl_seconds: int = Field(default=3600, validation_alias="REDIS_TTL_SECONDS", gt=0)

    # Memory backend: "redis" requires a running Redis server; "local" persists
    # to a JSON file on disk and needs no external service.
    memory_backend: Literal["redis", "local"] = Field(
        default="local", validation_alias="MEMORY_BACKEND"
    )
    memory_local_persist_path: Path = Field(
        default=PROJECT_ROOT / "data" / "sqlite" / "agent_memory_local.json",
        validation_alias="MEMORY_LOCAL_PERSIST_PATH",
    )

    # Streamlit
    streamlit_server_port: int = Field(default=8501, validation_alias="STREAMLIT_SERVER_PORT")
    streamlit_server_address: str = Field(
        default="0.0.0.0", validation_alias="STREAMLIT_SERVER_ADDRESS"
    )

    @property
    def data_directory(self) -> Path:
        """Return the root directory for local application data."""
        return PROJECT_ROOT / "data"

    def ensure_data_directories(self) -> None:
        """Create local persistence directories when the application starts."""
        self.vectorstore_persist_directory.mkdir(parents=True, exist_ok=True)
        (self.data_directory / "sqlite").mkdir(parents=True, exist_ok=True)
        (self.data_directory / "documents").mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached settings instance."""
    return Settings()  # type: ignore[call-arg]
