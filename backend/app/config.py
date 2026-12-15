"""Application configuration loaded from environment variables and .env files.

Why it exists: keeps database URLs, model names, paths, and API keys out of code.
Pipeline stage: shared startup configuration used by the API, database, and workers.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
ROOT_ENV_FILE = ROOT_DIR / ".env"


class Settings(BaseSettings):
    """Typed runtime settings for the ResearchLoop backend."""

    database_url: str = (
        "postgresql+psycopg://researchloop:researchloop@localhost:5432/researchloop"
    )
    gemini_api_key: str = ""
    llm_model_bulk: str = "gemini-3.5-flash-lite"
    llm_model_smart: str = "gemini-3.8-flash"
    openalex_api_key: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 150
    rag_top_k: int = 12
    relation_neighbors_k: int = 3
    relation_batch_size: int = 20
    llm_min_interval_seconds: float = 1.0
    data_dir: Path = ROOT_DIR / "data"
    arxiv_min_interval_seconds: float = 3.0
    openalex_min_interval_seconds: float = 0.2
    http_timeout_seconds: float = 30.0
    pdf_max_bytes: int = 50 * 1024 * 1024
    scanned_pdf_min_chars: int = 100
    log_level: str = "INFO"
    cors_origins: str = ""

    # Load repo-root .env even when running from backend/, ignoring Compose-only keys.
    model_config = SettingsConfigDict(
        env_file=(ROOT_ENV_FILE, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from environment and .env files.

    Returns:
        Validated Settings object for the current environment.

    Raises:
        pydantic.ValidationError: If any environment setting has an invalid value.
    """
    return Settings()
