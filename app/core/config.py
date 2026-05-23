"""Application configuration loaded from environment variables."""
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central settings. Values come from environment or a .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- OpenAI ---
    openai_api_key: str = Field(default="", description="OpenAI API key.")
    chat_model: str = Field(default="gpt-4o-mini")
    embedding_model: str = Field(default="text-embedding-3-small")

    # --- Retrieval / chunking ---
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=150)
    retrieval_k: int = Field(default=4)

    # --- Storage ---
    chroma_dir: str = Field(default="./data/chroma")
    collection_name: str = Field(default="documents")

    # --- App ---
    max_upload_mb: int = Field(default=25)


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor so the .env is parsed once."""
    return Settings()
