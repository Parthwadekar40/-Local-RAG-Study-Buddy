"""Application configuration loaded from environment variables.

All settings can be overridden via a local ``.env`` file (see ``.env.example``).
No connection is opened here; this module is therefore safe to import in tests.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable, validated application settings."""

    db_url: str
    ollama_base_url: str
    chat_model: str
    embed_model: str
    embed_dim: int
    chunk_size: int
    chunk_overlap: int
    top_k: int


def _get_int(name: str, default: int) -> int:
    """Read an integer env var, falling back to ``default``."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:  # noqa: TRY003
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


# Loaded once at import time so every module shares one configuration object.
settings = Settings(
    db_url=os.getenv(
        "DB_URL",
        "postgresql://postgres:localpassword@localhost:5433/ragdb",
    ),
    ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    chat_model=os.getenv("CHAT_MODEL", "qwen3:8b"),
    embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
    embed_dim=_get_int("EMBED_DIM", 768),
    chunk_size=_get_int("CHUNK_SIZE", 800),
    chunk_overlap=_get_int("CHUNK_OVERLAP", 150),
    top_k=_get_int("TOP_K", 5),
)

# Convenience module-level aliases used throughout the project.
DB_URL: str = settings.db_url
OLLAMA_BASE_URL: str = settings.ollama_base_url
CHAT_MODEL: str = settings.chat_model
EMBED_MODEL: str = settings.embed_model
EMBED_DIM: int = settings.embed_dim
CHUNK_SIZE: int = settings.chunk_size
CHUNK_OVERLAP: int = settings.chunk_overlap
TOP_K: int = settings.top_k
