"""Centralized configuration for ManuscriptLens AI.

All secrets (such as ``GROQ_API_KEY``) are loaded strictly from environment
variables (optionally via a local ``.env`` file). No credentials are hardcoded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"

# Load .env from project root without overriding already-exported env vars.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int, min_val: int, max_val: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, value))


def _get_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, value))


@dataclass(frozen=True)
class AppConfig:
    """Immutable snapshot of application configuration."""

    groq_api_key: str
    groq_model: str
    embedding_model: str
    use_gpu: bool
    chunk_size: int
    chunk_overlap: int
    top_k_results: int
    min_similarity_score: float

    @property
    def groq_configured(self) -> bool:
        """Return True when a non-placeholder Groq API key is present."""
        key = self.groq_api_key.strip()
        if not key:
            return False
        placeholder_tokens = ("your_groq_api_key", "replace_me", "xxx", "<api")
        return not any(token in key.lower() for token in placeholder_tokens)


def load_config() -> AppConfig:
    """Read current environment variables into an ``AppConfig`` object."""
    return AppConfig(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        or "llama-3.3-70b-versatile",
        embedding_model=os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ).strip()
        or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        use_gpu=_get_bool("USE_GPU", default=False),
        chunk_size=_get_int("CHUNK_SIZE", default=450, min_val=100, max_val=2000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", default=80, min_val=0, max_val=500),
        top_k_results=_get_int("TOP_K_RESULTS", default=4, min_val=1, max_val=10),
        min_similarity_score=_get_float(
            "MIN_SIMILARITY_SCORE", default=0.25, min_val=0.0, max_val=1.0
        ),
    )


SUPPORTED_IMAGE_TYPES = ("jpg", "jpeg", "png")
DEFAULT_OCR_LANGUAGES = ("hi",)

