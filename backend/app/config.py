"""Application configuration loaded from environment variables with safe defaults."""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CREWMIND_DATA_DIR", os.getenv("DEEPFIX_DATA_DIR", str(BASE_DIR / "data"))))
UPLOADS_DIR = DATA_DIR / "uploads"
REPAIRED_DIR = DATA_DIR / "repaired"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
DB_PATH = Path(os.getenv("CREWMIND_DB_PATH", os.getenv("DEEPFIX_DB_PATH", str(DATA_DIR / "crewmind.db"))))

MAX_UPLOAD_MB = int(os.getenv("CREWMIND_MAX_UPLOAD_MB", os.getenv("DEEPFIX_MAX_UPLOAD_MB", "25")))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
DEFAULT_MAX_RETRIES = int(os.getenv("CREWMIND_MAX_RETRIES", os.getenv("DEEPFIX_MAX_RETRIES", "2")))

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CREWMIND_CORS_ORIGINS",
        os.getenv(
            "DEEPFIX_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
        ),
    ).split(",")
    if origin.strip()
]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()


def ensure_directories() -> None:
    """Create required local storage directories if they do not exist."""
    for d in (DATA_DIR, UPLOADS_DIR, REPAIRED_DIR, CHECKPOINTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
