"""Optional configurable LLM client with deterministic fallback when no API key is present."""

from __future__ import annotations

import logging
from typing import Optional
import httpx

from app.config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL

logger = logging.getLogger(__name__)


def llm_is_configured() -> bool:
    return bool(OPENAI_API_KEY)


def generate_optional_summary(prompt: str, fallback_text: str) -> str:
    """
    Call configured OpenAI-compatible endpoint if OPENAI_API_KEY is set;
    otherwise immediately return the grounded deterministic fallback text.
    """
    if not OPENAI_API_KEY:
        return fallback_text

    try:
        resp = httpx.post(
            f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": OPENAI_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an ML workflow quality assistant. Summarize ONLY the provided metrics and findings. "
                            "Never invent numbers, citations, or claims."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 350,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        content: Optional[str] = data["choices"][0]["message"]["content"]
        return content.strip() if content else fallback_text
    except Exception as exc:
        logger.warning("LLM summary fallback triggered: %s", exc)
        return fallback_text
