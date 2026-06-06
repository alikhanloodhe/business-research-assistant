"""
Configuration module for the Business Research Assistant.

Loads environment variables from ``.env``, validates that required
API keys are present, and exposes a ``get_llm()`` factory that returns
a Gemini model with automatic Groq fallback.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

# ── Load .env from project root ────────────────────────────────────────────
load_dotenv()

# ── API Keys ───────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "").strip()

# ── Model Settings ─────────────────────────────────────────────────────────
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MODEL_NAME: str = os.getenv("MODEL_NAME", GEMINI_MODEL)
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# ── Research Settings ──────────────────────────────────────────────────────
MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "3"))
MAX_RESEARCH_ITERATIONS: int = int(os.getenv("MAX_RESEARCH_ITERATIONS", "3"))
MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "2"))

# ── Backward-compat aliases ────────────────────────────────────────────────
LLM_MODEL = MODEL_NAME


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_config() -> None:
    """Raise ``EnvironmentError`` early if required keys are missing."""
    missing: list[str] = []

    if not GEMINI_API_KEY and not GROQ_API_KEY:
        missing.append("GEMINI_API_KEY or GROQ_API_KEY (at least one required)")
    if not TAVILY_API_KEY:
        missing.append("TAVILY_API_KEY")

    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Add them to your .env file at the project root.\n"
            "Example:\n"
            "  GEMINI_API_KEY=your-key-here\n"
            "  GROQ_API_KEY=your-key-here    # fallback\n"
            "  TAVILY_API_KEY=your-key-here"
        )


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_gemini(
    model: str | None = None,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI | None:
    """Build a Gemini instance, or ``None`` if the key is missing."""
    if not GEMINI_API_KEY:
        return None
    return ChatGoogleGenerativeAI(
        model=model or GEMINI_MODEL,
        temperature=temperature if temperature is not None else LLM_TEMPERATURE,
        google_api_key=GEMINI_API_KEY,
        max_retries=MAX_RETRIES,
    )


def _build_groq(
    model: str | None = None,
    temperature: float | None = None,
) -> ChatGroq | None:
    """Build a Groq instance, or ``None`` if the key is missing."""
    if not GROQ_API_KEY:
        return None
    return ChatGroq(
        model=model or GROQ_MODEL,
        temperature=temperature if temperature is not None else LLM_TEMPERATURE,
        groq_api_key=GROQ_API_KEY,
        max_retries=MAX_RETRIES,
    )


def get_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
):
    """Return a chat model with **Gemini as primary and Groq as fallback**.

    Uses LangChain's ``.with_fallbacks()`` so that if Gemini raises any
    exception (quota, network, etc.) the same request is automatically
    retried on Groq — completely transparent to the caller.

    Parameters
    ----------
    model:
        Override the primary (Gemini) model name.
    temperature:
        Override the default temperature for both providers.

    Returns
    -------
    BaseChatModel
        A LangChain chat model (with fallback chain) ready for
        ``.invoke()`` / ``.stream()``.
    """
    primary = _build_gemini(model, temperature)
    fallback = _build_groq(temperature=temperature)

    if primary and fallback:
        return primary.with_fallbacks([fallback])
    if primary:
        return primary
    if fallback:
        return fallback

    raise EnvironmentError(
        "Cannot create LLM: neither GEMINI_API_KEY nor GROQ_API_KEY is set. "
        "Please add at least one to your .env file."
    )
