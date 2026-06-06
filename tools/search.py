"""
Tavily-powered company research utility.

Provides ``search_company_data`` — the primary interface used by the
research agent — as well as the lower-level ``tavily_search`` and
``format_search_results`` helpers retained for backward compatibility.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langchain_tavily import TavilySearch

from config import TAVILY_API_KEY, MAX_SEARCH_RESULTS

logger = logging.getLogger(__name__)

# ── Ensure the env var is available to the LangChain tool ──────────────────
os.environ.setdefault("TAVILY_API_KEY", TAVILY_API_KEY)

# ── Search-query templates per research dimension ──────────────────────────
_SEARCH_DIMENSIONS: list[dict[str, str]] = [
    {
        "label": "news",
        "template": "{company} recent business news developments {extra}",
    },
    {
        "label": "financials",
        "template": "{company} financial performance revenue earnings {extra}",
    },
    {
        "label": "market",
        "template": "{company} competitors market position industry analysis {extra}",
    },
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_tool(max_results: int | None = None) -> TavilySearch:
    """Return a configured ``TavilySearch`` tool instance."""
    if not TAVILY_API_KEY:
        raise EnvironmentError(
            "Missing required environment variable: TAVILY_API_KEY. "
            "Please add it to your .env file."
        )
    return TavilySearch(max_results=max_results or MAX_SEARCH_RESULTS)


def _run_query(tool: TavilySearch, query: str) -> list[dict[str, Any]]:
    """Execute a single search query with error handling.

    Returns an empty list instead of propagating exceptions so that
    one failed dimension does not prevent the others from succeeding.
    """
    try:
        response = tool.invoke({"query": query})
        # langchain-tavily returns a dict with a "results" list. Keep the list
        # branch for compatibility with older/local tool behavior.
        if isinstance(response, dict):
            results = response.get("results", [])
            return results if isinstance(results, list) else []
        results = response
        if isinstance(results, list):
            return results
        return []
    except Exception:
        logger.exception("Tavily search failed for query: %s", query)
        return []


def _deduplicate_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate sources by URL, preserving insertion order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for src in sources:
        url = src.get("url", "")
        if url and url not in seen:
            seen.add(url)
            unique.append(src)
    return unique


# ---------------------------------------------------------------------------
# Primary public API
# ---------------------------------------------------------------------------

def search_company_data(
    company_name: str,
    user_query: str,
    validation_feedback: str | None = None,
) -> dict[str, Any]:
    """Research a company across multiple dimensions using Tavily.

    Runs three targeted searches (news, financials, market position),
    aggregates the results, and returns a structured dict.

    Parameters
    ----------
    company_name:
        The company to research.
    user_query:
        The original user query for additional context.
    validation_feedback:
        Optional feedback from a prior validation pass.  When present
        it is appended to every search query to steer the results
        toward the gaps identified by the validator.

    Returns
    -------
    dict
        ``{"findings": str, "sources": list[dict]}`` where each source
        dict contains ``title``, ``url``, and ``content`` keys.
    """
    tool = _build_tool()
    extra = validation_feedback.strip() if validation_feedback else ""

    all_results: list[dict[str, Any]] = []
    section_texts: list[str] = []

    for dim in _SEARCH_DIMENSIONS:
        query = dim["template"].format(company=company_name, extra=extra).strip()
        results = _run_query(tool, query)
        all_results.extend(results)

        # Build a readable section for this dimension
        if results:
            header = dim["label"].upper()
            lines = [f"### {header}"]
            for r in results:
                title = r.get("title", "Untitled")
                url = r.get("url", "")
                content = r.get("content", r.get("snippet", ""))
                lines.append(f"- **{title}** ({url})\n  {content}")
            section_texts.append("\n".join(lines))

    # Also run the raw user query for broader coverage
    user_results = _run_query(tool, f"{company_name} {user_query} {extra}".strip())
    all_results.extend(user_results)
    if user_results:
        lines = ["### GENERAL"]
        for r in user_results:
            title = r.get("title", "Untitled")
            url = r.get("url", "")
            content = r.get("content", r.get("snippet", ""))
            lines.append(f"- **{title}** ({url})\n  {content}")
        section_texts.append("\n".join(lines))

    # Compile findings text
    findings = "\n\n".join(section_texts) if section_texts else "No results found."

    # Compile deduplicated source list
    sources = _deduplicate_sources(
        [
            {
                "title": r.get("title", "Untitled"),
                "url": r.get("url", ""),
                "content": r.get("content", r.get("snippet", "")),
            }
            for r in all_results
        ]
    )

    return {"findings": findings, "sources": sources}


# ---------------------------------------------------------------------------
# Legacy helpers (used by existing agents/research.py)
# ---------------------------------------------------------------------------

def tavily_search(query: str, max_results: int | None = None) -> list[dict]:
    """Run a single web search via Tavily and return raw result dicts.

    Kept for backward compatibility with ``agents/research.py``.
    """
    tool = _build_tool(max_results)
    return _run_query(tool, query)


def format_search_results(results: list[dict]) -> str:
    """Format raw Tavily results into a readable string for the LLM."""
    if not results:
        return "No search results found."

    parts: list[str] = []
    for i, r in enumerate(results, start=1):
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        content = r.get("content", "")
        parts.append(f"[{i}] {title}\n    URL: {url}\n    {content}")

    return "\n\n".join(parts)
