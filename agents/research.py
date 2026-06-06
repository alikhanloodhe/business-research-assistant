"""
Research Agent — searches for focused company data using Tavily and
computes a relevance-aware confidence score.
"""

from __future__ import annotations

import logging
from typing import Any

from state import ResearchState
from tools.search import tavily_search

logger = logging.getLogger(__name__)

_DEFAULT_FOCUS = "company overview"

_FOCUSED_QUERY_TEMPLATES: dict[str, tuple[str, ...]] = {
    "CEO / leadership": (
        "{company} CEO current leadership latest news",
        "{company} CEO role strategy recent developments",
        "{company} executive leadership profile",
    ),
    "competitors": (
        "{company} top competitors market share",
        "{company} competitors comparison latest",
        "{company} industry rivals competitive position",
    ),
    "future revenue forecast": (
        "{company} revenue forecast next 10 years analyst projections",
        "{company} long term revenue growth forecast",
        "{company} future revenue estimates analyst outlook",
    ),
    "financial performance": (
        "{company} latest financial results revenue profit earnings",
        "{company} annual revenue income statement latest",
        "{company} quarterly earnings latest",
    ),
    "recent developments": (
        "{company} recent developments latest news",
        "{company} business updates latest",
        "{company} strategic initiatives recent",
    ),
    "company overview": (
        "{company} company overview business model",
        "{company} recent news financial performance",
        "{company} competitors market position",
    ),
}

_FOCUS_RELEVANCE_TERMS: dict[str, tuple[str, ...]] = {
    "CEO / leadership": ("ceo", "chief executive", "leadership", "executive", "founder", "strategy"),
    "competitors": ("competitor", "competitors", "rivals", "market share", "competitive", "industry"),
    "future revenue forecast": ("revenue", "forecast", "projection", "estimate", "growth", "outlook", "analyst"),
    "financial performance": ("revenue", "profit", "earnings", "income", "financial", "quarterly", "annual"),
    "recent developments": ("recent", "latest", "news", "development", "update", "initiative"),
    "company overview": ("overview", "business model", "revenue", "competitors", "market", "company"),
}


# ---------------------------------------------------------------------------
# Query generation and formatting
# ---------------------------------------------------------------------------

def _normalize_focus(query_focus: str | None) -> str:
    """Return a supported focus label, falling back to company overview."""
    focus = (query_focus or _DEFAULT_FOCUS).strip()
    return focus if focus in _FOCUSED_QUERY_TEMPLATES else _DEFAULT_FOCUS


def _build_search_queries(
    *,
    company_name: str,
    resolved_query: str,
    query_focus: str,
    validation_feedback: str,
) -> list[str]:
    """Build focused Tavily queries for the current user intent."""
    templates = _FOCUSED_QUERY_TEMPLATES[_normalize_focus(query_focus)]
    queries = [template.format(company=company_name).strip() for template in templates]

    if validation_feedback:
        base_query = resolved_query or queries[0]
        queries.append(f"{base_query} {validation_feedback}".strip())

    return queries


def _deduplicate_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate Tavily results by URL while preserving order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for source in sources:
        url = source.get("url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        unique.append(source)
    return unique


def _format_findings_by_query(
    query_results: list[tuple[str, list[dict[str, Any]]]],
) -> str:
    """Render grouped Tavily results into text for validation/synthesis."""
    sections: list[str] = []

    for query, results in query_results:
        if not results:
            continue

        lines = [f"### Search query: {query}"]
        for result in results:
            title = result.get("title", "Untitled")
            url = result.get("url", "")
            content = result.get("content", result.get("snippet", ""))
            lines.append(f"- **{title}** ({url})\n  {content}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections) if sections else "No results found."


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------

def _compute_confidence(
    findings: str,
    sources: list[dict[str, Any]],
    company_name: str,
    query_focus: str,
) -> float:
    """Compute a 0-10 confidence score weighted toward query-focus relevance."""
    score: float = 0.0
    normalized_focus = _normalize_focus(query_focus)
    findings_lower = findings.lower()

    if findings and findings.strip() != "No results found.":
        score += 2.0

    score += min(len(sources), 4)

    if company_name and company_name.lower() in findings.lower():
        score += 2.0

    relevance_terms = _FOCUS_RELEVANCE_TERMS[normalized_focus]
    matched_terms = sum(1 for term in relevance_terms if term in findings_lower)
    relevance_score = min(matched_terms, 2)
    score += relevance_score

    if len(findings) > 500:
        score += 1.0

    # Narrow follow-ups should not receive high confidence unless the results
    # actually mention focus-specific terms.
    if normalized_focus != _DEFAULT_FOCUS and relevance_score == 0:
        return min(score, 5.0)

    return min(score, 10.0)


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------

def research_agent(state: ResearchState) -> dict[str, Any]:
    """Search for company data and return scored research findings.

    Reads
    -----
    - ``company_name`` — the target company (set by the clarity agent).
    - ``user_query`` / ``query`` — the original user question.
    - ``resolved_query`` — follow-up question rewritten with company context.
    - ``query_focus`` — focused research intent from the clarity agent.
    - ``validation_feedback`` — optional feedback from a prior validation
      pass, used to add one improved query.
    - ``attempts`` / ``iteration_count`` — current loop counter.

    Returns
    -------
    dict
        Partial state update with ``research_findings``, ``sources``,
        ``confidence_score``, ``attempts``, and backward-compat keys.
    """
    company_name: str = state.get("company_name") or ""
    user_query: str = (
        state.get("user_query")
        or state.get("refined_query")
        or state.get("query")
        or ""
    )
    resolved_query: str = (
        state.get("resolved_query")
        or state.get("refined_query")
        or user_query
    )
    query_focus = _normalize_focus(state.get("query_focus"))
    validation_feedback: str = state.get("validation_feedback") or ""
    attempts: int = state.get("attempts") or state.get("iteration_count") or 0

    # ── Guard: nothing to search for ────────────────────────────────────
    if not company_name and not user_query:
        logger.warning("Research agent invoked with no company or query")
        return {
            "research_findings": "No company or query provided.",
            "sources": [],
            "confidence_score": 0.0,
            "attempts": attempts + 1,
            # Backward-compat
            "research_results": [],
            "iteration_count": attempts + 1,
            "status": "validating",
        }

    # ── Run focused Tavily searches ─────────────────────────────────────
    try:
        search_queries = _build_search_queries(
            company_name=company_name,
            resolved_query=resolved_query,
            query_focus=query_focus,
            validation_feedback=validation_feedback,
        )
        logger.info(
            "Research queries for '%s' (%s): %s",
            company_name or resolved_query,
            query_focus,
            search_queries,
        )

        query_results: list[tuple[str, list[dict[str, Any]]]] = []
        all_sources: list[dict[str, Any]] = []
        for search_query in search_queries:
            results = tavily_search(search_query)
            query_results.append((search_query, results))
            all_sources.extend(results)

        findings = _format_findings_by_query(query_results)
        sources = _deduplicate_sources(
            [
                {
                    "title": result.get("title", "Untitled"),
                    "url": result.get("url", ""),
                    "content": result.get("content", result.get("snippet", "")),
                }
                for result in all_sources
            ]
        )
    except Exception:
        logger.exception("Focused Tavily research failed — returning empty results")
        findings = ""
        sources = []

    # ── Score the results ───────────────────────────────────────────────
    confidence = _compute_confidence(findings, sources, company_name, query_focus)
    logger.info(
        "Research complete: focus=%s, %d sources, confidence=%.1f/10",
        query_focus,
        len(sources),
        confidence,
    )

    # ── Build source URLs list for the state schema ─────────────────────
    source_urls: list[str] = [s.get("url", "") for s in sources if s.get("url")]

    # ── Return partial state update ─────────────────────────────────────
    return {
        # Core fields
        "research_findings": findings,
        "sources": source_urls,
        "confidence_score": confidence,
        "attempts": attempts + 1,

        # Backward-compat fields (used by validator, synthesis, graph)
        "research_results": [findings] if findings else [],
        "iteration_count": attempts + 1,
        "status": "validating",
    }
