"""
Validator Agent — deterministic quality gate for research results.

Checks whether the research findings meet minimum thresholds before
the workflow proceeds to synthesis.  If the results are insufficient
and the retry budget has not been exhausted, the research agent will
loop again with the feedback provided here.
"""

from __future__ import annotations

import logging
from typing import Any

from state import ResearchState
from config import MAX_RESEARCH_ITERATIONS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
_MIN_CONFIDENCE: float = 6.0   # out of 10
_MIN_SOURCES: int = 3
_DEFAULT_FOCUS = "company overview"

_FOCUS_TERMS: dict[str, tuple[str, ...]] = {
    "CEO / leadership": (
        "ceo",
        "chief executive",
        "leadership",
        "executive",
        "founder",
    ),
    "competitors": (
        "competitor",
        "competitors",
        "rivals",
        "market share",
        "comparison",
        "competitive",
    ),
    "future revenue forecast": (
        "forecast",
        "projection",
        "estimate",
        "outlook",
        "analyst",
        "expected revenue",
        "future growth",
    ),
    "financial performance": (
        "revenue",
        "earnings",
        "income",
        "profit",
        "margin",
        "financial results",
        "quarterly",
        "annual",
    ),
    "recent developments": (
        "news",
        "recent",
        "latest",
        "announcement",
        "development",
        "launch",
        "partnership",
        "regulatory",
        "strategic update",
    ),
    "company overview": (),
}


# ---------------------------------------------------------------------------
# Focus relevance helpers
# ---------------------------------------------------------------------------

def _normalize_focus(query_focus: str | None) -> str:
    """Return a supported focus label."""
    focus = (query_focus or _DEFAULT_FOCUS).strip()
    return focus if focus in _FOCUS_TERMS else _DEFAULT_FOCUS


def _find_focus_matches(findings: str, query_focus: str) -> list[str]:
    """Return focus-specific terms found in the research text."""
    terms = _FOCUS_TERMS[_normalize_focus(query_focus)]
    findings_lower = findings.lower()
    return [term for term in terms if term in findings_lower]


def _focus_feedback(query_focus: str, company: str, resolved_query: str) -> str:
    """Build actionable feedback for a focus relevance failure."""
    target = company or resolved_query or "the target company"
    focus = _normalize_focus(query_focus)

    if focus == "CEO / leadership":
        return (
            f"Research is too broad. Need CEO-specific information about "
            f"{target}'s current leadership."
        )
    if focus == "competitors":
        return (
            f"Research is too broad. Need competitor-specific information about "
            f"{target}'s rivals, comparisons, or market share."
        )
    if focus == "future revenue forecast":
        return (
            f"Research is too broad. Need forecast-specific information about "
            f"{target}'s expected revenue, analyst projections, or future growth."
        )
    if focus == "financial performance":
        return (
            f"Research is too broad. Need financial-performance information about "
            f"{target}'s revenue, earnings, profitability, or recent results."
        )
    if focus == "recent developments":
        return (
            f"Research is too broad. Need recent-development information about "
            f"{target}'s latest news, announcements, launches, partnerships, or "
            "strategic updates."
        )

    return "Research is too broad. Need more relevant company overview information."


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------

def validator_agent(state: ResearchState) -> dict[str, Any]:
    """Validate research quality and decide whether to accept or retry.

    Sufficient when **all** of the following hold:
    - ``confidence_score`` ≥ 6
    - at least 3 sources
    - ``research_findings`` is non-empty
    - findings match the requested ``query_focus``

    If insufficient **and** the attempt budget (``MAX_RESEARCH_ITERATIONS``)
    is exhausted, the results are force-accepted so the graph doesn't loop
    forever.

    Returns
    -------
    dict
        Partial state update with ``validation_result``,
        ``validation_feedback``, and backward-compat routing keys.
    """
    # ── Read state ──────────────────────────────────────────────────────
    findings: str = state.get("research_findings") or ""
    sources: list = state.get("sources") or []
    confidence: float = state.get("confidence_score") or 0.0
    company: str = state.get("company_name") or ""
    query_focus = _normalize_focus(state.get("query_focus"))
    resolved_query: str = state.get("resolved_query") or ""
    user_query: str = (
        state.get("user_query")
        or state.get("refined_query")
        or state.get("query")
        or ""
    )
    attempts: int = (
        state.get("attempts")
        or state.get("iteration_count")
        or 0
    )

    # ── Collect reasons for insufficiency ───────────────────────────────
    issues: list[str] = []

    has_findings = bool(findings and findings.strip() != "No results found.")
    if not has_findings:
        issues.append("research findings are empty or missing")

    if len(sources) < _MIN_SOURCES:
        issues.append(
            f"only {len(sources)} source(s) found (need at least {_MIN_SOURCES})"
        )

    if confidence < _MIN_CONFIDENCE:
        issues.append(
            f"confidence score is {confidence:.1f}/10 "
            f"(minimum {_MIN_CONFIDENCE:.0f} required)"
        )

    focus_matches = _find_focus_matches(findings, query_focus)
    if query_focus != _DEFAULT_FOCUS and not focus_matches:
        issues.append(_focus_feedback(query_focus, company, resolved_query or user_query))

    # ── Decision ────────────────────────────────────────────────────────
    is_sufficient = len(issues) == 0
    budget_exhausted = attempts >= MAX_RESEARCH_ITERATIONS

    if is_sufficient:
        feedback = "Research meets all quality thresholds."
        logger.info(
            "Validation PASSED for '%s' (focus=%s, confidence=%.1f, sources=%d)",
            company or user_query,
            query_focus,
            confidence,
            len(sources),
        )
    else:
        feedback = "Insufficient: " + "; ".join(issue.rstrip(".") for issue in issues) + "."
        if budget_exhausted:
            logger.warning(
                "Validation FAILED but retry budget exhausted (%d/%d) — "
                "force-accepting results for '%s'",
                attempts,
                MAX_RESEARCH_ITERATIONS,
                company or user_query,
            )
        else:
            logger.info(
                "Validation FAILED for '%s' (focus=%s, attempt %d/%d): %s",
                company or user_query,
                query_focus,
                attempts,
                MAX_RESEARCH_ITERATIONS,
                feedback,
            )

    # Force-accept when retries are exhausted to prevent infinite loops
    accepted = is_sufficient or budget_exhausted

    return {
        # Core fields
        "validation_result": "sufficient" if accepted else "insufficient",
        "validation_feedback": feedback,

        # Backward-compat keys (consumed by graph.py routing)
        "validation_passed": accepted,
        "status": "synthesizing" if accepted else "researching",
    }
