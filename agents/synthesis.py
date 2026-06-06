"""
Synthesis Agent — produces the final user-facing research report.

Takes validated research findings, source URLs, and conversation context
and asks the LLM to compose a structured, markdown-formatted answer.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_llm
from state import ResearchState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a senior business analyst who writes clear, concise, and factual
business research answers.

Rules:
- Directly answer the user's specific question.
- Structure your answer using ONLY the markdown sections provided by the user.
- If information for a section is unavailable, say so honestly — do NOT
  invent facts.
- Do not include broad company overview sections unless they are explicitly
  requested in the provided section list.
- Reference source URLs inline where appropriate.
- Keep the tone professional and concise.
- End with a confidence note and a numbered source list.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_sources_block(sources: list[str]) -> str:
    """Build a numbered source list for the prompt context."""
    if not sources:
        return "No sources available."
    return "\n".join(f"[{i}] {url}" for i, url in enumerate(sources, 1))


def _format_conversation(messages: list) -> str:
    """Render the last few messages as plain text for context."""
    recent = messages[-4:] if messages else []
    lines: list[str] = []
    for msg in recent:
        if isinstance(msg, dict):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
        else:
            role = getattr(msg, "type", "unknown")
            content = getattr(msg, "content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no prior conversation)"


_MAX_FINDINGS_CHARS = 4000

_DEFAULT_FOCUS = "company overview"

_SECTION_PLANS: dict[str, list[str]] = {
    "CEO / leadership": [
        "Direct Answer",
        "CEO / Leadership Profile",
        "Recent Leadership-Related Developments",
        "Business Impact",
        "Confidence",
        "Sources",
    ],
    "competitors": [
        "Direct Answer",
        "Main Competitors",
        "Competitive Position",
        "Key Risks / Market Pressure",
        "Confidence",
        "Sources",
    ],
    "future revenue forecast": [
        "Direct Answer",
        "Revenue Outlook",
        "Key Growth Drivers",
        "Uncertainties / Assumptions",
        "Confidence",
        "Sources",
    ],
    "financial performance": [
        "Direct Answer",
        "Latest Financial Performance",
        "Revenue / Profitability Trends",
        "Business Interpretation",
        "Confidence",
        "Sources",
    ],
    "recent developments": [
        "Direct Answer",
        "Recent Developments",
        "Why It Matters",
        "Confidence",
        "Sources",
    ],
    "company overview": [
        "Company Overview",
        "Key Findings",
        "Recent Developments",
        "Financial / Business Insights",
        "Competitors / Market Position",
        "Confidence",
        "Sources",
    ],
}


def _normalize_focus(query_focus: str | None) -> str:
    """Return a supported query focus label."""
    focus = (query_focus or _DEFAULT_FOCUS).strip()
    return focus if focus in _SECTION_PLANS else _DEFAULT_FOCUS


def _format_section_plan(query_focus: str) -> str:
    """Render the required markdown headings for the selected focus."""
    return "\n".join(f"## {section}" for section in _SECTION_PLANS[query_focus])


def _truncate_to_sentence(text: str, max_chars: int = _MAX_FINDINGS_CHARS) -> str:
    """Truncate *text* to at most *max_chars*, ending at a full sentence.

    Looks for the last sentence-ending punctuation (. ! ?) within the
    limit and cuts there.  If none is found, falls back to the last
    whitespace boundary so words aren't split mid-token.
    """
    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars]

    # Find the last sentence boundary
    for i in range(len(truncated) - 1, -1, -1):
        if truncated[i] in ".!?" and (i + 1 >= len(truncated) or truncated[i + 1] in " \n"):
            return truncated[: i + 1]

    # No sentence boundary — fall back to last whitespace
    last_space = truncated.rfind(" ")
    if last_space > 0:
        return truncated[:last_space] + "…"

    return truncated + "…"


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------

def synthesis_agent(state: ResearchState) -> dict[str, Any]:
    """Synthesise validated research into a final markdown report.

    Returns
    -------
    dict
        Partial state update with ``final_answer``,
        ``last_company_discussed``, and backward-compat keys.
    """
    company: str = state.get("company_name") or ""
    user_query: str = (
        state.get("user_query")
        or state.get("refined_query")
        or state.get("query")
        or ""
    )
    resolved_query: str = state.get("resolved_query") or state.get("refined_query") or user_query
    query_focus = _normalize_focus(state.get("query_focus"))
    findings: str = state.get("research_findings") or ""
    sources: list = state.get("sources") or []
    confidence: float = state.get("confidence_score") or 0.0
    messages: list = state.get("messages") or []

    # If findings were stored as a list (backward-compat), join them
    if isinstance(findings, list):
        findings = "\n\n---\n\n".join(findings)

    # ── Trim to stay within token budgets ───────────────────────────────
    findings = _truncate_to_sentence(findings)

    # Sources: keep only URLs (titles/content already in findings)
    source_urls = [
        s if isinstance(s, str) else s.get("url", "")
        for s in sources
    ]
    source_urls = [u for u in source_urls if u][:10]  # cap at 10

    # ── Build the user prompt ───────────────────────────────────────────
    forecast_instruction = (
        "For forecast-related sections, clearly state that forecasts are "
        "estimates and are not guaranteed.\n"
        if query_focus == "future revenue forecast"
        else ""
    )
    weak_research_instruction = (
        "The research appears weak or incomplete. Say what is missing and "
        "avoid overstating confidence.\n"
        if confidence < 6.0 or not source_urls or findings == "No results found."
        else ""
    )

    user_prompt = (
        f"**Company:** {company or 'Not specified'}\n"
        f"**Original user question:** {user_query}\n"
        f"**Resolved question to answer:** {resolved_query}\n"
        f"**Query focus:** {query_focus}\n\n"
        f"**Conversation context:**\n{_format_conversation(messages)}\n\n"
        f"**Research findings:**\n{findings or 'No findings available.'}\n\n"
        f"**Sources:**\n{_format_sources_block(source_urls)}\n\n"
        f"**Confidence score:** {confidence:.1f} / 10\n\n"
        f"**Required sections:**\n{_format_section_plan(query_focus)}\n\n"
        f"{forecast_instruction}"
        f"{weak_research_instruction}"
        "Using only the current-turn research findings and sources above, "
        "write a focused answer to the resolved question. "
        "Do not repeat a full company overview for narrow follow-up questions. "
        "Include source URLs from the list above where relevant. "
        "In the Confidence section, briefly explain what the score means "
        "and note any gaps."
    )

    # ── Call the LLM ────────────────────────────────────────────────────
    llm = get_llm()

    try:
        response = llm.invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])
        final_answer = response.content.strip()
    except Exception as exc:
        logger.exception(
            "Synthesis LLM call failed for query '%s': %s",
            resolved_query,
            exc,
        )
        final_answer = (
            f"## Direct Answer\n\n"
            f"I could not synthesize a polished answer, but here are the "
            f"current-turn findings for: {resolved_query}\n\n"
            f"{findings}\n\n"
            f"## Sources\n\n{_format_sources_block(sources)}\n\n"
            f"*Confidence: {confidence:.1f}/10 — report generated from raw "
            f"findings due to a synthesis error.*"
        )

    logger.info("Synthesis complete for '%s'", company or user_query)

    return {
        # Core fields
        "final_answer": final_answer,
        "last_company_discussed": company,

        # Backward-compat keys (consumed by app.py / graph.py)
        "final_report": final_answer,
        "status": "complete",
    }
