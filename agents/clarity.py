"""
Clarity Agent — determines whether the user's query is clear enough to
research and extracts the target company name.

Handles three scenarios:
1. **Explicit company** — the user names a company directly → clear.
2. **Follow-up** — a vague pronoun/reference but ``last_company_discussed``
   exists in state → resolve the company and mark clear.
3. **Ambiguous** — no company can be determined → ask a clarification
   question and mark needs_clarification.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_llm
from state import ResearchState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a query-clarity evaluator for a business research assistant.

Given a user query, recent conversation messages, and optionally the last
company that was discussed, decide:

1. **clarity_status** — ``"clear"`` if the query is specific enough to
   research (a company can be identified), or ``"needs_clarification"``
   if it is too vague.
2. **company_name** — the company the user is asking about.  If the query
   uses pronouns like "they", "their", "the company", or "it", and a
   ``last_company_discussed`` is provided, resolve it to that company.
3. **clarification_question** — a short, friendly follow-up question to
   ask the user ONLY when clarity_status is ``"needs_clarification"``.
   Leave as an empty string when the query is clear.
4. **query_focus** — the user's specific intent, for example
   "company overview", "competitors", "CEO / leadership",
   "future revenue forecast", "financial performance", or
   "recent developments".
5. **is_follow_up** — true when the query depends on prior context.
6. **resolved_query** — the fully resolved user query with vague references
   like "its", "their", or "the company" replaced by the company name.

Respond with **valid JSON only** — no markdown fences, no commentary:

{"clarity_status": "clear" | "needs_clarification", "company_name": "..." | "", "clarification_question": "..." | "", "query_focus": "...", "is_follow_up": true | false, "resolved_query": "..."}
"""

_DEFAULT_FOCUS = "company overview"

_FOCUS_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("competitor", "competitors", "rivals"), "competitors"),
    (("ceo", "founder", "leadership", "leader"), "CEO / leadership"),
    (("revenue", "forecast", "next 10 years", "expected"), "future revenue forecast"),
    (("financial", "profit", "earnings", "income"), "financial performance"),
    (("news", "recent", "development"), "recent developments"),
)

_FOLLOW_UP_REFERENCES: tuple[str, ...] = (
    "its",
    "it",
    "their",
    "they",
    "the company",
    "that company",
    "this company",
    "what about",
    "how about",
    "tell me more",
)


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_BARE_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort JSON extraction from an LLM response."""
    # Try direct parse first
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass

    # Try fenced code block
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try bare JSON object
    match = _JSON_BARE_RE.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Fallback heuristic (if the LLM response is unparseable)
# ---------------------------------------------------------------------------

def _fallback(
    user_query: str,
    last_company: str | None,
) -> dict[str, Any]:
    """Rule-based fallback when the LLM response cannot be parsed."""
    query_lower = user_query.lower().strip()
    focus = _detect_query_focus(user_query)
    is_follow_up = _looks_like_follow_up(user_query)

    if is_follow_up and last_company:
        return _clear_result(
            company=last_company,
            user_query=user_query,
            query_focus=focus,
            is_follow_up=True,
            resolved_query=_resolve_query(user_query, last_company, focus, True),
        )

    if is_follow_up and not last_company:
        return _unclear_result("Which company would you like me to research?")

    # If any capitalised multi-word token looks like a company name, guess clear
    # (very rough heuristic — only used as a last resort)
    words = user_query.split()
    capitalised = [w for w in words if w and w[0].isupper() and w not in {"I", "What", "How", "Tell", "Can", "Who", "Where", "When", "Why", "Is", "Are", "Do", "Does", "The", "A", "An"}]
    if len(capitalised) >= 1:
        company = " ".join(capitalised)
        return _clear_result(
            company=company,
            user_query=user_query,
            query_focus=focus,
            is_follow_up=False,
            resolved_query=user_query,
        )

    return _unclear_result("Which company would you like me to research?")


# ---------------------------------------------------------------------------
# Result builders
# ---------------------------------------------------------------------------

def _detect_query_focus(user_query: str, llm_focus: str | None = None) -> str:
    """Return a normalized query focus, using deterministic rules first."""
    query_lower = user_query.lower()

    for keywords, focus in _FOCUS_RULES:
        if any(keyword in query_lower for keyword in keywords):
            return focus

    if llm_focus:
        normalized = llm_focus.strip()
        if normalized:
            return normalized

    return _DEFAULT_FOCUS


def _looks_like_follow_up(user_query: str) -> bool:
    """Detect common follow-up wording that depends on prior context."""
    query_lower = user_query.lower()
    return any(reference in query_lower for reference in _FOLLOW_UP_REFERENCES)


def _resolve_query(
    user_query: str,
    company: str,
    query_focus: str,
    is_follow_up: bool,
    llm_resolved_query: str | None = None,
) -> str:
    """Build a fully resolved query for downstream research."""
    if not is_follow_up:
        return llm_resolved_query.strip() if llm_resolved_query else user_query

    if query_focus == "competitors":
        return f"tell me about {company}'s competitors"
    if query_focus == "CEO / leadership":
        return f"tell me about {company}'s CEO"
    if query_focus == "future revenue forecast":
        return f"what is {company}'s expected revenue in the next 10 years?"
    if query_focus == "financial performance":
        return f"tell me about {company}'s financial performance"
    if query_focus == "recent developments":
        return f"tell me about {company}'s recent developments"

    if llm_resolved_query:
        resolved = llm_resolved_query.strip()
        if resolved:
            return resolved

    return f"tell me about {company}"


def _as_bool(value: Any, default: bool = False) -> bool:
    """Convert common JSON-ish boolean values to bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return default


def _clear_result(
    company: str,
    user_query: str,
    query_focus: str,
    is_follow_up: bool,
    resolved_query: str,
) -> dict[str, Any]:
    return {
        "clarity_status": "clear",
        "company_name": company,
        "last_company_discussed": company,
        "clarification_question": "",
        "query_focus": query_focus,
        "is_follow_up": is_follow_up,
        "resolved_query": resolved_query,
        # Backward-compat keys for graph routing
        "is_clear": True,
        "refined_query": resolved_query,
        "status": "researching",
    }


def _unclear_result(question: str) -> dict[str, Any]:
    return {
        "clarity_status": "needs_clarification",
        "company_name": "",
        "clarification_question": question,
        "is_follow_up": False,
        # Backward-compat keys for graph routing
        "is_clear": False,
        "status": "clarifying",
    }


# ---------------------------------------------------------------------------
# Agent entry point
# ---------------------------------------------------------------------------

def clarity_agent(state: ResearchState) -> dict[str, Any]:
    """Assess query clarity and extract the target company.

    Returns a partial state update dict.
    """
    user_query: str = (
        state.get("user_query")
        or state.get("query")
        or ""
    )
    last_company: str = state.get("last_company_discussed") or ""
    messages: list = state.get("messages") or []

    # Build a concise conversation snippet for context (last 6 messages max)
    recent_messages = messages[-6:] if messages else []
    conversation_ctx = ""
    for msg in recent_messages:
        if isinstance(msg, dict):
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
        else:
            # LangChain BaseMessage objects
            role = getattr(msg, "type", "unknown")
            content = getattr(msg, "content", "")
        conversation_ctx += f"{role}: {content}\n"

    # ── Build the user prompt ───────────────────────────────────────────
    user_prompt = (
        f"User query: {user_query}\n\n"
        f"Recent conversation:\n{conversation_ctx}\n"
        f"Last company discussed: {last_company or 'None'}\n\n"
        "Respond with the JSON object described in your instructions."
    )

    # ── Call the LLM ────────────────────────────────────────────────────
    llm = get_llm(temperature=0.0)

    try:
        response = llm.invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])
        raw_text = response.content.strip()
        logger.debug("Clarity LLM raw response: %s", raw_text)
    except Exception:
        logger.exception("Clarity agent LLM call failed — using fallback")
        return _fallback(user_query, last_company or None)

    # ── Parse the response ──────────────────────────────────────────────
    parsed = _extract_json(raw_text)

    if parsed is None:
        logger.warning("Could not parse clarity JSON — using fallback")
        return _fallback(user_query, last_company or None)

    status = parsed.get("clarity_status", "").strip().lower()
    company = parsed.get("company_name", "").strip()
    question = parsed.get("clarification_question", "").strip()
    if company.lower() in {"company", "the company", "it", "its", "they", "them"}:
        company = ""
    query_focus = _detect_query_focus(user_query, parsed.get("query_focus", ""))
    is_follow_up = _as_bool(
        parsed.get("is_follow_up"),
        default=_looks_like_follow_up(user_query) and bool(last_company),
    )
    resolved_query = _resolve_query(
        user_query=user_query,
        company=company or last_company,
        query_focus=query_focus,
        is_follow_up=is_follow_up,
        llm_resolved_query=parsed.get("resolved_query", ""),
    )

    # ── Apply follow-up resolution ──────────────────────────────────────
    if not company and last_company and _looks_like_follow_up(user_query):
        company = last_company
        status = "clear"
        is_follow_up = True
        resolved_query = _resolve_query(
            user_query=user_query,
            company=company,
            query_focus=query_focus,
            is_follow_up=True,
            llm_resolved_query=parsed.get("resolved_query", ""),
        )

    # Do not continue to research if no company can be resolved.
    if not company and not last_company:
        return _unclear_result(
            question or "Which company would you like me to research?"
        )

    # ── Validate & return ───────────────────────────────────────────────
    if status == "clear" and company:
        return _clear_result(
            company=company,
            user_query=user_query,
            query_focus=query_focus,
            is_follow_up=is_follow_up,
            resolved_query=resolved_query,
        )

    if status == "needs_clarification":
        return _unclear_result(
            question or "Could you specify which company you'd like me to research?"
        )

    # If status is unrecognised but we got a company, treat as clear
    if company:
        return _clear_result(
            company=company,
            user_query=user_query,
            query_focus=query_focus,
            is_follow_up=is_follow_up,
            resolved_query=resolved_query,
        )

    # Last resort
    return _unclear_result(
        question or "Which company would you like me to research?"
    )
