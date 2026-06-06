"""
LangGraph workflow for the multi-agent business research assistant.

Graph topology::

    START ─→ clarity
                │
                ├─ "needs_clarification" ─→ clarification_interrupt (pauses)
                │                              │  (user resumes)
                │                              └─→ research
                │
                └─ "clear" ─→ research
                                 │
                                 ├─ confidence ≥ 6 ──→ synthesis ─→ END
                                 │
                                 └─ confidence < 6 ──→ validator
                                                          │
                                                          ├─ "sufficient"     ─→ synthesis ─→ END
                                                          ├─ "insufficient"
                                                          │   & attempts < 3  ─→ research  (retry)
                                                          └─ otherwise        ─→ synthesis ─→ END

Human-in-the-Loop:
    The ``clarification_interrupt`` node uses LangGraph's native
    ``interrupt()`` to pause execution. The caller resumes with
    ``Command(resume=user_answer)`` and the graph continues to research.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from state import ResearchState
from agents.clarity import clarity_agent
from agents.research import research_agent
from agents.validator import validator_agent
from agents.synthesis import synthesis_agent

# ── Thresholds ──────────────────────────────────────────────────────────────
_HIGH_CONFIDENCE: float = 6.0
_MAX_ATTEMPTS: int = 3


# ---------------------------------------------------------------------------
# Interrupt node — human-in-the-loop clarification
# ---------------------------------------------------------------------------

# Phrases that are too vague to be a company name
_VAGUE_PHRASES: set[str] = {
    "the company", "that company", "this company", "a company",
    "the business", "that business", "this business",
    "it", "them", "they", "their", "its",
    "same", "same company", "same one",
    "not sure", "idk", "i don't know", "unknown", "no idea",
    "company", "business",
}

_MAX_CLARIFICATION_ROUNDS = 3


def is_valid_company_clarification(text: str) -> bool:
    """Check whether *text* looks like a specific company name.

    Returns ``False`` for vague pronouns, filler phrases, and very
    short single-character inputs.  Returns ``True`` for anything
    that appears to be an actual company name.
    """
    cleaned = text.strip().lower()

    # Reject empty or single-character inputs
    if len(cleaned) <= 1:
        return False

    # Reject known vague phrases
    if cleaned in _VAGUE_PHRASES:
        return False

    # Reject if it starts with common vague prefixes
    vague_prefixes = ("tell me about ", "what about ", "how about ")
    for prefix in vague_prefixes:
        remainder = cleaned.removeprefix(prefix)
        if remainder != cleaned and remainder in _VAGUE_PHRASES:
            return False

    return True


def clarification_interrupt_node(state: ResearchState) -> dict:
    """Pause the graph to collect user clarification.

    Uses LangGraph's ``interrupt()`` to suspend execution.  If the
    user's response is still vague (e.g. "the company", "it"),
    the node interrupts again with a stronger prompt — up to
    ``_MAX_CLARIFICATION_ROUNDS`` times.

    Only continues to the Research Agent once a valid company name
    is provided.
    """
    question = (
        state.get("clarification_question")
        or "Which company are you asking about?"
    )
    original_query = state.get("user_query") or state.get("query") or ""

    # ── Clarification loop ───────────────────────────────────────────
    # Each call to interrupt() pauses the graph.  When resumed with
    # Command(resume=answer), interrupt() returns the answer and
    # execution continues.  If the answer is still vague we call
    # interrupt() again with a stronger prompt.
    clarification = ""
    for attempt in range(_MAX_CLARIFICATION_ROUNDS):
        if attempt == 0:
            # First interrupt — use the clarity agent's question
            clarification = interrupt(question)
        else:
            # Subsequent interrupts — stronger prompt
            clarification = interrupt(
                "That doesn't look like a specific company name. "
                "Please provide the exact company name, for example: "
                "Apple, Tesla, Microsoft, Google, or Nvidia."
            )

        if is_valid_company_clarification(clarification):
            break

    # ── Build updated state ──────────────────────────────────────────
    company = clarification.strip()
    if company.islower():
        company = company.title()
    resolved_query = f"Research {company} as a company"

    return {
        "user_query": resolved_query,
        "query": resolved_query,
        "resolved_query": resolved_query,
        "query_focus": "company overview",
        "is_follow_up": False,
        "company_name": company,
        "last_company_discussed": company,
        "clarity_status": "clear",
        "is_clear": True,
        "clarification_question": None,
        "user_clarification": clarification,
        "refined_query": resolved_query,
        "status": "researching",
    }


# ---------------------------------------------------------------------------
# Routing helpers
# ---------------------------------------------------------------------------

def route_after_clarity(state: ResearchState) -> str:
    """Route after the Clarity Agent.

    - ``"clear"`` → proceed to research.
    - ``"needs_clarification"`` → pause for user clarification via interrupt.
    """
    clarity = state.get("clarity_status", "")

    if clarity == "clear" or state.get("is_clear"):
        return "research"

    return "clarification_interrupt"


def route_after_research(state: ResearchState) -> str:
    """Route after the Research Agent.

    High-confidence results (≥ 6) skip validation and go straight
    to synthesis.  Lower-confidence results go to the validator.
    """
    confidence: float = state.get("confidence_score") or 0.0

    if confidence >= _HIGH_CONFIDENCE:
        return "synthesis"

    return "validator"


def route_after_validation(state: ResearchState) -> str:
    """Route after the Validator Agent.

    - ``"sufficient"`` → synthesis.
    - ``"insufficient"`` + remaining budget → research retry.
    - Budget exhausted → synthesis.
    """
    result = state.get("validation_result", "")
    attempts: int = state.get("attempts") or state.get("iteration_count") or 0

    is_sufficient = (
        result == "sufficient"
        or state.get("validation_passed")
    )

    if is_sufficient:
        return "synthesis"

    if attempts < _MAX_ATTEMPTS:
        return "research"

    return "synthesis"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(checkpointer=None):
    """Construct and compile the research assistant state graph.

    Parameters
    ----------
    checkpointer:
        LangGraph checkpointer for state persistence and interrupt
        support.  Defaults to ``MemorySaver`` (in-memory).

    Returns
    -------
    CompiledStateGraph
        A compiled graph ready for ``.invoke()`` or ``.stream()``.
    """
    graph = StateGraph(ResearchState)

    # ── Nodes ───────────────────────────────────────────────────────────
    graph.add_node("clarity", clarity_agent)
    graph.add_node("clarification_interrupt", clarification_interrupt_node)
    graph.add_node("research", research_agent)
    graph.add_node("validator", validator_agent)
    graph.add_node("synthesis", synthesis_agent)

    # ── Entry point ─────────────────────────────────────────────────────
    graph.add_edge(START, "clarity")

    # ── After clarity ───────────────────────────────────────────────────
    graph.add_conditional_edges(
        "clarity",
        route_after_clarity,
        {
            "research": "research",
            "clarification_interrupt": "clarification_interrupt",
        },
    )

    # ── After clarification (interrupt resumes) → research ──────────────
    graph.add_edge("clarification_interrupt", "research")

    # ── After research ──────────────────────────────────────────────────
    graph.add_conditional_edges(
        "research",
        route_after_research,
        {
            "synthesis": "synthesis",
            "validator": "validator",
        },
    )

    # ── After validation ────────────────────────────────────────────────
    graph.add_conditional_edges(
        "validator",
        route_after_validation,
        {
            "synthesis": "synthesis",
            "research": "research",
        },
    )

    # ── Synthesis → END ─────────────────────────────────────────────────
    graph.add_edge("synthesis", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
