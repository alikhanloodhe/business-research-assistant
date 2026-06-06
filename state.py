"""
Shared state schema for the business research assistant graph.

All agents read from and write to this shared state as it flows
through the LangGraph workflow.  The schema is defined as a TypedDict
so LangGraph can inspect the expected keys at graph-construction time.
"""

from __future__ import annotations

from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    TypedDict,
)

from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


# ---------------------------------------------------------------------------
# Main state schema
# ---------------------------------------------------------------------------

class ResearchState(TypedDict, total=False):
    """Shared state that flows through every node in the research graph.

    Convention: nodes return *partial* dicts — only the keys they change.
    LangGraph merges each partial update into the running state.

    Attributes
    ----------
    messages:
        Full conversation history.  Uses ``add_messages`` as a reducer
        so that successive node outputs *append* to the list rather
        than overwriting it.
    user_query:
        The raw query string submitted by the user.
    company_name:
        Company extracted from (or specified in) the user query.
    last_company_discussed:
        Tracks the most recent company for follow-up questions.
    query_focus:
        The user's specific research intent, such as ``"competitors"``,
        ``"CEO / leadership"``, or ``"future revenue forecast"``.
    is_follow_up:
        Whether the current user query depends on prior conversation context.
    resolved_query:
        Fully resolved query with pronouns like "its" or "the company"
        replaced by the actual company name.
    clarity_status:
        Set by the Clarity Agent — ``"clear"`` when the query is
        unambiguous, ``"needs_clarification"`` otherwise.
    clarification_question:
        Follow-up question generated when the query is unclear.
    research_findings:
        Accumulated research summaries produced by the Research Agent.
    sources:
        URLs / references backing the research findings.
    confidence_score:
        Numeric quality score (0-100) assigned by the Validator Agent.
    validation_result:
        ``"sufficient"`` or ``"insufficient"`` — the Validator's verdict.
    validation_feedback:
        Explanation from the Validator when research is insufficient.
    attempts:
        Number of research → validation loops completed so far.
    final_answer:
        The polished report produced by the Synthesis Agent.

    Backward-compatibility keys (used by existing agents / UI):
    -----------------------------------------------------------
    query:
        Alias kept for agents that read ``state["query"]``.
    refined_query:
        Query rewritten after a clarification round.
    is_clear:
        Boolean clarity flag consumed by ``graph.py`` routing helpers.
    user_clarification:
        The user's response to a clarification question.
    research_results:
        Legacy list of research result strings.
    validation_passed:
        Boolean validation flag consumed by ``graph.py`` routing.
    final_report:
        Legacy key read by ``app.py`` to display the report.
    iteration_count:
        Legacy loop counter used by agents.
    status:
        UI-facing status label.
    """

    # ── Core fields (requested schema) ──────────────────────────────────
    messages: Annotated[List[BaseMessage], add_messages]
    user_query: Optional[str]
    company_name: Optional[str]
    last_company_discussed: Optional[str]
    query_focus: Optional[str]
    is_follow_up: Optional[bool]
    resolved_query: Optional[str]
    clarity_status: Optional[Literal["clear", "needs_clarification"]]
    clarification_question: Optional[str]
    research_findings: Optional[List[Dict[str, Any]]]
    sources: Optional[List[str]]
    confidence_score: Optional[float]
    validation_result: Optional[Literal["sufficient", "insufficient"]]
    validation_feedback: Optional[str]
    attempts: Optional[int]
    final_answer: Optional[str]

    # ── Backward-compatibility fields (consumed by existing agents/UI) ──
    query: Optional[str]
    refined_query: Optional[str]
    is_clear: Optional[bool]
    user_clarification: Optional[str]
    research_results: Optional[List[str]]
    validation_passed: Optional[bool]
    final_report: Optional[str]
    iteration_count: Optional[int]
    status: Optional[
        Literal[
            "clarifying",
            "researching",
            "validating",
            "synthesizing",
            "complete",
        ]
    ]
