"""
Command-line chat interface for the Business Research Assistant.

Uses LangGraph's native ``interrupt()`` / ``Command(resume=...)``
mechanism for human-in-the-loop clarification.

Usage::

    python app.py
"""

from __future__ import annotations

import sys
import uuid

from langgraph.types import Command

from config import validate_config
from graph import build_graph
from state import ResearchState

_EXIT_COMMANDS = {"exit", "quit", "q", "bye"}


def reset_turn_state(state: ResearchState, user_query: str) -> ResearchState:
    """Reset per-turn fields while preserving conversation memory.

    This prevents stale research output from a previous turn from being
    reused when the user asks a focused follow-up question.
    """
    return {
        **state,
        "user_query": user_query,
        "query": user_query,
        "research_findings": None,
        "sources": [],
        "confidence_score": None,
        "validation_result": None,
        "validation_feedback": None,
        "attempts": 0,
        "final_answer": None,
        "query_focus": None,
        "resolved_query": None,
        "is_follow_up": None,
        # Backward-compat fields used by existing graph nodes.
        "research_results": [],
        "validation_passed": None,
        "final_report": None,
        "iteration_count": 0,
    }


def _extract_interrupt_question(snapshot) -> str | None:
    """Extract the clarification question from a graph state snapshot."""
    for task in snapshot.tasks:
        if hasattr(task, "interrupts") and task.interrupts:
            return task.interrupts[0].value
    return None


def main() -> None:
    """Run the interactive research assistant loop."""

    try:
        validate_config()
    except EnvironmentError as exc:
        print(f"\n❌ {exc}\n")
        sys.exit(1)

    graph = build_graph()

    messages: list[dict[str, str]] = []
    last_company: str = ""

    print("\n🔍 Business Research Assistant")
    print("   Ask any business research question. Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        if not user_input:
            continue
        if user_input.lower() in _EXIT_COMMANDS:
            print("\nGoodbye! 👋")
            break

        messages.append({"role": "user", "content": user_input})

        # Each query gets a fresh thread_id so old findings don't leak.
        # Messages and last_company are carried over manually.
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        state = reset_turn_state({
            "messages": messages,
            "last_company_discussed": last_company,
        }, user_input)

        # ── Invoke the graph ────────────────────────────────────────────
        try:
            result = graph.invoke(state, config)
        except Exception as exc:
            print(f"\n⚠️  An error occurred: {exc}\n")
            continue

        # ── Handle interrupts (clarification loop) ──────────────────────
        # When the clarification_interrupt node calls interrupt(), the
        # graph pauses and snapshot.next is non-empty.  We surface the
        # question, collect the answer, and resume with Command(resume=).
        snapshot = graph.get_state(config)
        while snapshot.next:
            question = _extract_interrupt_question(snapshot)
            if question:
                print(f"\nAssistant: 🤔 {question}")
                messages.append({"role": "assistant", "content": question})

            try:
                clarification = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\nGoodbye! 👋")
                sys.exit(0)

            if clarification.lower() in _EXIT_COMMANDS:
                print("\nGoodbye! 👋")
                sys.exit(0)

            messages.append({"role": "user", "content": clarification})

            # Resume the graph — the interrupt() call returns this value
            try:
                result = graph.invoke(Command(resume=clarification), config)
            except Exception as exc:
                print(f"\n⚠️  An error occurred: {exc}\n")
                break

            snapshot = graph.get_state(config)

        # ── Display the final answer ────────────────────────────────────
        answer = result.get("final_answer") or result.get("final_report") or ""

        if answer:
            print(f"\nAssistant:\n{answer}\n")
            messages.append({"role": "assistant", "content": answer})
        else:
            fallback = "I wasn't able to produce a report. Please try rephrasing."
            print(f"\nAssistant: {fallback}\n")
            messages.append({"role": "assistant", "content": fallback})

        # ── Preserve context for follow-ups ─────────────────────────────
        if result.get("last_company_discussed"):
            last_company = result["last_company_discussed"]
        elif result.get("company_name"):
            last_company = result["company_name"]


if __name__ == "__main__":
    main()
