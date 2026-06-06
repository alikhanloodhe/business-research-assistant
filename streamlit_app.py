"""
Streamlit chat interface for the Business Research Assistant.

Uses LangGraph's native ``interrupt()`` / ``Command(resume=...)``
mechanism for human-in-the-loop clarification.

Run with::

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import uuid

import streamlit as st
from langgraph.types import Command

from config import validate_config
from graph import build_graph

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Business Research Assistant",
    page_icon="🔍",
    layout="centered",
)

# ── Custom styles ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .app-header { text-align: center; padding: 1.5rem 0 1rem 0; }
    .app-header h1 {
        font-size: 1.75rem; font-weight: 700;
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .app-header p { font-size: 0.85rem; color: #9ca3af; }
    .source-pill {
        display: inline-block; background: #1e1e2e; border: 1px solid #313244;
        border-radius: 6px; padding: 0.3rem 0.6rem; margin: 0.2rem 0.15rem;
        font-size: 0.75rem; color: #a5b4fc; text-decoration: none;
        transition: background 0.2s;
    }
    .source-pill:hover { background: #313244; color: #c7d2fe; }
    .source-divider { border-top: 1px solid #313244; margin: 0.75rem 0 0.5rem 0; }
    header[data-testid="stHeader"] { background: transparent; }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>🔍 Business Research Assistant</h1>
    <p>Multi-agent research powered by LangGraph · Gemini · Groq · Tavily</p>
</div>
""", unsafe_allow_html=True)

# ── Validate environment ────────────────────────────────────────────────────
try:
    validate_config()
except EnvironmentError as exc:
    st.error(str(exc))
    st.stop()

# ── Session state ───────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "graph_messages" not in st.session_state:
    st.session_state.graph_messages = []
if "last_company" not in st.session_state:
    st.session_state.last_company = ""
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "interrupted_thread_id" not in st.session_state:
    st.session_state.interrupted_thread_id = None  # thread_id when interrupt is pending


# ── Helpers ─────────────────────────────────────────────────────────────────

def _render_sources(sources: list[str]) -> None:
    """Render source URLs as styled pills."""
    if not sources:
        return
    pills_html = ""
    for i, url in enumerate(sources[:10], 1):
        if url:
            domain = url.split("//")[-1].split("/")[0]
            pills_html += (
                f'<a href="{url}" target="_blank" class="source-pill">'
                f'{i}. {domain}</a> '
            )
    if pills_html:
        st.markdown('<div class="source-divider"></div>', unsafe_allow_html=True)
        st.markdown(f"**📎 Sources**\n\n{pills_html}", unsafe_allow_html=True)


def _extract_interrupt_question(snapshot) -> str | None:
    """Extract the clarification question from a graph state snapshot."""
    for task in snapshot.tasks:
        if hasattr(task, "interrupts") and task.interrupts:
            return task.interrupts[0].value
    return None


# ── Display chat history ───────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            _render_sources(msg["sources"])

# ── Chat input ──────────────────────────────────────────────────────────────
user_input = st.chat_input(
    "Provide clarification…" if st.session_state.interrupted_thread_id
    else "Ask a business research question…"
)

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.graph_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    graph = st.session_state.graph

    with st.chat_message("assistant"):
        is_resume = st.session_state.interrupted_thread_id is not None

        with st.spinner(
            "🔄 Processing clarification…" if is_resume else "🔍 Agents researching…"
        ):
            try:
                if is_resume:
                    # ── Resume from interrupt ───────────────────────────
                    config = {"configurable": {"thread_id": st.session_state.interrupted_thread_id}}
                    result = graph.invoke(Command(resume=user_input), config)
                    st.session_state.interrupted_thread_id = None
                else:
                    # ── New query ───────────────────────────────────────
                    thread_id = str(uuid.uuid4())
                    config = {"configurable": {"thread_id": thread_id}}
                    state = {
                        "user_query": user_input,
                        "query": user_input,
                        "messages": st.session_state.graph_messages,
                        "last_company_discussed": st.session_state.last_company,
                        "attempts": 0,
                        "iteration_count": 0,
                    }
                    result = graph.invoke(state, config)
            except Exception as exc:
                st.error(f"⚠️ An error occurred: {exc}")
                st.stop()

        # ── Check for interrupt ─────────────────────────────────────────
        snapshot = graph.get_state(config)

        if snapshot.next:
            # Graph is paused — display the clarification question
            question = _extract_interrupt_question(snapshot) or "Could you clarify?"
            response_text = f"🤔 {question}"
            st.markdown(response_text)

            st.session_state.messages.append({"role": "assistant", "content": response_text})
            st.session_state.graph_messages.append({"role": "assistant", "content": question})
            st.session_state.interrupted_thread_id = config["configurable"]["thread_id"]
            st.rerun()

        # ── Final answer ────────────────────────────────────────────────
        answer = result.get("final_answer") or result.get("final_report") or ""
        sources = result.get("sources") or []

        if answer:
            st.markdown(answer)
            _render_sources(sources)
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })
            st.session_state.graph_messages.append({"role": "assistant", "content": answer})
        else:
            fallback = "I wasn't able to produce a report. Please try rephrasing."
            st.warning(fallback)
            st.session_state.messages.append({"role": "assistant", "content": fallback})

        # ── Update context ──────────────────────────────────────────────
        if result.get("last_company_discussed"):
            st.session_state.last_company = result["last_company_discussed"]
        elif result.get("company_name"):
            st.session_state.last_company = result["company_name"]

        st.session_state.interrupted_thread_id = None
        st.rerun()
