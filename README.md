# 🔍 Business Research Assistant

A multi-agent business research assistant powered by **LangGraph**, **Gemini**, **Groq**, and **Tavily Search**. Ask any business question about a company and receive a comprehensive, source-backed research report — all through a conversational interface.

---

## Architecture Overview

The system is built as a **LangGraph state graph** with four specialised agents that collaborate through a shared state. Each agent reads from and writes to a `ResearchState` TypedDict, and LangGraph handles the routing between them based on conditional logic.

```
User Query → Clarity → Research → Validator → Synthesis → Report
                ↑                      ↓
                └──── Retry Loop ──────┘
```

### Tech Stack

| Layer        | Technology                                |
| ------------ | ----------------------------------------- |
| Orchestration | LangGraph (StateGraph)                   |
| Primary LLM | Google Gemini (`gemini-2.0-flash`)         |
| Fallback LLM | Groq (`llama-3.3-70b-versatile`)         |
| Web Search   | Tavily Search API                         |
| Frontend     | Streamlit (chat UI) / CLI                 |
| Language     | Python 3.11+                              |

---

## Agents

### 🧠 Clarity Agent (`agents/clarity.py`)

Evaluates whether the user's query is specific enough to research. Extracts the target company name and handles follow-up resolution.

- **Clear query** → extracts `company_name`, sets `clarity_status = "clear"`
- **Follow-up** (e.g. *"What about their competitors?"*) → resolves via `last_company_discussed`
- **Vague query** → generates a `clarification_question`, sets `clarity_status = "needs_clarification"`

### 🔎 Research Agent (`agents/research.py`)

Searches for company data across multiple dimensions using Tavily:

1. Recent business news / developments
2. Financial performance
3. Competitors / market position
4. General query context

Computes a **confidence score** (0–10) based on source count, content relevance, and finding depth.

### ✅ Validator Agent (`agents/validator.py`)

Deterministic quality gate — no LLM call required. Checks three thresholds:

| Check              | Threshold                       |
| ------------------ | ------------------------------- |
| Findings exist     | Non-empty text                  |
| Source count        | ≥ 3 unique sources              |
| Confidence score   | ≥ 6.0 / 10                     |

If insufficient and retry budget remains, sends actionable feedback to the Research Agent.

### 📝 Synthesis Agent (`agents/synthesis.py`)

Produces the final user-facing report using the LLM. Structures output as:

- Company Overview
- Key Findings
- Recent Developments
- Financial / Business Insights
- Competitors / Market Position
- Confidence Assessment
- Sources

Includes smart **truncation** (4,000 chars, sentence-boundary aware) to stay within token limits.

---

## Workflow
![alt text](architecture.png)


---

## State Management

All agents communicate through a shared `ResearchState` TypedDict defined in `state.py`. Key fields:

| Field                    | Type                                         | Purpose                                |
| ------------------------ | -------------------------------------------- | -------------------------------------- |
| `messages`               | `Annotated[List[BaseMessage], add_messages]`  | Conversation history (LangGraph reducer) |
| `user_query`             | `Optional[str]`                               | Raw user input                         |
| `company_name`           | `Optional[str]`                               | Extracted company name                 |
| `last_company_discussed` | `Optional[str]`                               | Context for follow-up questions        |
| `clarity_status`         | `Literal["clear", "needs_clarification"]`     | Clarity agent verdict                  |
| `research_findings`      | `Optional[List[Dict]]`                        | Aggregated search results              |
| `sources`                | `Optional[List[str]]`                         | Deduplicated source URLs               |
| `confidence_score`       | `Optional[float]`                             | Research quality score (0–10)          |
| `validation_result`      | `Literal["sufficient", "insufficient"]`       | Validator verdict                      |
| `validation_feedback`    | `Optional[str]`                               | What's missing (for retry)             |
| `attempts`               | `Optional[int]`                               | Research-validate loop counter         |
| `final_answer`           | `Optional[str]`                               | Synthesised report                     |

Nodes return **partial dicts** — LangGraph merges each update into the running state.

---

## Conditional Routing

Three routing functions in `graph.py` control the workflow:

| Function                  | Logic                                                                                              |
| ------------------------- | -------------------------------------------------------------------------------------------------- |
| `route_after_clarity`     | `clarity_status == "clear"` → research · otherwise → `clarification_interrupt` (pauses graph)       |
| `route_after_research`    | `confidence_score >= 6` → synthesis (skip validator) · otherwise → validator                         |
| `route_after_validation`  | `"sufficient"` → synthesis · `"insufficient"` + attempts < 3 → research · budget exhausted → synthesis |

---

## Human-in-the-Loop (LangGraph Interrupt)

This project uses LangGraph's **native `interrupt()` / `Command(resume=...)` mechanism** for human-in-the-loop clarification — not a simple END-and-restart pattern.

When the Clarity Agent determines a query is too vague:

1. The graph routes to the `clarification_interrupt` node
2. That node calls `interrupt(question)` which **pauses graph execution**
3. The caller (CLI / Streamlit) detects the pause via `graph.get_state(config).next`
4. The clarification question is extracted from `snapshot.tasks[].interrupts[].value`
5. The user's answer is sent back with `graph.invoke(Command(resume=answer), config)`
6. The `interrupt()` call **returns the user's answer**, the node updates the state
7. The graph **automatically continues** to the Research Agent (via a static edge)

The graph requires a **checkpointer** (`MemorySaver`) and a `thread_id` in the config to support pause/resume across calls.

---

## Multi-Turn Conversation Support

The assistant maintains context across turns:

- **`last_company_discussed`** is preserved, so follow-ups like *"What about their competitors?"* or *"Tell me more about the CEO"* resolve correctly
- **`messages`** history is passed to each graph invocation for conversational context
- The Clarity Agent detects follow-up signals (pronouns, references) and resolves them against the last company

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example and fill in your keys:

```bash
cp .env.example .env
```

### Environment Variables

| Variable                 | Required | Default                     | Description                          |
| ------------------------ | -------- | --------------------------- | ------------------------------------ |
| `GEMINI_API_KEY`         | ✅*      | —                           | Google Gemini API key (primary LLM)  |
| `GROQ_API_KEY`           | ✅*      | —                           | Groq API key (fallback LLM)         |
| `TAVILY_API_KEY`         | ✅       | —                           | Tavily search API key               |
| `GEMINI_MODEL`           | ❌       | `gemini-2.0-flash`          | Gemini model name                   |
| `GROQ_MODEL`             | ❌       | `llama-3.3-70b-versatile`   | Groq model name                     |
| `LLM_TEMPERATURE`        | ❌       | `0.2`                       | LLM sampling temperature            |
| `MAX_SEARCH_RESULTS`     | ❌       | `3`                         | Results per Tavily search query      |
| `MAX_RESEARCH_ITERATIONS`| ❌       | `3`                         | Max research-validate retry loops    |
| `MAX_RETRIES`            | ❌       | `2`                         | LLM retry count on transient errors  |

> *At least one of `GEMINI_API_KEY` or `GROQ_API_KEY` is required. If both are provided, Gemini is used as primary with Groq as automatic fallback.

---

## Running

### CLI Mode

```bash
python app.py
```

```
🔍 Business Research Assistant
   Ask any business research question. Type 'exit' to quit.

You: Tell me about Tesla
```

### Streamlit UI

```bash
streamlit run streamlit_app.py
```

Opens a chat-style web interface at `http://localhost:8501`.

---

## Example Queries

| Query                                         | What happens                                            |
| --------------------------------------------- | ------------------------------------------------------- |
| *"Tell me about Apple"*                        | Full research report with news, financials, competitors |
| *"What about their competitors?"*              | Follow-up — resolves "their" to the last company        |
| *"Tell me about the company"*                  | Clarification asked — "Which company?"                  |
| *"How is Tesla performing financially?"*        | Focused financial research on Tesla                     |
| *"Research SynapseAI and their market position"* | Targeted market analysis                              |

---

## Project Structure

```
business-research-assistant/
├── app.py                  # CLI chat interface
├── streamlit_app.py        # Streamlit web UI
├── config.py               # Environment config + LLM factory
├── state.py                # ResearchState TypedDict
├── graph.py                # LangGraph workflow definition
├── agents/
│   ├── clarity.py          # Query clarity evaluation
│   ├── research.py         # Tavily-powered research
│   ├── validator.py        # Deterministic quality gate
│   └── synthesis.py        # Final report generation
├── tools/
│   └── search.py           # Tavily search utilities
├── .env.example            # Environment variable template
└── requirements.txt        # Python dependencies
```

---

## Limitations

- **Free-tier API quotas**: Gemini and Groq free tiers have daily/per-minute rate limits. Heavy usage may trigger 429 errors (mitigated by automatic fallback and retries).
- **Token limits**: Research findings are truncated to ~4,000 characters before synthesis to stay within Groq's TPM limits. Very broad queries may lose some detail.
- **No persistent memory**: Conversation context is session-scoped. Restarting the app clears history.
- **Single-company focus**: Each query targets one company at a time. Comparative multi-company analysis is not natively supported.
- **Search quality**: Results depend on Tavily's index. Niche or private companies may have limited coverage.

---

