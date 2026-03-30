"""Streamlit frontend for the Agentic RAG system.

Layout: left column = chat, right column = full pipeline inspection panel.
"""

import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8080")

# ---------------------------------------------------------------------------
# Backend API helpers
# ---------------------------------------------------------------------------

def query_backend(question: str) -> dict | None:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/query",
            json={"question": question},
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to backend. Is the service running?")
    except requests.exceptions.Timeout:
        st.error("Request timed out.")
    except Exception as e:
        st.error(f"Error: {e}")
    return None


def trigger_ingestion(data_dir: str = "") -> dict | None:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/ingest",
            json={"data_dir": data_dir},
            timeout=3600,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Ingestion error: {e}")
    return None


def get_stats() -> dict | None:
    try:
        resp = requests.get(f"{BACKEND_URL}/stats", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def get_folders() -> dict | None:
    try:
        resp = requests.get(f"{BACKEND_URL}/folders", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Step labels for the pipeline trace
# ---------------------------------------------------------------------------

STEP_LABELS = {
    "route_question": "Router (KB or Conversational?)",
    "conversational_response": "Direct Response (No DB)",
    "agent_reasoning": "Agent Reasoning (Tool Selection)",
    "tool_execution": "Tool Execution",
    "synthesize_answer": "Synthesize Answer from Context",
    "rewrite_query": "Query Rewrite (Retry)",
    "check_hallucination": "Hallucination Check",
    "check_answer_relevance": "Answer Relevance Check",
}


# ---------------------------------------------------------------------------
# Right panel: pipeline inspection rendering
# ---------------------------------------------------------------------------

def render_inspection_panel(trace: list[dict], metadata: dict, sources: list[dict]):
    """Render the full right-side inspection panel."""

    # ---- Route badge ----
    route = metadata.get("route", "")
    if route == "conversational":
        st.info("**Route: Conversational** — No knowledge base search needed")
    elif route == "kb":
        st.success("**Route: Knowledge Base** — Agent searched documents")

    # ---- Header metrics ----
    st.markdown("##### Pipeline Overview")

    c1, c2, c3 = st.columns(3)
    total_ms = metadata.get("total_duration_ms", 0)
    c1.metric("Total Time", f"{total_ms / 1000:.1f}s")
    c2.metric("Steps", len(trace))
    c3.metric("Retries", metadata.get("retries", 0))

    c4, c5, c6 = st.columns(3)
    c4.metric("Sources Found", metadata.get("relevant_doc_count", 0))

    hall_pass = metadata.get("hallucination_pass", False)
    c5.metric("Grounded", "PASS" if hall_pass else "FAIL")

    ans_rel = metadata.get("answer_addresses_question", False)
    c6.metric("On-topic", "PASS" if ans_rel else "FAIL")

    # ---- Evaluation summary ----
    st.markdown("---")
    st.markdown("##### Evaluation Results")
    if hall_pass and ans_rel:
        st.success("Answer passed all quality checks")
    elif not hall_pass:
        st.error("FAILED: Answer may contain hallucinated content not in sources")
    elif not ans_rel:
        st.warning("FAILED: Answer may not address the original question")

    # ---- Sources ----
    if sources:
        st.markdown("---")
        st.markdown("##### Sources Used")
        for i, src in enumerate(sources):
            score = src.get("rerank_score", 0)
            st.markdown(
                f"**{i+1}.** `{src.get('file', '?')}` "
                f"p.{src.get('page', '?')} "
                f"| rerank: {score:.3f}"
            )

    # ---- Step-by-step trace ----
    st.markdown("---")
    st.markdown("##### Step-by-Step Trace")

    for step in trace:
        step_name = step.get("step", "unknown")
        step_num = step.get("step_number", "?")
        duration = step.get("duration_ms", 0)
        label = STEP_LABELS.get(step_name, step_name)

        header = f"**Step {step_num}** | {label} ({duration / 1000:.2f}s)"
        with st.expander(header, expanded=False):
            _render_step(step_name, step)


def _render_step(step_name: str, step: dict):
    """Render details for one pipeline step."""

    if step_name == "route_question":
        route = step.get("route", "?")
        question = step.get("question", "")
        st.markdown(f"**Question:** `{question}`")
        if route == "kb":
            st.success(f"**Decision: KB search** — Question requires knowledge base lookup")
        elif route == "conversational":
            st.info(f"**Decision: Conversational** — No database search needed")
        else:
            st.markdown(f"**Decision:** {route}")
        st.markdown(f"**Reason:** {step.get('reason', '')}")
        raw = step.get("llm_raw_output", "")
        if raw:
            st.markdown("**Router LLM output:**")
            st.code(raw, language=None)

    elif step_name == "conversational_response":
        raw = step.get("llm_raw_output", "")
        if raw:
            st.markdown("**LLM Response (no DB involved):**")
            st.code(raw, language=None)

    elif step_name == "synthesize_answer":
        ctx_len = step.get("context_length", 0)
        has_summary = step.get("has_agent_summary", False)
        src_count = step.get("sources_count", 0)
        st.markdown(
            f"**Context gathered:** {ctx_len:,} chars | "
            f"**Agent summary:** {'Yes' if has_summary else 'No'} | "
            f"**Sources:** {src_count}"
        )
        raw = step.get("llm_raw_output", "")
        if raw:
            if "<think>" in raw and "</think>" in raw:
                think_start = raw.index("<think>") + len("<think>")
                think_end = raw.index("</think>")
                thinking = raw[think_start:think_end].strip()
                answer = raw[think_end + len("</think>"):].strip()
                st.markdown("**LLM Thinking:**")
                st.code(thinking, language=None)
                st.markdown("**Synthesized Answer:**")
                st.code(answer, language=None)
            else:
                st.markdown("**LLM Output:**")
                st.code(raw, language=None)

    elif step_name == "agent_reasoning":
        st.markdown(f"**Query:** `{step.get('query_used', '')}`")

        has_final = step.get("has_final_answer", False)
        tool_calls = step.get("tool_calls", [])
        if tool_calls:
            st.markdown(f"**Agent selected {len(tool_calls)} tool(s):**")
            for tc in tool_calls:
                args_str = ", ".join(f"{k}={v}" for k, v in tc.get("args", {}).items())
                st.code(f"{tc.get('tool', '?')}({args_str})", language=None)
        elif has_final:
            st.success("Agent finished gathering info — ready to synthesize answer")
        else:
            st.info("Agent returned no tool calls and no summary")

        thought = step.get("agent_thought", "")
        if thought and thought != "(tool calls only)":
            st.markdown("**Agent Thinking Process:**")
            st.code(thought, language=None)

    elif step_name == "tool_execution":
        results = step.get("tool_results", [])
        st.markdown(f"**Tools executed:** {len(results)}")
        for tr in results:
            tool_name = tr.get("tool", "?")
            length = tr.get("result_length", 0)
            st.markdown(f"**`{tool_name}`** returned {length:,} chars")
            with st.container():
                st.code(tr.get("result_preview", ""), language=None)

    elif step_name == "rewrite_query":
        st.markdown(f"**Retry:** #{step.get('retry_number', '?')}")
        st.markdown(f"**Reason:** {step.get('reason', '')}")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original query:**")
            st.code(step.get("original_query", ""), language=None)
        with col2:
            st.markdown("**Rewritten query:**")
            st.code(step.get("rewritten_query", ""), language=None)

        raw = step.get("llm_raw_output", "")
        if raw:
            st.markdown("**LLM Full Output:**")
            st.code(raw, language=None)

    elif step_name == "check_hallucination":
        result = step.get("result", "?")
        if result == "PASS":
            st.success("PASS — Answer is grounded in source documents")
        elif result == "FAIL":
            st.error("FAIL — Answer contains claims not found in sources")
        else:
            st.info(f"Result: {result}")

        raw = step.get("llm_raw_output", "")
        if raw:
            st.markdown("**Grader Output:**")
            st.code(raw, language=None)

    elif step_name == "check_answer_relevance":
        result = step.get("result", "?")
        if result == "PASS":
            st.success("PASS — Answer addresses the question")
        elif result == "FAIL":
            st.error("FAIL — Answer does not address the question")
        else:
            st.info(f"Result: {result}")

        raw = step.get("llm_raw_output", "")
        if raw:
            st.markdown("**Grader Output:**")
            st.code(raw, language=None)

    else:
        st.json(step)


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Knowledge Base Q&A",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS
st.markdown("""
<style>
    /* Hide the default Streamlit top header bar completely */
    header[data-testid="stHeader"] {
        display: none !important;
    }
    /* Remove excess top padding now that header is gone */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
    }
    /* Also remove the top decoration/toolbar gap */
    [data-testid="stToolbar"] {
        display: none !important;
    }
    [data-testid="stDecoration"] {
        display: none !important;
    }
    /* Expander styling */
    [data-testid="stExpander"] {
        border: 1px solid #333;
        border-radius: 8px;
        margin-bottom: 4px;
    }
    /* Thinner progress bars */
    .stProgress > div > div { height: 6px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar (settings & ingestion)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Settings")
    st.markdown("---")

    st.subheader("Collection")
    stats = get_stats()
    if stats and not stats.get("error"):
        st.metric("Chunks Indexed", stats.get("document_count", 0))
    else:
        st.warning("No collection. Ingest documents first.")

    st.markdown("---")

    st.subheader("Ingest Documents")

    folders_data = get_folders()
    folder_options = {}
    default_index = 0

    if folders_data and folders_data.get("folders"):
        for i, f in enumerate(folders_data["folders"]):
            label = f"{f['name']}  ({f['pdf_count']} PDFs)"
            folder_options[label] = f["path"]
            if f.get("is_default"):
                default_index = i

    if folder_options:
        selected_label = st.selectbox(
            "Folder",
            options=list(folder_options.keys()),
            index=default_index,
        )
        selected_path = folder_options[selected_label]
    else:
        selected_path = ""
        st.info("No PDF folders found")

    use_custom = st.toggle("Custom path", value=False)
    if use_custom:
        selected_path = st.text_input("Path", value=selected_path).strip()

    if st.button("Ingest PDFs", type="primary", use_container_width=True):
        if selected_path:
            with st.spinner(f"Ingesting..."):
                result = trigger_ingestion(selected_path)
                if result:
                    st.success(
                        f"{result.get('total_chunks', 0)} chunks from "
                        f"{result.get('total_files', 0)} files"
                    )
                    st.rerun()
        else:
            st.error("No folder selected")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None

# ---------------------------------------------------------------------------
# Main layout: title + two columns
# ---------------------------------------------------------------------------

st.markdown("## Knowledge Base Q&A")

left_col, right_col = st.columns([1, 1], gap="large")

# ===== LEFT COLUMN: Chat =====
with left_col:
    st.markdown("#### Chat")

    # Chat history
    chat_container = st.container(height=550)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # Show sources inline under answer
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("Sources", expanded=False):
                        for src in msg["sources"]:
                            score = src.get("rerank_score", 0)
                            st.caption(
                                f"{src.get('file', '?')} (p.{src.get('page', '?')}) "
                                f"| rerank: {score:.3f}"
                            )

    # Input
    if question := st.chat_input("Ask about the knowledge base..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})

        # Query backend
        with st.spinner("Agent is working..."):
            result = query_backend(question)

        if result:
            answer = result["answer"]
            sources = result.get("sources", [])
            metadata = result.get("metadata", {})
            trace = result.get("trace", [])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "metadata": metadata,
                "trace": trace,
            })
            st.session_state.current_result = result
        else:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "Sorry, could not get a response.",
                "sources": [],
                "metadata": {},
                "trace": [],
            })
            st.session_state.current_result = None

        st.rerun()


# ===== RIGHT COLUMN: Inspection Panel =====
with right_col:
    st.markdown("#### Pipeline Inspection")

    # Find the latest assistant message with trace data
    current = st.session_state.current_result
    if not current:
        # Fall back to last assistant message in history
        for msg in reversed(st.session_state.messages):
            if msg["role"] == "assistant" and msg.get("trace"):
                current = {
                    "trace": msg["trace"],
                    "metadata": msg.get("metadata", {}),
                    "sources": msg.get("sources", []),
                }
                break

    if current and current.get("trace"):
        render_inspection_panel(
            current["trace"],
            current.get("metadata", {}),
            current.get("sources", []),
        )
    else:
        st.markdown("---")
        st.info(
            "Ask a question to see the full pipeline trace here.\n\n"
            "This panel shows every step the agent takes:\n"
            "- **Router** — does the question need KB search?\n"
            "- **Agent reasoning** — which tools to call & why\n"
            "- **Tool execution** — search/rerank/lookup results\n"
            "- **Answer synthesis** — LLM thinking process\n"
            "- **Hallucination check** — is answer grounded?\n"
            "- **Relevance check** — does it address the question?\n"
            "- **Query rewrite** — if checks fail, retry"
        )

        st.markdown("---")
        st.markdown(
            """
**Agentic flow:**
```
Router (LLM classifies question)
  |
  +-- Conversational --> Direct response (no DB)
  |
  +-- KB needed --> Agent loop:
        |   Agent selects tools
        |   Tools execute (search, rerank, lookup)
        |   Agent reviews results
        |   (loop until enough info)
        |
        +-> Synthesize answer from gathered context
        +-> Hallucination check
        +-> Answer relevance check
              |
              +-- PASS --> Return answer
              +-- FAIL --> Rewrite query --> Agent loop
```
"""
        )
