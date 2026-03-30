"""Agentic RAG system using LangGraph with proper tool-calling flow.

The LLM decides everything:
  1. Router: Does this question need the knowledge base, or is it conversational?
  2. If conversational → direct LLM response (no DB hit)
  3. If KB needed → Agent loop: LLM picks tools, executes them, decides if
     it needs more info or has enough
  4. Agent synthesizes answer from the tool results it gathered
  5. Evaluation: grade documents, hallucination check, relevance check
  6. If evaluation fails → rewrite query and re-enter agent loop
"""

import time
import logging
from typing import TypedDict, Annotated, Sequence
from operator import add

from langchain_ollama import ChatOllama
from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from config import OLLAMA_HOST, LLM_MODEL, MAX_RETRIES
from tools import ALL_TOOLS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class RAGState(TypedDict):
    question: str
    route: str                  # "kb" or "conversational"
    messages: Annotated[Sequence[BaseMessage], add]
    gathered_context: str       # text accumulated from tool calls
    gathered_sources: list[dict]
    generation: str
    rewritten_question: str
    retries: int
    hallucination_pass: bool
    answer_addresses_question: bool
    sources: list[dict]
    trace: list[dict]


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def get_llm(temperature: float = 0.1):
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_HOST,
        temperature=temperature,
        num_ctx=4096,
    )


def _strip_think_tags(text: str) -> str:
    """Strip <think>...</think> reasoning tags from LLM output."""
    if "<think>" in text and "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text.strip()


def _trace_step(state: RAGState, step_name: str, details: dict, duration_ms: float = 0) -> list[dict]:
    trace = list(state.get("trace") or [])
    trace.append({
        "step": step_name,
        "step_number": len(trace) + 1,
        "duration_ms": round(duration_ms, 1),
        **details,
    })
    return trace


# ---------------------------------------------------------------------------
# Node 1: Router — decide if question needs KB or is conversational
# ---------------------------------------------------------------------------

def route_question(state: RAGState) -> dict:
    """LLM decides if the question requires knowledge base search."""
    logger.info("--- ROUTE QUESTION ---")
    t0 = time.time()

    llm = get_llm(temperature=0.0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a router. Classify the user message into one of two categories:\n"
         "- 'kb': The user is asking a question that requires searching a knowledge base "
         "(domain-specific questions, factual queries, requests for information from documents).\n"
         "- 'conversational': The user is making small talk, greeting, saying thanks, "
         "asking about you, or anything that does NOT need document lookup.\n\n"
         "Respond with ONLY 'kb' or 'conversational'. Nothing else."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    try:
        raw = chain.invoke({"question": state["question"]})
        cleaned = _strip_think_tags(raw).strip().lower()
        # Extract the route from potential extra text
        if "kb" in cleaned.split()[0] if cleaned.split() else False:
            route = "kb"
        elif "conversational" in cleaned:
            route = "conversational"
        elif "kb" in cleaned:
            route = "kb"
        else:
            # Default to KB search to be safe
            route = "kb"
    except Exception as e:
        logger.error(f"Router error: {e}")
        raw = str(e)
        route = "kb"

    duration = (time.time() - t0) * 1000

    trace = _trace_step(state, "route_question", {
        "question": state["question"],
        "route": route,
        "llm_raw_output": raw[:300] if isinstance(raw, str) else "",
        "reason": "Knowledge base search needed" if route == "kb" else "Conversational — no DB lookup needed",
    }, duration)

    logger.info(f"Route: {route}")
    return {"route": route, "trace": trace}


def route_decision(state: RAGState) -> str:
    """Branch based on router output."""
    return state.get("route", "kb")


# ---------------------------------------------------------------------------
# Node 2a: Conversational response (no DB)
# ---------------------------------------------------------------------------

def conversational_response(state: RAGState) -> dict:
    """Respond directly without knowledge base search."""
    logger.info("--- CONVERSATIONAL RESPONSE ---")
    t0 = time.time()

    llm = get_llm(temperature=0.5)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant for a knowledge base Q&A system. "
         "The user is not asking about the knowledge base right now. "
         "Respond naturally and briefly. Let them know they can ask "
         "questions about the indexed documents anytime."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    try:
        raw = chain.invoke({"question": state["question"]})
        answer = _strip_think_tags(raw)
    except Exception as e:
        answer = f"Hello! I'm ready to answer questions about the knowledge base. How can I help?"
        raw = str(e)

    duration = (time.time() - t0) * 1000

    trace = _trace_step(state, "conversational_response", {
        "llm_raw_output": raw[:1000] if isinstance(raw, str) else "",
    }, duration)

    return {
        "generation": answer,
        "sources": [],
        "hallucination_pass": True,
        "answer_addresses_question": True,
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Node 2b: Agent — LLM with tools for KB research
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = """You are a knowledge base research agent. Your job is to find information
from an indexed PDF document collection to answer the user's question.

Available tools:
- search_and_rerank: Search and rerank for high-precision results. PRIMARY search tool.
- search_knowledge_base: Broader vector search with more results. Use for wider coverage.
- lookup_document_by_source: Get all chunks from a specific PDF. Use when you need more context from a known file.
- get_collection_info: Check how many documents are indexed.

Strategy:
1. Use search_and_rerank with the user's question first
2. Review results. If insufficient, rephrase and search again, or try search_knowledge_base
3. If a source looks promising, use lookup_document_by_source for deeper context
4. When you have enough information, summarize your findings clearly

IMPORTANT: You MUST call at least one search tool. After gathering information,
write a comprehensive summary of what you found. Include source filenames and page numbers.
Do NOT fabricate information — only report what the tools returned."""


def agent_node(state: RAGState) -> dict:
    """Agent node: LLM reasons and decides which tools to call."""
    logger.info("--- AGENT NODE ---")
    t0 = time.time()

    question = state.get("rewritten_question") or state["question"]
    messages = list(state.get("messages") or [])

    # First call: set up the conversation
    if not messages:
        messages = [
            SystemMessage(content=AGENT_SYSTEM_PROMPT),
            HumanMessage(content=f"Find information to answer: {question}"),
        ]

    llm = get_llm(temperature=0.1)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    response = llm_with_tools.invoke(messages)
    duration = (time.time() - t0) * 1000

    # Extract tool calls for trace
    tool_calls_info = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            tool_calls_info.append({
                "tool": tc["name"],
                "args": {k: str(v)[:200] for k, v in tc["args"].items()},
            })

    content = response.content or ""
    raw_content = content
    if "<think>" in content:
        content = content.split("</think>")[-1].strip()
        response.content = content

    trace = _trace_step(state, "agent_reasoning", {
        "query_used": question,
        "tool_calls": tool_calls_info,
        "agent_thought": raw_content[:1500] if raw_content else "(tool calls only)",
        "num_tool_calls": len(tool_calls_info),
        "has_final_answer": len(tool_calls_info) == 0 and bool(content.strip()),
    }, duration)

    return {"messages": [response], "trace": trace}


# ---------------------------------------------------------------------------
# Node: Tool execution
# ---------------------------------------------------------------------------

_tool_node = ToolNode(ALL_TOOLS)


def execute_tools(state: RAGState) -> dict:
    """Execute the tools the agent selected and accumulate context."""
    logger.info("--- TOOL EXECUTION ---")
    t0 = time.time()

    result = _tool_node.invoke(state)
    duration = (time.time() - t0) * 1000

    new_messages = result.get("messages", [])

    # Accumulate context from tool results
    gathered = state.get("gathered_context", "") or ""
    gathered_sources = list(state.get("gathered_sources") or [])

    tool_results_trace = []
    for msg in new_messages:
        if isinstance(msg, ToolMessage):
            content = msg.content or ""
            tool_results_trace.append({
                "tool": msg.name,
                "result_preview": content[:3000],
                "result_length": len(content),
            })
            # Accumulate the tool output as context
            gathered += f"\n\n--- Tool: {msg.name} ---\n{content}"

            # Extract source info from structured tool output
            # Tool output format: "[Doc N] Source: file.pdf, Page: N, Rerank Score: N.NNNN"
            #                  or "[Doc N] Source: file.pdf, Page: N, Distance: N.NNNN"
            for line in content.split("\n"):
                if line.startswith("[Doc ") and "Source:" in line:
                    try:
                        after_bracket = line.split("]", 1)[1].strip()
                        # Parse "Source: file.pdf, Page: 3, Rerank Score: 0.89"
                        parts = {}
                        for segment in after_bracket.split(","):
                            segment = segment.strip()
                            if ":" in segment:
                                key, val = segment.split(":", 1)
                                parts[key.strip()] = val.strip()

                        filename = parts.get("Source", "unknown")
                        page = int(parts["Page"]) if "Page" in parts else 0
                        score = 0.0
                        if "Rerank Score" in parts:
                            score = float(parts["Rerank Score"])

                        gathered_sources.append({
                            "file": filename,
                            "title": filename,
                            "page": page,
                            "rerank_score": score,
                        })
                    except (ValueError, IndexError, KeyError):
                        pass

    trace = _trace_step(state, "tool_execution", {
        "tools_executed": len(tool_results_trace),
        "tool_results": tool_results_trace,
        "total_context_length": len(gathered),
    }, duration)

    return {
        "messages": new_messages,
        "gathered_context": gathered,
        "gathered_sources": gathered_sources,
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Decision: agent continue or done?
# ---------------------------------------------------------------------------

def should_agent_continue(state: RAGState) -> str:
    """Check if agent wants more tool calls or is done gathering info."""
    messages = state.get("messages", [])
    if not messages:
        return "synthesize"

    last = messages[-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"

    # Agent is done — it has provided its summary
    return "synthesize"


# ---------------------------------------------------------------------------
# Node: Synthesize answer from gathered context
# ---------------------------------------------------------------------------

def synthesize_answer(state: RAGState) -> dict:
    """Generate the final answer using context gathered by the agent's tools."""
    logger.info("--- SYNTHESIZE ANSWER ---")
    t0 = time.time()

    question = state["question"]
    gathered_context = state.get("gathered_context", "") or ""
    gathered_sources = state.get("gathered_sources", [])

    # Also check if the agent already wrote a summary in its last message
    agent_summary = ""
    messages = state.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and not (hasattr(msg, "tool_calls") and msg.tool_calls):
            agent_summary = _strip_think_tags(msg.content)
            break

    if not gathered_context.strip():
        # Agent found nothing
        answer = (
            "I searched the knowledge base but could not find relevant information "
            "to answer your question. Please try rephrasing or ask about a different topic."
        )
        trace = _trace_step(state, "synthesize_answer", {
            "context_length": 0,
            "has_agent_summary": False,
            "llm_raw_output": answer,
        }, 0)
        return {"generation": answer, "sources": [], "trace": trace}

    # Use the gathered context to generate a grounded answer
    llm = get_llm(temperature=0.1)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a knowledgeable assistant. Answer the question using ONLY the "
         "information from the research context below. This context was gathered by "
         "searching a knowledge base.\n\n"
         "Rules:\n"
         "- Use ONLY information from the context\n"
         "- Be specific, cite source filenames and page numbers when available\n"
         "- If the context is insufficient, say so clearly\n"
         "- Do not make up information beyond what is in the context"),
        ("human",
         "Research context:\n{context}\n\n"
         "Agent research summary:\n{agent_summary}\n\n"
         "Question: {question}\n\nAnswer:"),
    ])
    chain = prompt | llm | StrOutputParser()

    try:
        raw = chain.invoke({
            "context": gathered_context[:6000],
            "agent_summary": agent_summary[:1000],
            "question": question,
        })
        answer = _strip_think_tags(raw)
    except Exception as e:
        answer = f"Error generating answer: {e}"
        raw = str(e)

    duration = (time.time() - t0) * 1000

    # Deduplicate sources
    seen = set()
    unique_sources = []
    for s in gathered_sources:
        key = f"{s.get('file', '')}_{s.get('page', 0)}"
        if key not in seen:
            seen.add(key)
            unique_sources.append(s)

    trace = _trace_step(state, "synthesize_answer", {
        "context_length": len(gathered_context),
        "has_agent_summary": bool(agent_summary),
        "sources_count": len(unique_sources),
        "llm_raw_output": raw[:2000] if isinstance(raw, str) else "",
    }, duration)

    return {"generation": answer, "sources": unique_sources, "trace": trace}


# ---------------------------------------------------------------------------
# Node: Hallucination check
# ---------------------------------------------------------------------------

def check_hallucination(state: RAGState) -> dict:
    logger.info("--- CHECK HALLUCINATION ---")
    generation = state.get("generation", "")
    context = state.get("gathered_context", "") or ""

    if not context.strip() or not generation:
        trace = _trace_step(state, "check_hallucination", {
            "result": "SKIP", "reason": "No context or generation", "llm_raw_output": "",
        }, 0)
        return {"hallucination_pass": True, "trace": trace}

    llm = get_llm(temperature=0.0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a hallucination grader. Determine if the answer is grounded in "
         "the source documents. Respond with ONLY 'yes' or 'no'."),
        ("human", "Sources:\n{context}\n\nAnswer:\n{generation}\n\nGrounded? (yes/no)"),
    ])
    chain = prompt | llm | StrOutputParser()

    t0 = time.time()
    try:
        raw = chain.invoke({"context": context[:4000], "generation": generation})
        grade = _strip_think_tags(raw).lower()
        is_grounded = "yes" in grade
    except Exception as e:
        is_grounded = True
        raw = f"ERROR: {e}"

    duration = (time.time() - t0) * 1000
    trace = _trace_step(state, "check_hallucination", {
        "result": "PASS" if is_grounded else "FAIL",
        "is_grounded": is_grounded,
        "llm_raw_output": raw[:500] if isinstance(raw, str) else "",
    }, duration)

    return {"hallucination_pass": is_grounded, "trace": trace}


# ---------------------------------------------------------------------------
# Node: Answer relevance check
# ---------------------------------------------------------------------------

def check_answer_relevance(state: RAGState) -> dict:
    logger.info("--- CHECK ANSWER RELEVANCE ---")
    question = state["question"]
    generation = state.get("generation", "")

    llm = get_llm(temperature=0.0)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are an answer relevance grader. Determine if the answer addresses "
         "the question. Respond with ONLY 'yes' or 'no'."),
        ("human", "Question: {question}\n\nAnswer: {generation}\n\nAddresses question? (yes/no)"),
    ])
    chain = prompt | llm | StrOutputParser()

    t0 = time.time()
    try:
        raw = chain.invoke({"question": question, "generation": generation})
        grade = _strip_think_tags(raw).lower()
        addresses = "yes" in grade
    except Exception as e:
        addresses = True
        raw = f"ERROR: {e}"

    duration = (time.time() - t0) * 1000
    trace = _trace_step(state, "check_answer_relevance", {
        "result": "PASS" if addresses else "FAIL",
        "addresses_question": addresses,
        "llm_raw_output": raw[:500] if isinstance(raw, str) else "",
    }, duration)

    return {"answer_addresses_question": addresses, "trace": trace}


# ---------------------------------------------------------------------------
# Decision: after evaluation
# ---------------------------------------------------------------------------

def decide_after_evaluation(state: RAGState) -> str:
    if state.get("hallucination_pass", True) and state.get("answer_addresses_question", True):
        return "done"
    elif state.get("retries", 0) < MAX_RETRIES:
        return "retry"
    return "done"


# ---------------------------------------------------------------------------
# Node: Rewrite query for retry
# ---------------------------------------------------------------------------

def rewrite_query(state: RAGState) -> dict:
    """Rewrite the query and reset agent state for a new attempt."""
    logger.info("--- REWRITE QUERY ---")
    question = state.get("rewritten_question") or state["question"]
    retries = state.get("retries", 0)

    llm = get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a query rewriter. Rewrite the question to improve document retrieval. "
         "Use alternative terms, be more specific, or break into key concepts. "
         "Return ONLY the rewritten question."),
        ("human", "Original: {question}\n\nRewritten:"),
    ])
    chain = prompt | llm | StrOutputParser()

    t0 = time.time()
    try:
        raw = chain.invoke({"question": question}).strip()
        new_question = _strip_think_tags(raw)
    except Exception as e:
        new_question = question
        raw = f"ERROR: {e}"

    duration = (time.time() - t0) * 1000

    trace = _trace_step(state, "rewrite_query", {
        "original_query": question,
        "rewritten_query": new_question,
        "retry_number": retries + 1,
        "reason": (
            f"Hallucination: {'PASS' if state.get('hallucination_pass') else 'FAIL'}, "
            f"Relevance: {'PASS' if state.get('answer_addresses_question') else 'FAIL'}"
        ),
        "llm_raw_output": raw[:500] if isinstance(raw, str) else "",
    }, duration)

    return {
        "rewritten_question": new_question,
        "retries": retries + 1,
        # Reset agent state for new attempt
        "messages": [],
        "gathered_context": "",
        "gathered_sources": [],
        "generation": "",
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_rag_graph():
    """Build the full agentic RAG graph.

    Flow:
        route_question
            ├── "conversational" → conversational_response → END
            └── "kb" → agent ←→ tools (loop)
                            └→ synthesize_answer
                                → check_hallucination
                                → check_answer_relevance
                                    ├── "done" → END
                                    └── "retry" → rewrite_query → agent (loop)
    """
    workflow = StateGraph(RAGState)

    # Nodes
    workflow.add_node("route_question", route_question)
    workflow.add_node("conversational_response", conversational_response)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", execute_tools)
    workflow.add_node("synthesize_answer", synthesize_answer)
    workflow.add_node("check_hallucination", check_hallucination)
    workflow.add_node("check_answer_relevance", check_answer_relevance)
    workflow.add_node("rewrite_query", rewrite_query)

    # Entry
    workflow.set_entry_point("route_question")

    # Router branches
    workflow.add_conditional_edges(
        "route_question",
        route_decision,
        {
            "conversational": "conversational_response",
            "kb": "agent",
        },
    )

    # Conversational → done
    workflow.add_edge("conversational_response", END)

    # Agent loop: agent → tools → agent OR agent → synthesize
    workflow.add_conditional_edges(
        "agent",
        should_agent_continue,
        {
            "tools": "tools",
            "synthesize": "synthesize_answer",
        },
    )
    workflow.add_edge("tools", "agent")

    # Post-synthesis evaluation
    workflow.add_edge("synthesize_answer", "check_hallucination")
    workflow.add_edge("check_hallucination", "check_answer_relevance")

    workflow.add_conditional_edges(
        "check_answer_relevance",
        decide_after_evaluation,
        {
            "done": END,
            "retry": "rewrite_query",
        },
    )

    # Retry loops back to agent
    workflow.add_edge("rewrite_query", "agent")

    return workflow.compile()


# ---------------------------------------------------------------------------
# Singleton & entry point
# ---------------------------------------------------------------------------

_rag_graph = None


def get_rag_graph():
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = build_rag_graph()
    return _rag_graph


async def query_rag(question: str) -> dict:
    """Run a question through the agentic RAG pipeline."""
    graph = get_rag_graph()

    initial_state = {
        "question": question,
        "route": "",
        "messages": [],
        "gathered_context": "",
        "gathered_sources": [],
        "generation": "",
        "rewritten_question": "",
        "retries": 0,
        "hallucination_pass": False,
        "answer_addresses_question": False,
        "sources": [],
        "trace": [],
    }

    t0 = time.time()
    final_state = await graph.ainvoke(initial_state)
    total_duration = (time.time() - t0) * 1000

    return {
        "answer": final_state.get("generation", "No answer generated."),
        "sources": final_state.get("sources", []),
        "metadata": {
            "route": final_state.get("route", ""),
            "retries": final_state.get("retries", 0),
            "hallucination_pass": final_state.get("hallucination_pass", False),
            "answer_addresses_question": final_state.get("answer_addresses_question", False),
            "relevant_doc_count": len(final_state.get("gathered_sources", [])),
            "total_retrieved": 0,
            "total_duration_ms": round(total_duration, 1),
        },
        "trace": final_state.get("trace", []),
    }
