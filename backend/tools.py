"""LangChain tools for the agentic RAG system.

These tools are what the LLM agent can invoke during reasoning.
The agent decides WHICH tools to call and in what order based on the query.
"""

import logging
from langchain_core.tools import tool

from config import TOP_K_RETRIEVAL, TOP_K_RERANK
from retriever import ChromaRetriever
from reranker import rerank_documents

logger = logging.getLogger(__name__)


@tool
def search_knowledge_base(query: str) -> str:
    """Search the knowledge base for documents relevant to a query.

    Use this tool to find information in the indexed PDF documents.
    Returns the top matching document chunks with their source info.

    Args:
        query: The search query to find relevant documents.
    """
    logger.info(f"[Tool] search_knowledge_base: {query[:100]}")
    retriever = ChromaRetriever()
    documents = retriever.retrieve(query, top_k=TOP_K_RETRIEVAL)

    if not documents:
        return "No documents found for this query."

    results = []
    for i, doc in enumerate(documents):
        source = doc["metadata"].get("source", "unknown")
        page = doc["metadata"].get("page_number", "?")
        dist = doc.get("distance", 0)
        results.append(
            f"[Doc {i+1}] Source: {source}, Page: {page}, Distance: {dist:.4f}\n"
            f"{doc['text'][:500]}"
        )

    return "\n\n---\n\n".join(results)


@tool
def search_and_rerank(query: str) -> str:
    """Search the knowledge base and rerank results for higher precision.

    Use this when you need the most relevant documents. First retrieves
    candidates via vector search, then reranks with a cross-encoder model
    for better accuracy.

    Args:
        query: The search query to find and rerank relevant documents.
    """
    logger.info(f"[Tool] search_and_rerank: {query[:100]}")
    retriever = ChromaRetriever()
    documents = retriever.retrieve(query, top_k=TOP_K_RETRIEVAL)

    if not documents:
        return "No documents found for this query."

    reranked = rerank_documents(query, documents, top_k=TOP_K_RERANK)

    results = []
    for i, doc in enumerate(reranked):
        source = doc["metadata"].get("source", "unknown")
        page = doc["metadata"].get("page_number", "?")
        score = doc.get("rerank_score", 0)
        results.append(
            f"[Doc {i+1}] Source: {source}, Page: {page}, Rerank Score: {score:.4f}\n"
            f"{doc['text'][:800]}"
        )

    return "\n\n---\n\n".join(results)


@tool
def lookup_document_by_source(filename: str) -> str:
    """Look up all chunks from a specific source document by filename.

    Use this when you need more context from a document you already
    found relevant, or when the user asks about a specific file.

    Args:
        filename: The PDF filename to look up (e.g., "report.pdf").
    """
    logger.info(f"[Tool] lookup_document_by_source: {filename}")
    retriever = ChromaRetriever()

    try:
        results = retriever.collection.get(
            where={"source": filename},
            include=["documents", "metadatas"],
            limit=20,
        )
    except Exception as e:
        return f"Error looking up document: {e}"

    if not results["documents"]:
        return f"No chunks found for source: {filename}"

    # Sort by page number
    chunks = list(zip(results["documents"], results["metadatas"]))
    chunks.sort(key=lambda x: x[1].get("page_number", 0))

    output = [f"Found {len(chunks)} chunks from {filename}:\n"]
    for doc_text, meta in chunks:
        page = meta.get("page_number", "?")
        output.append(f"--- Page {page} ---\n{doc_text[:400]}")

    return "\n\n".join(output)


@tool
def get_collection_info() -> str:
    """Get statistics about the indexed knowledge base.

    Use this to check how many documents are indexed, or to verify
    the knowledge base is available before searching.
    """
    logger.info("[Tool] get_collection_info")
    retriever = ChromaRetriever()
    stats = retriever.get_collection_stats()

    if stats.get("error"):
        return f"Collection error: {stats['error']}"

    return (
        f"Collection: {stats['collection']}\n"
        f"Total indexed chunks: {stats['document_count']}"
    )


# All tools available to the agent
ALL_TOOLS = [
    search_knowledge_base,
    search_and_rerank,
    lookup_document_by_source,
    get_collection_info,
]
