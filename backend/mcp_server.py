"""MCP (Model Context Protocol) server exposing RAG tools.

This makes the RAG system's capabilities available to any MCP-compatible
client (Claude Desktop, other agents, etc.) as callable tools.

Run standalone:  python mcp_server.py
Or via the FastAPI app which mounts it at startup.
"""

import logging
from mcp.server import Server
from mcp.server.stdio import run_server
from mcp.types import Tool, TextContent

from config import TOP_K_RETRIEVAL, TOP_K_RERANK
from retriever import ChromaRetriever
from reranker import rerank_documents
from ingest import ingest_all_pdfs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create MCP server
mcp = Server("rag-knowledge-base")


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

@mcp.list_tools()
async def list_tools() -> list[Tool]:
    """List all available RAG tools."""
    return [
        Tool(
            name="search_knowledge_base",
            description=(
                "Search the indexed PDF knowledge base for documents relevant to a query. "
                "Returns matching chunks with source file, page number, and relevance score."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant documents",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default 15)",
                        "default": TOP_K_RETRIEVAL,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="search_and_rerank",
            description=(
                "Search the knowledge base and rerank results using a cross-encoder model "
                "for higher precision. Use this for the most accurate retrieval."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of reranked results to return (default 6)",
                        "default": TOP_K_RERANK,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="lookup_document",
            description=(
                "Retrieve all indexed chunks from a specific source PDF file. "
                "Use when you need full context from a known document."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "The PDF filename (e.g. 'report.pdf')",
                    },
                },
                "required": ["filename"],
            },
        ),
        Tool(
            name="get_collection_stats",
            description="Get statistics about the indexed knowledge base (document count, collection name).",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="ingest_documents",
            description=(
                "Trigger ingestion of PDF documents from a specified directory into the vector database. "
                "Parses PDFs, creates semantic chunks, embeds them, and stores in ChromaDB."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data_dir": {
                        "type": "string",
                        "description": "Directory path containing PDF files to ingest. Leave empty for default.",
                        "default": "",
                    },
                },
            },
        ),
    ]


@mcp.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool calls from MCP clients."""
    logger.info(f"[MCP] Tool call: {name} with args: {arguments}")

    try:
        if name == "search_knowledge_base":
            result = _search(arguments["query"], arguments.get("top_k", TOP_K_RETRIEVAL))
        elif name == "search_and_rerank":
            result = _search_and_rerank(arguments["query"], arguments.get("top_k", TOP_K_RERANK))
        elif name == "lookup_document":
            result = _lookup_document(arguments["filename"])
        elif name == "get_collection_stats":
            result = _get_stats()
        elif name == "ingest_documents":
            result = _ingest(arguments.get("data_dir", ""))
        else:
            result = f"Unknown tool: {name}"
    except Exception as e:
        logger.error(f"[MCP] Tool error: {e}", exc_info=True)
        result = f"Error: {e}"

    return [TextContent(type="text", text=result)]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _search(query: str, top_k: int) -> str:
    retriever = ChromaRetriever()
    documents = retriever.retrieve(query, top_k=top_k)

    if not documents:
        return "No documents found."

    parts = []
    for i, doc in enumerate(documents):
        source = doc["metadata"].get("source", "unknown")
        page = doc["metadata"].get("page_number", "?")
        dist = doc.get("distance", 0)
        parts.append(
            f"[{i+1}] {source} (p.{page}) | distance: {dist:.4f}\n{doc['text'][:600]}"
        )
    return "\n\n---\n\n".join(parts)


def _search_and_rerank(query: str, top_k: int) -> str:
    retriever = ChromaRetriever()
    documents = retriever.retrieve(query, top_k=TOP_K_RETRIEVAL)

    if not documents:
        return "No documents found."

    reranked = rerank_documents(query, documents, top_k=top_k)

    parts = []
    for i, doc in enumerate(reranked):
        source = doc["metadata"].get("source", "unknown")
        page = doc["metadata"].get("page_number", "?")
        score = doc.get("rerank_score", 0)
        parts.append(
            f"[{i+1}] {source} (p.{page}) | rerank_score: {score:.4f}\n{doc['text'][:800]}"
        )
    return "\n\n---\n\n".join(parts)


def _lookup_document(filename: str) -> str:
    retriever = ChromaRetriever()
    try:
        results = retriever.collection.get(
            where={"source": filename},
            include=["documents", "metadatas"],
            limit=20,
        )
    except Exception as e:
        return f"Error: {e}"

    if not results["documents"]:
        return f"No chunks found for: {filename}"

    chunks = sorted(
        zip(results["documents"], results["metadatas"]),
        key=lambda x: x[1].get("page_number", 0),
    )

    parts = [f"Found {len(chunks)} chunks from {filename}:"]
    for text, meta in chunks:
        page = meta.get("page_number", "?")
        parts.append(f"--- Page {page} ---\n{text[:500]}")
    return "\n\n".join(parts)


def _get_stats() -> str:
    retriever = ChromaRetriever()
    stats = retriever.get_collection_stats()
    if stats.get("error"):
        return f"Error: {stats['error']}"
    return f"Collection: {stats['collection']}, Indexed chunks: {stats['document_count']}"


def _ingest(data_dir: str) -> str:
    result = ingest_all_pdfs(data_dir or None)
    return (
        f"Status: {result['status']}\n"
        f"Files processed: {result.get('total_files', 0)}\n"
        f"Chunks created: {result.get('total_chunks', 0)}\n"
        f"Failed: {result.get('failed_files', [])}"
    )


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

async def main():
    """Run MCP server over stdio."""
    logger.info("Starting MCP RAG server...")
    await run_server(mcp)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
