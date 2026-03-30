"""FastAPI backend for the Agentic RAG system."""

import os
import logging
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import BACKEND_HOST, BACKEND_PORT, RAW_DATA_DIR
from rag_graph import query_rag
from retriever import ChromaRetriever
from ingest import ingest_all_pdfs

# Root directory where all document folders live
DATA_ROOT = os.getenv("DATA_ROOT", "/app/raw_data")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG Backend starting up...")
    yield
    logger.info("RAG Backend shutting down...")


app = FastAPI(
    title="Agentic RAG System",
    description="Knowledge-base aware Q&A with self-reflection and reranking",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response models ---

class QueryRequest(BaseModel):
    question: str


class Source(BaseModel):
    file: str
    title: str
    page: int
    rerank_score: float = 0.0


class QueryMetadata(BaseModel):
    route: str = ""
    retries: int
    hallucination_pass: bool
    answer_addresses_question: bool
    relevant_doc_count: int
    total_retrieved: int
    total_duration_ms: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    metadata: QueryMetadata
    trace: list[dict[str, Any]] = []


class IngestRequest(BaseModel):
    data_dir: str = ""  # empty = use default


class IngestResponse(BaseModel):
    status: str
    data_dir: str = ""
    total_files: int = 0
    total_chunks: int = 0
    failed_files: list[str] = []


class FolderInfo(BaseModel):
    path: str
    name: str
    pdf_count: int
    is_default: bool = False


class FoldersResponse(BaseModel):
    root: str
    folders: list[FolderInfo]


class StatsResponse(BaseModel):
    collection: str
    document_count: int = 0
    error: str = ""


# --- Endpoints ---

@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/mcp-info")
async def mcp_info():
    """Info about the MCP server and available tools."""
    from mcp_server import list_tools
    tools = await list_tools()
    return {
        "server_name": "rag-knowledge-base",
        "transport": "stdio",
        "command": "python mcp_server.py",
        "tools": [{"name": t.name, "description": t.description} for t in tools],
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Ask a question to the RAG system."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    logger.info(f"Query: {request.question}")

    try:
        result = await query_rag(request.question)
        return QueryResponse(
            answer=result["answer"],
            sources=[Source(**s) for s in result["sources"]],
            metadata=QueryMetadata(**result["metadata"]),
            trace=result.get("trace", []),
        )
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/folders", response_model=FoldersResponse)
async def list_folders():
    """List available document folders under the data root."""
    root = Path(DATA_ROOT)
    folders = []

    if not root.exists():
        return FoldersResponse(root=str(root), folders=[])

    # Check root itself for PDFs
    root_pdfs = list(root.glob("*.pdf"))
    if root_pdfs:
        folders.append(FolderInfo(
            path=str(root),
            name="raw_data/ (root)",
            pdf_count=len(root_pdfs),
            is_default=str(root) == RAW_DATA_DIR,
        ))

    # Scan subdirectories (1 level deep)
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            pdf_count = len(list(entry.glob("*.pdf")))
            if pdf_count > 0 or any(entry.iterdir()):
                folders.append(FolderInfo(
                    path=str(entry),
                    name=entry.name,
                    pdf_count=pdf_count,
                    is_default=str(entry) == RAW_DATA_DIR,
                ))
                # Also check one level deeper
                for sub in sorted(entry.iterdir()):
                    if sub.is_dir():
                        sub_pdf_count = len(list(sub.glob("*.pdf")))
                        if sub_pdf_count > 0:
                            folders.append(FolderInfo(
                                path=str(sub),
                                name=f"{entry.name}/{sub.name}",
                                pdf_count=sub_pdf_count,
                                is_default=str(sub) == RAW_DATA_DIR,
                            ))

    return FoldersResponse(root=str(root), folders=folders)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest = IngestRequest()):
    """Trigger PDF ingestion into ChromaDB.

    Optionally accepts a data_dir to ingest from a specific folder.
    If empty, uses the default configured directory.
    """
    data_dir = request.data_dir.strip() or None
    effective_dir = data_dir or RAW_DATA_DIR

    # Security: ensure the path is under the data root
    try:
        resolved = Path(effective_dir).resolve()
        root_resolved = Path(DATA_ROOT).resolve()
        if not str(resolved).startswith(str(root_resolved)):
            raise HTTPException(
                status_code=400,
                detail=f"Path must be under {DATA_ROOT}",
            )
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=f"Invalid path: {e}")

    if not Path(effective_dir).exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {effective_dir}")

    logger.info(f"Starting ingestion from: {effective_dir}")
    try:
        result = await asyncio.to_thread(ingest_all_pdfs, effective_dir)
        result["data_dir"] = effective_dir
        return IngestResponse(**result)
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def stats():
    """Get collection statistics."""
    try:
        retriever = ChromaRetriever()
        result = retriever.get_collection_stats()
        return StatsResponse(**result)
    except Exception as e:
        return StatsResponse(collection="knowledge_base", error=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=BACKEND_HOST, port=BACKEND_PORT)
