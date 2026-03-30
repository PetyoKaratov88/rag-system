# Agentic RAG System

Knowledge-base aware question answering system with self-reflection, reranking, and hallucination detection. Built with LangChain, LangGraph, ChromaDB, and local LLMs via Ollama.

## Architecture

```
User ──► Streamlit UI ──► FastAPI Backend ──► LangGraph Agent
              :8501            :8080              │
                                            ┌─────┴──────┐
                                            │            │
                                        Ollama       ChromaDB
                                     (GPU :11434)     (:8000)
                                      Qwen2.5:7b    Vector Store
                                     nomic-embed
```

### Agent Pipeline (per query)

```
Retrieve (15 chunks) → Rerank (top 6) → Grade Relevance → Generate Answer
                                              │                    │
                                     < 2 relevant?          Hallucination Check
                                         ↓ yes                    │
                                    Rewrite Query           Relevance Check
                                    (max 2 retries)              │
                                         ↓                   Return Answer
                                   Loop back to Retrieve     + Sources + Trace
```

## Prerequisites

- **Docker Desktop** with WSL2 backend enabled
- **NVIDIA GPU** with drivers installed (RTX 5070 Ti or similar with 16GB VRAM)
- **NVIDIA Container Toolkit** for GPU access in Docker

### Install NVIDIA Container Toolkit (if not already)

```bash
# WSL2 / Linux
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

On **Windows with Docker Desktop**: GPU passthrough works automatically if you have the latest NVIDIA drivers and Docker Desktop with WSL2 backend.

## Quick Start

### 1. Start all services

```bash
cd C:\rag_system
docker compose up --build -d
```

This starts 5 services:

| Service | Port | Purpose |
|---------|------|---------|
| `ollama` | 11434 | LLM + embeddings (GPU) |
| `chromadb` | 8000 | Vector database |
| `backend` | 8080 | FastAPI + LangGraph agent |
| `frontend` | 8501 | Streamlit web UI |
| `model-loader` | — | Downloads models (runs once) |

The MCP server is optional and starts separately (see [MCP section](#mcp-model-context-protocol)):

```bash
docker compose --profile mcp up -d mcp-server
```

### 2. Wait for models to download

The `model-loader` service pulls two models into Ollama on first run:

- **qwen2.5:7b** (~4.7GB) — main LLM
- **nomic-embed-text** (~270MB) — embedding model

Monitor progress:

```bash
docker compose logs -f model-loader
```

Wait until you see `Models loaded successfully!`.

### 3. Open the UI

Go to **http://localhost:8501** in your browser.

### 4. Ingest your PDFs

Click **"Ingest PDFs"** in the sidebar. This will:

1. Parse all 500 PDFs from `raw_data/domaindata/`
2. Split them into semantic chunks (topic-aware boundaries)
3. Embed each chunk with nomic-embed-text
4. Store in ChromaDB with metadata (source, page, title, author)

This takes a while on first run (~30-60 min for 500 PDFs). Progress is logged:

```bash
docker compose logs -f backend
```

### 5. Ask questions

Type a question in the chat input. The agent will:

1. Retrieve relevant chunks from the vector store
2. Rerank them with a cross-encoder
3. Grade each for relevance (LLM self-reflection)
4. Generate an answer grounded in the documents
5. Verify no hallucination and that the answer is on-topic

### 6. Inspect the pipeline

Toggle **"Show Debug Panel"** in the sidebar to see:

- Every retrieved chunk with distance scores
- Reranked chunks with cross-encoder scores
- Per-document grading decisions with LLM reasoning
- Query rewrites (if the agent retried)
- Full LLM output including chain-of-thought
- Hallucination and relevance check results
- Timing for each step

## Configuration

All settings are in `.env`:

```env
# Models
LLM_MODEL=qwen2.5:7b               # Main LLM (via Ollama)
EMBEDDING_MODEL=nomic-embed-text    # Embedding model (via Ollama)
RERANKER_MODEL=bge-reranker-v2-m3   # Cross-encoder reranker

# ChromaDB
CHROMA_HOST=chromadb                # ChromaDB hostname
CHROMA_PORT=8000                    # ChromaDB port

# Backend
BACKEND_HOST=0.0.0.0               # Backend bind address
BACKEND_PORT=8080                   # Backend port

# Semantic chunking
CHUNK_MIN_SIZE=200                  # Minimum chunk size (chars)
CHUNK_MAX_SIZE=2000                 # Maximum chunk size (chars)
SIMILARITY_THRESHOLD=0.5            # Topic-shift detection threshold
SENTENCE_WINDOW_SIZE=3              # Sentences per embedding window
CHUNK_SIZE=1500                     # Fallback fixed-size chunk size
CHUNK_OVERLAP=300                   # Fallback fixed-size chunk overlap

# Retrieval
TOP_K_RETRIEVAL=15                  # Chunks from vector search
TOP_K_RERANK=6                      # Chunks after reranking
MAX_RETRIES=2                       # Query rewrite retries
```

Changes take effect after restarting the backend:

```bash
docker compose restart backend
```

## Project Structure

```
rag_system/
├── docker-compose.yml          # All services
├── .env                        # Configuration
├── raw_data/
│   └── domaindata/             # Your PDF files (500 files)
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── config.py               # Settings loader
│   ├── main.py                 # FastAPI app (/query, /folders, /ingest, /stats, /mcp-info)
│   ├── rag_graph.py            # LangGraph tool-calling agent with tracing
│   ├── tools.py                # LangChain tools (search, rerank, lookup)
│   ├── mcp_server.py           # MCP server exposing RAG tools
│   ├── retriever.py            # ChromaDB vector retrieval
│   ├── reranker.py             # Cross-encoder reranker (bge-reranker-v2-m3)
│   └── ingest.py               # PDF parsing + semantic chunking
└── frontend/
    ├── Dockerfile
    ├── requirements.txt
    └── app.py                  # Streamlit UI with debug panel
```

## MCP (Model Context Protocol)

The system exposes an MCP server that any MCP-compatible client can connect to.

### Available MCP Tools

| Tool | Description |
|------|-------------|
| `search_knowledge_base` | Vector search across indexed PDFs |
| `search_and_rerank` | Search + cross-encoder reranking for higher precision |
| `lookup_document` | Get all chunks from a specific PDF file |
| `get_collection_stats` | Check indexed document count |
| `ingest_documents` | Trigger PDF ingestion from a directory |

### Connect from Claude Desktop

Add to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "rag-knowledge-base": {
      "command": "docker",
      "args": ["exec", "-i", "rag-mcp-server", "python", "-m", "src.mcp_server"]
    }
  }
}
```

### Connect from Claude Code

Add to your `.mcp.json`:

```json
{
  "mcpServers": {
    "rag-knowledge-base": {
      "command": "docker",
      "args": ["exec", "-i", "rag-mcp-server", "python", "-m", "src.mcp_server"]
    }
  }
}
```

### Check available tools via API

```bash
curl http://localhost:8080/mcp-info
```

## Common Commands

```bash
# Start everything
docker compose up --build -d

# View logs
docker compose logs -f              # All services
docker compose logs -f backend      # Backend only
docker compose logs -f ollama       # Ollama/GPU

# Restart after config change
docker compose restart backend

# Stop everything
docker compose down

# Stop and remove all data (vectors, models)
docker compose down -v

# Check GPU access in Ollama
docker exec rag-ollama nvidia-smi
```

## API Endpoints

The backend exposes a REST API at `http://localhost:8080`:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Ask a question, returns answer + sources + trace |
| `GET` | `/folders` | List available data folders for ingestion |
| `POST` | `/ingest` | Trigger PDF ingestion |
| `GET` | `/stats` | Collection stats (document count) |
| `GET` | `/health` | Health check |
| `GET` | `/mcp-info` | List available MCP tools |
| `GET` | `/docs` | Swagger UI (auto-generated) |

### Example query via curl

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?"}'
```

## Troubleshooting

**Models not loading**: Check `docker compose logs model-loader`. If Ollama isn't ready, restart: `docker compose restart model-loader`.

**Out of GPU memory**: The 7B model needs ~4.7GB VRAM. If it fails, switch to a smaller model in `.env`:
```env
LLM_MODEL=qwen2.5:3b
```

**Ingestion is slow**: Embedding 500 PDFs takes time. The backend logs show progress per file. You can also reduce the batch: smaller PDFs ingest faster.

**No documents found after ingestion**: Check `http://localhost:8080/stats` to verify chunks were indexed. If count is 0, check backend logs for errors.

**ChromaDB connection error**: Ensure ChromaDB is healthy: `docker compose ps`. If unhealthy, restart: `docker compose restart chromadb`.
