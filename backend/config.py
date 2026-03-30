import os
from dotenv import load_dotenv

load_dotenv()

# Ollama
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# ChromaDB
CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

# Backend
BACKEND_HOST = os.getenv("BACKEND_HOST", "0.0.0.0")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8080"))

# Semantic chunking
CHUNK_MIN_SIZE = int(os.getenv("CHUNK_MIN_SIZE", "200"))
CHUNK_MAX_SIZE = int(os.getenv("CHUNK_MAX_SIZE", "2000"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))
SENTENCE_WINDOW_SIZE = int(os.getenv("SENTENCE_WINDOW_SIZE", "3"))

# Fallback fixed-size chunking (used when semantic chunking fails)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))

# RAG
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "15"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "6"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))

# Paths
RAW_DATA_DIR = os.getenv("RAW_DATA_DIR", "/app/raw_data/domaindata")
COLLECTION_NAME = "knowledge_base"
