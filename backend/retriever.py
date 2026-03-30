"""ChromaDB retriever with metadata filtering."""

import logging

import chromadb
from langchain_ollama import OllamaEmbeddings

from config import (
    OLLAMA_HOST,
    EMBEDDING_MODEL,
    CHROMA_HOST,
    CHROMA_PORT,
    COLLECTION_NAME,
    TOP_K_RETRIEVAL,
)

logger = logging.getLogger(__name__)


class ChromaRetriever:
    """Retrieves documents from ChromaDB with embedding similarity search."""

    def __init__(self):
        self.client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        self.embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_HOST,
        )
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_collection(
                name=COLLECTION_NAME,
            )
        return self._collection

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        where_filter: dict = None,
    ) -> list[dict]:
        """Retrieve relevant documents for a query.

        Args:
            query: Search query
            top_k: Number of results to return
            where_filter: Optional ChromaDB metadata filter

        Returns:
            List of dicts with 'text', 'metadata', and 'distance' keys
        """
        top_k = top_k or TOP_K_RETRIEVAL

        query_embedding = self.embeddings.embed_query(query)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter:
            kwargs["where"] = where_filter

        results = self.collection.query(**kwargs)

        documents = []
        if results["documents"] and results["documents"][0]:
            for doc_text, metadata, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                documents.append({
                    "text": doc_text,
                    "metadata": metadata,
                    "distance": distance,
                })

        logger.info(f"Retrieved {len(documents)} documents for query: {query[:80]}...")
        return documents

    def get_collection_stats(self) -> dict:
        """Get statistics about the current collection."""
        try:
            count = self.collection.count()
            return {"collection": COLLECTION_NAME, "document_count": count}
        except Exception as e:
            return {"collection": COLLECTION_NAME, "error": str(e)}
