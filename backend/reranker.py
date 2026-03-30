"""Cross-encoder reranker using sentence-transformers (runs on CPU in container)."""

import logging
from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL

logger = logging.getLogger(__name__)

_reranker_model = None


def get_reranker() -> CrossEncoder:
    """Lazy-load the cross-encoder reranker model."""
    global _reranker_model
    if _reranker_model is None:
        logger.info(f"Loading cross-encoder reranker model: {RERANKER_MODEL}")
        _reranker_model = CrossEncoder(
            RERANKER_MODEL,
            max_length=512,
            device="cpu",
        )
        logger.info("Reranker model loaded.")
    return _reranker_model


def rerank_documents(
    query: str,
    documents: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Rerank documents using cross-encoder and return top_k.

    Args:
        query: The user query
        documents: List of dicts with 'text' and 'metadata' keys
        top_k: Number of top documents to return

    Returns:
        Reranked list of top_k documents with added 'rerank_score'
    """
    if not documents:
        return []

    reranker = get_reranker()

    pairs = [[query, doc["text"]] for doc in documents]
    scores = reranker.predict(pairs)

    for doc, score in zip(documents, scores):
        doc["rerank_score"] = float(score)

    ranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
