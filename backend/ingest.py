"""PDF ingestion pipeline with semantic chunking.

Chunks are split at topic boundaries detected via embedding similarity,
keeping related content together. Each chunk preserves source metadata
(file, page, title, author) for retrieval traceability.
"""

import os
import re
import logging
import hashlib
from pathlib import Path

import numpy as np
import fitz  # PyMuPDF
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

from config import (
    OLLAMA_HOST,
    EMBEDDING_MODEL,
    CHROMA_HOST,
    CHROMA_PORT,
    CHUNK_MIN_SIZE,
    CHUNK_MAX_SIZE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SIMILARITY_THRESHOLD,
    SENTENCE_WINDOW_SIZE,
    RAW_DATA_DIR,
    COLLECTION_NAME,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Shared embeddings instance (reused across ingestion)
_embeddings = None


def _get_embeddings() -> OllamaEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_HOST,
        )
    return _embeddings


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_pdf_metadata(doc: fitz.Document, file_path: str) -> dict:
    """Extract metadata from a PDF document."""
    meta = doc.metadata or {}
    return {
        "source": os.path.basename(file_path),
        "file_path": file_path,
        "title": meta.get("title", "") or os.path.basename(file_path),
        "author": meta.get("author", "") or "unknown",
        "subject": meta.get("subject", "") or "",
        "creation_date": meta.get("creationDate", "") or "",
        "total_pages": doc.page_count,
    }


def extract_text_with_page_info(doc: fitz.Document) -> list[dict]:
    """Extract text from each page, preserving page numbers."""
    pages = []
    for page_num in range(doc.page_count):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "text": text.strip(),
                "page_number": page_num + 1,
            })
    return pages


# ---------------------------------------------------------------------------
# Page mapping (tracks which page each character offset belongs to)
# ---------------------------------------------------------------------------

def _build_page_map(pages: list[dict]) -> list[tuple[int, int, int]]:
    """Build (start_char, end_char, page_number) map for merged text."""
    page_map = []
    offset = 0
    for page_info in pages:
        length = len(page_info["text"])
        page_map.append((offset, offset + length, page_info["page_number"]))
        offset += length + 2  # +2 for "\n\n" separator
    return page_map


def _get_pages_for_span(start: int, end: int, page_map: list[tuple[int, int, int]]) -> list[int]:
    """Return which page(s) a character span covers."""
    pages = []
    for pm_start, pm_end, page_num in page_map:
        if start < pm_end and end > pm_start:
            pages.append(page_num)
    return pages or [1]


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, handling common abbreviations and edge cases."""
    # Split on sentence-ending punctuation followed by space + capital letter,
    # or on double newlines (paragraph breaks)
    sentences = re.split(
        r'(?<=[.!?])\s+(?=[A-Z])|(?<=\n)\n+',
        text,
    )
    # Filter empty and whitespace-only
    sentences = [s.strip() for s in sentences if s.strip()]

    # If regex produced very few splits (e.g. structured/tabular data),
    # fall back to newline splitting
    if len(sentences) <= 2 and len(text) > 500:
        sentences = [s.strip() for s in text.split("\n") if s.strip()]

    return sentences


# ---------------------------------------------------------------------------
# Semantic chunking core
# ---------------------------------------------------------------------------

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def _create_sentence_windows(sentences: list[str], window_size: int) -> list[str]:
    """Create overlapping windows of sentences for embedding.

    Each window is a group of `window_size` consecutive sentences joined together.
    This gives the embedding model more context than a single sentence.
    """
    windows = []
    for i in range(len(sentences)):
        start = max(0, i - window_size // 2)
        end = min(len(sentences), i + window_size // 2 + 1)
        window_text = " ".join(sentences[start:end])
        windows.append(window_text)
    return windows


def _find_breakpoints(
    window_embeddings: list[list[float]],
    threshold: float,
) -> list[int]:
    """Find indices where topic shifts occur based on embedding similarity drops.

    Returns indices where a new chunk should start.
    """
    if len(window_embeddings) <= 1:
        return []

    similarities = []
    for i in range(len(window_embeddings) - 1):
        sim = _cosine_similarity(window_embeddings[i], window_embeddings[i + 1])
        similarities.append(sim)

    # A breakpoint is where similarity drops below threshold
    # Use percentile-based adaptive threshold: break at the lowest valleys
    if similarities:
        # Combine absolute threshold with relative (percentile-based) threshold
        percentile_thresh = float(np.percentile(similarities, 25))
        effective_threshold = min(threshold, percentile_thresh)

        breakpoints = []
        for i, sim in enumerate(similarities):
            if sim < effective_threshold:
                breakpoints.append(i + 1)  # break AFTER sentence i

        # If no breakpoints found, use only the deepest valleys
        if not breakpoints and len(similarities) > 3:
            sorted_indices = np.argsort(similarities)
            n_breaks = max(1, len(similarities) // 10)
            breakpoints = sorted(sorted_indices[:n_breaks].tolist())
            breakpoints = [b + 1 for b in breakpoints]

        return breakpoints

    return []


def semantic_chunk(
    sentences: list[str],
    embeddings_model: OllamaEmbeddings,
    threshold: float = SIMILARITY_THRESHOLD,
    window_size: int = SENTENCE_WINDOW_SIZE,
    min_chunk_size: int = CHUNK_MIN_SIZE,
    max_chunk_size: int = CHUNK_MAX_SIZE,
) -> list[str]:
    """Split sentences into semantically coherent chunks.

    1. Create sliding windows over sentences
    2. Embed each window
    3. Find topic-shift breakpoints via similarity drops
    4. Group sentences between breakpoints into chunks
    5. Merge too-small chunks with neighbors, split too-large ones
    """
    if not sentences:
        return []

    if len(sentences) <= 3:
        return [" ".join(sentences)]

    # Step 1-2: Create windows and embed them
    windows = _create_sentence_windows(sentences, window_size)

    try:
        window_embeddings = embeddings_model.embed_documents(windows)
    except Exception as e:
        logger.warning(f"Embedding failed, falling back to fixed chunking: {e}")
        return _fallback_fixed_chunks(" ".join(sentences))

    # Step 3: Find breakpoints
    breakpoints = _find_breakpoints(window_embeddings, threshold)

    # Step 4: Group sentences into chunks at breakpoints
    raw_chunks = []
    prev = 0
    for bp in breakpoints:
        chunk_text = " ".join(sentences[prev:bp])
        if chunk_text.strip():
            raw_chunks.append(chunk_text.strip())
        prev = bp
    # Last chunk
    last_chunk = " ".join(sentences[prev:])
    if last_chunk.strip():
        raw_chunks.append(last_chunk.strip())

    if not raw_chunks:
        return [" ".join(sentences)]

    # Step 5: Enforce size constraints
    final_chunks = _enforce_size_limits(raw_chunks, min_chunk_size, max_chunk_size)

    return final_chunks


def _enforce_size_limits(
    chunks: list[str],
    min_size: int,
    max_size: int,
) -> list[str]:
    """Merge chunks that are too small, split chunks that are too large."""
    # Merge small chunks with their next neighbor
    merged = []
    buffer = ""
    for chunk in chunks:
        if buffer:
            combined = buffer + " " + chunk
            if len(combined) <= max_size:
                buffer = combined
            else:
                merged.append(buffer)
                buffer = chunk
        elif len(chunk) < min_size:
            buffer = chunk
        else:
            buffer = chunk

        if len(buffer) >= min_size:
            merged.append(buffer)
            buffer = ""

    if buffer:
        if merged:
            # Attach leftover to the last chunk if combined size is ok
            if len(merged[-1]) + len(buffer) + 1 <= max_size:
                merged[-1] = merged[-1] + " " + buffer
            else:
                merged.append(buffer)
        else:
            merged.append(buffer)

    # Split oversized chunks using fixed-size splitter as fallback
    final = []
    for chunk in merged:
        if len(chunk) > max_size:
            sub_chunks = _fallback_fixed_chunks(chunk, max_size)
            final.extend(sub_chunks)
        else:
            final.append(chunk)

    return final


def _fallback_fixed_chunks(text: str, max_size: int = None) -> list[str]:
    """Fall back to recursive character splitting for oversized text."""
    max_size = max_size or CHUNK_SIZE
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_size,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )
    return splitter.split_text(text)


# ---------------------------------------------------------------------------
# Main chunking orchestrator
# ---------------------------------------------------------------------------

def chunk_document(pages: list[dict], doc_metadata: dict) -> list[dict]:
    """Semantically chunk a document, preserving page metadata.

    Merges all pages into one text, splits into sentences, then uses
    embedding similarity to detect topic boundaries and group sentences
    into coherent chunks. Each chunk records which page(s) it spans.
    """
    if not pages:
        return []

    # Merge pages into continuous text
    merged_text = "\n\n".join(p["text"] for p in pages)
    page_map = _build_page_map(pages)

    # Split into sentences
    sentences = _split_sentences(merged_text)
    logger.info(f"  Split into {len(sentences)} sentences")

    if not sentences:
        return []

    # Semantic chunking
    embeddings = _get_embeddings()
    chunk_texts = semantic_chunk(
        sentences,
        embeddings,
        threshold=SIMILARITY_THRESHOLD,
        window_size=SENTENCE_WINDOW_SIZE,
        min_chunk_size=CHUNK_MIN_SIZE,
        max_chunk_size=CHUNK_MAX_SIZE,
    )

    logger.info(f"  Semantic chunking produced {len(chunk_texts)} chunks")

    # Map chunks back to page numbers
    chunks = []
    search_start = 0
    for i, text in enumerate(chunk_texts):
        # Find chunk position in merged text (use first sentence as anchor)
        first_sentence = text[:80]
        chunk_start = merged_text.find(first_sentence, max(0, search_start - 100))
        if chunk_start == -1:
            chunk_start = search_start
        chunk_end = chunk_start + len(text)
        search_start = chunk_start + 1

        chunk_pages = _get_pages_for_span(chunk_start, chunk_end, page_map)

        chunk_id = hashlib.md5(
            f"{doc_metadata['source']}_{chunk_pages[0]}_{i}_{text[:50]}".encode()
        ).hexdigest()

        chunks.append({
            "id": chunk_id,
            "text": text,
            "metadata": {
                "source": doc_metadata["source"],
                "title": doc_metadata["title"],
                "author": doc_metadata["author"],
                "subject": doc_metadata["subject"],
                "page_number": chunk_pages[0],
                "page_range": f"{chunk_pages[0]}-{chunk_pages[-1]}" if len(chunk_pages) > 1 else str(chunk_pages[0]),
                "total_pages": doc_metadata["total_pages"],
                "chunk_index": i,
                "total_chunks": 0,
                "chunk_size": len(text),
            },
        })

    for chunk in chunks:
        chunk["metadata"]["total_chunks"] = len(chunks)

    # Log chunk size distribution
    sizes = [c["metadata"]["chunk_size"] for c in chunks]
    if sizes:
        logger.info(
            f"  Chunk sizes: min={min(sizes)}, max={max(sizes)}, "
            f"avg={sum(sizes)//len(sizes)}, total={len(sizes)}"
        )

    return chunks


# ---------------------------------------------------------------------------
# Full ingestion pipeline
# ---------------------------------------------------------------------------

def ingest_all_pdfs(data_dir: str = None, batch_size: int = 50):
    """Ingest all PDFs from the data directory into ChromaDB."""
    data_dir = data_dir or RAW_DATA_DIR
    pdf_files = sorted(Path(data_dir).glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files in {data_dir}")

    if not pdf_files:
        logger.warning("No PDF files found!")
        return {"status": "no_files", "count": 0}

    client = get_chroma_client()
    embeddings = _get_embeddings()

    # Recreate collection
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"Deleted existing collection: {COLLECTION_NAME}")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    total_chunks = 0
    failed_files = []

    for idx, pdf_path in enumerate(pdf_files):
        try:
            logger.info(f"[{idx + 1}/{len(pdf_files)}] Processing: {pdf_path.name}")
            doc = fitz.open(str(pdf_path))
            metadata = extract_pdf_metadata(doc, str(pdf_path))
            pages = extract_text_with_page_info(doc)
            doc.close()

            if not pages:
                logger.warning(f"  No text extracted from {pdf_path.name}")
                continue

            chunks = chunk_document(pages, metadata)
            if not chunks:
                logger.warning(f"  No chunks created for {pdf_path.name}")
                continue

            logger.info(f"  Storing {len(chunks)} chunks")

            # Embed and store in batches
            for batch_start in range(0, len(chunks), batch_size):
                batch = chunks[batch_start : batch_start + batch_size]
                texts = [c["text"] for c in batch]
                ids = [c["id"] for c in batch]
                metadatas = [c["metadata"] for c in batch]

                batch_embeddings = embeddings.embed_documents(texts)

                collection.add(
                    ids=ids,
                    documents=texts,
                    embeddings=batch_embeddings,
                    metadatas=metadatas,
                )

            total_chunks += len(chunks)

        except Exception as e:
            logger.error(f"  Failed to process {pdf_path.name}: {e}")
            failed_files.append(str(pdf_path.name))

    logger.info(f"Ingestion complete: {total_chunks} chunks from {len(pdf_files)} files")
    if failed_files:
        logger.warning(f"Failed files ({len(failed_files)}): {failed_files}")

    return {
        "status": "completed",
        "total_files": len(pdf_files),
        "total_chunks": total_chunks,
        "failed_files": failed_files,
    }


if __name__ == "__main__":
    result = ingest_all_pdfs()
    print(result)
