"""
rag/retriever.py
----------------
Implements the Retrieval step of the RAG (Retrieval-Augmented Generation) pipeline.

How retrieval works:
  1. A natural language query describing what we want (e.g. "key terms and definitions")
     is embedded into a vector using the same model used to index the chunks.
  2. FAISS searches its index for the top-k vectors most similar to the query vector.
  3. The original text chunks at those positions are returned as context.
  4. This context is then injected into the LLM prompt — so the model only sees
     the most relevant parts of the notes, not the entire PDF.

Why same model for query and chunks?
  Embedding models map text into a shared vector space. The query and the
  chunks must use the same model so their vectors are comparable in that space.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List


def retrieve_relevant_chunks(
    query: str,
    chunks: List[str],
    index: faiss.Index,
    embedder: SentenceTransformer,
    top_k: int = 5
) -> List[str]:
    """
    Retrieve the top-k most semantically relevant chunks for a given query.

    Args:
        query:    Natural language description of what content we need.
        chunks:   The original list of text chunks (used to map index → text).
        index:    The FAISS index containing embedded chunk vectors.
        embedder: The same SentenceTransformer used during indexing.
        top_k:    Number of most relevant chunks to return (default 5).

    Returns:
        List of the top-k most relevant chunk strings.
    """
    # Embed the query using the same model used to build the index
    query_embedding = embedder.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    # L2-normalise the query vector — must match how index vectors were normalised
    faiss.normalize_L2(query_embedding)

    # Search the FAISS index — returns distances and indices of top_k results
    # distances: similarity scores (higher = more similar for inner product)
    # indices:   positions in the original chunks list
    distances, indices = index.search(query_embedding, top_k)

    # Map FAISS indices back to the original text chunks
    # Guard against out-of-bounds indices (edge case for very small PDFs)
    relevant_chunks = [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]

    return relevant_chunks


def get_context_for_topic(
    topic: str,
    chunks: List[str],
    index: faiss.Index,
    embedder: SentenceTransformer
) -> str:
    """
    Retrieve relevant chunks for a topic and join them into a single context string.

    The joined context string is passed directly into the LLM prompt as
    the "knowledge" the model should use to generate its response.

    Args:
        topic:    Query string describing the content needed (e.g. "key definitions").
        chunks:   List of all text chunks from the indexed PDF.
        index:    FAISS vector index.
        embedder: Sentence transformer embedding model.

    Returns:
        A single string of the top-5 relevant chunks separated by dividers.
    """
    relevant = retrieve_relevant_chunks(topic, chunks, index, embedder, top_k=5)

    # Join chunks with a clear separator so the LLM can distinguish boundaries
    return "\n\n---\n\n".join(relevant)
