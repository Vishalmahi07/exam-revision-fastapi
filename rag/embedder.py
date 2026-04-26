"""
rag/embedder.py
---------------
Converts text chunks into dense vector representations (embeddings)
and stores them in a FAISS index for fast similarity search.

Why embeddings?
  Raw text cannot be mathematically compared. Embeddings convert text
  into fixed-size numeric vectors where semantically similar texts
  produce numerically similar vectors. This enables similarity search.

Why FAISS?
  FAISS (Facebook AI Similarity Search) is a highly optimised library
  for finding the nearest vectors in a large collection. It is much
  faster than brute-force comparison and works entirely in memory,
  making it ideal for local, lightweight applications.

Why all-MiniLM-L6-v2?
  - Produces 384-dimensional vectors (compact and fast)
  - ~90 MB download — small enough for local use
  - Strong performance on semantic similarity benchmarks
  - No API key or internet required at inference time
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Tuple

# Model name — loaded once and reused across all embedding calls
MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedder() -> SentenceTransformer:
    """
    Load and return the sentence transformer embedding model.

    The model is downloaded on first use and cached by the
    Hugging Face library for all subsequent runs.

    Returns:
        A loaded SentenceTransformer model instance.
    """
    # SentenceTransformer handles download + caching automatically
    return SentenceTransformer(MODEL_NAME)


def build_faiss_index(
    chunks: List[str],
    embedder: SentenceTransformer
) -> Tuple[faiss.Index, np.ndarray]:
    """
    Embed all text chunks and store them in a FAISS index.

    Process:
        1. Encode all chunks → produces a (N, 384) float32 matrix
        2. L2-normalise each vector → enables cosine similarity via
           inner product (dot product of unit vectors = cosine similarity)
        3. Build a FAISS IndexFlatIP (inner product index)
        4. Add all normalised vectors to the index

    Why IndexFlatIP over IndexFlatL2?
        After L2 normalisation, inner product search is mathematically
        equivalent to cosine similarity. Cosine similarity is preferred
        here because it measures the angle between vectors (semantic
        direction) rather than their absolute distance (magnitude).

    Args:
        chunks:   List of text strings to embed and index.
        embedder: Loaded SentenceTransformer model.

    Returns:
        Tuple of (faiss_index, embeddings_array)
    """
    # Encode all chunks into a 2D numpy array of shape (num_chunks, 384)
    embeddings = embedder.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    # L2-normalise so that inner product == cosine similarity
    faiss.normalize_L2(embeddings)

    # Build flat inner product index — exact search, no approximation
    dim = embeddings.shape[1]  # 384 for all-MiniLM-L6-v2
    index = faiss.IndexFlatIP(dim)

    # Add all normalised embeddings to the index
    index.add(embeddings)

    return index, embeddings
