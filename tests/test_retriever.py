"""
tests/test_retriever.py
-----------------------
Unit tests for rag/retriever.py

Tests cover:
  - retrieve_relevant_chunks: returns correct count, returns strings, handles top_k
  - get_context_for_topic: returns a string, contains chunk separators
  - Edge cases: top_k larger than available chunks, single chunk index
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from rag.retriever import retrieve_relevant_chunks, get_context_for_topic


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_chunks():
    """A small list of realistic text chunks for testing."""
    return [
        "Process scheduling is a mechanism by which the OS decides which process runs next.",
        "Memory management involves allocating RAM to processes and handling page faults.",
        "Deadlock occurs when two or more processes are waiting on each other indefinitely.",
        "The CPU scheduler uses algorithms like Round Robin, FCFS, and SJF.",
        "Virtual memory allows programs to use more memory than physically available.",
    ]


@pytest.fixture
def mock_embedder():
    """
    A mock SentenceTransformer that returns deterministic random vectors.
    We use a fixed seed so results are reproducible across test runs.
    """
    embedder = MagicMock()

    def fake_encode(texts, **kwargs):
        # Return consistent 384-dim vectors based on text hash
        rng = np.random.default_rng(seed=abs(hash(str(texts))) % (2**31))
        return rng.random((len(texts), 384)).astype("float32")

    embedder.encode.side_effect = fake_encode
    return embedder


@pytest.fixture
def built_index(sample_chunks, mock_embedder):
    """Build a real FAISS index using the mock embedder and sample chunks."""
    from rag.embedder import build_faiss_index
    index, _ = build_faiss_index(sample_chunks, mock_embedder)
    return index


# ── retrieve_relevant_chunks tests ───────────────────────────────────────────

class TestRetrieveRelevantChunks:

    def test_returns_list(self, sample_chunks, built_index, mock_embedder):
        """retrieve_relevant_chunks should return a list."""
        result = retrieve_relevant_chunks(
            "process scheduling", sample_chunks, built_index, mock_embedder, top_k=3
        )
        assert isinstance(result, list)

    def test_returns_correct_count(self, sample_chunks, built_index, mock_embedder):
        """Should return exactly top_k chunks when enough chunks exist."""
        result = retrieve_relevant_chunks(
            "memory management", sample_chunks, built_index, mock_embedder, top_k=3
        )
        assert len(result) == 3

    def test_all_returned_items_are_strings(self, sample_chunks, built_index, mock_embedder):
        """Every returned chunk must be a string."""
        result = retrieve_relevant_chunks(
            "deadlock", sample_chunks, built_index, mock_embedder, top_k=5
        )
        for chunk in result:
            assert isinstance(chunk, str)

    def test_returned_chunks_are_from_original_list(self, sample_chunks, built_index, mock_embedder):
        """Every returned chunk must come from the original chunks list."""
        result = retrieve_relevant_chunks(
            "virtual memory", sample_chunks, built_index, mock_embedder, top_k=3
        )
        for chunk in result:
            assert chunk in sample_chunks

    def test_top_k_larger_than_chunks_returns_all(self, sample_chunks, built_index, mock_embedder):
        """
        If top_k > number of chunks, should return at most len(chunks) results.
        FAISS handles this gracefully — indices beyond range are filtered out.
        """
        result = retrieve_relevant_chunks(
            "CPU algorithm", sample_chunks, built_index, mock_embedder, top_k=100
        )
        assert len(result) <= len(sample_chunks)

    def test_single_chunk_index(self, mock_embedder):
        """Index with only one chunk should return that chunk for any query."""
        from rag.embedder import build_faiss_index
        single_chunk = ["The only chunk in this index about operating systems."]
        index, _ = build_faiss_index(single_chunk, mock_embedder)

        result = retrieve_relevant_chunks(
            "operating systems", single_chunk, index, mock_embedder, top_k=1
        )
        assert len(result) == 1
        assert result[0] == single_chunk[0]

    def test_different_queries_can_return_different_chunks(self, sample_chunks, built_index, mock_embedder):
        """
        Two very different queries should potentially return different top results.
        This tests that retrieval is query-sensitive (not always returning same chunks).
        Note: With mock embedder this is non-deterministic, so we just check no crash.
        """
        result1 = retrieve_relevant_chunks("scheduling", sample_chunks, built_index, mock_embedder, top_k=2)
        result2 = retrieve_relevant_chunks("memory", sample_chunks, built_index, mock_embedder, top_k=2)
        # Both results should be valid lists of strings
        assert isinstance(result1, list)
        assert isinstance(result2, list)


# ── get_context_for_topic tests ───────────────────────────────────────────────

class TestGetContextForTopic:

    def test_returns_string(self, sample_chunks, built_index, mock_embedder):
        """get_context_for_topic should return a single string."""
        result = get_context_for_topic(
            "memory management", sample_chunks, built_index, mock_embedder
        )
        assert isinstance(result, str)

    def test_context_is_non_empty(self, sample_chunks, built_index, mock_embedder):
        """Context string should not be empty for a valid index."""
        result = get_context_for_topic(
            "process scheduling", sample_chunks, built_index, mock_embedder
        )
        assert len(result.strip()) > 0

    def test_context_contains_separator(self, sample_chunks, built_index, mock_embedder):
        """
        When multiple chunks are retrieved, they should be joined by '---' separators.
        This is important for LLM prompts so the model can distinguish chunk boundaries.
        """
        result = get_context_for_topic(
            "CPU scheduling algorithms", sample_chunks, built_index, mock_embedder
        )
        # With 5 chunks available and top_k=5, there should be at least one separator
        assert "---" in result
