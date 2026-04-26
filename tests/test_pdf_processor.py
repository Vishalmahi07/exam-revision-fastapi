"""
tests/test_pdf_processor.py
---------------------------
Unit tests for rag/pdf_processor.py

Tests cover:
  - chunk_text: normal chunking, overlap behaviour, short text, empty input
  - extract_text_from_pdf: valid PDF, empty/scanned PDF, invalid bytes
"""

import pytest
from rag.pdf_processor import chunk_text, extract_text_from_pdf


# ── chunk_text tests ──────────────────────────────────────────────────────────

class TestChunkText:

    def test_basic_chunking_returns_list(self):
        """chunk_text should always return a list."""
        text = " ".join(["word"] * 600)
        result = chunk_text(text, chunk_size=500, overlap=100)
        assert isinstance(result, list)

    def test_chunk_count_is_correct(self):
        """
        With 1000 words, chunk_size=500, overlap=100:
          chunk 1 → words 0-499
          chunk 2 → words 400-899  (advance = 500-100 = 400)
          chunk 3 → words 800-1299 (advance again = 400, but only 200 words left → last chunk)
        Expect 3 chunks.
        """
        text = " ".join(["word"] * 1000)
        result = chunk_text(text, chunk_size=500, overlap=100)
        assert len(result) == 3

    def test_overlap_means_shared_words(self):
        """
        The last 'overlap' words of chunk[i] should appear at the start of chunk[i+1].
        """
        # Create 600 uniquely-numbered words: word_0, word_1, ..., word_599
        words = [f"word_{i}" for i in range(600)]
        text = " ".join(words)

        result = chunk_text(text, chunk_size=500, overlap=100)
        assert len(result) >= 2

        # Last 100 words of chunk[0] should be first 100 words of chunk[1]
        chunk0_words = result[0].split()
        chunk1_words = result[1].split()
        assert chunk0_words[-100:] == chunk1_words[:100]

    def test_short_text_returns_single_chunk(self):
        """Text shorter than chunk_size should produce exactly one chunk."""
        text = "This is a short text with only a few words."
        result = chunk_text(text, chunk_size=500, overlap=100)
        assert len(result) == 1
        assert result[0] == text

    def test_empty_string_returns_empty_list(self):
        """Empty input should return an empty list, not raise an error."""
        result = chunk_text("", chunk_size=500, overlap=100)
        assert result == []

    def test_chunk_content_is_string(self):
        """Every chunk in the result should be a non-empty string."""
        text = " ".join(["hello"] * 700)
        result = chunk_text(text)
        for chunk in result:
            assert isinstance(chunk, str)
            assert len(chunk) > 0

    def test_custom_chunk_size_respected(self):
        """Chunks should not exceed the specified chunk_size in word count."""
        text = " ".join(["word"] * 1000)
        result = chunk_text(text, chunk_size=200, overlap=50)
        for chunk in result:
            word_count = len(chunk.split())
            assert word_count <= 200

    def test_single_word_text(self):
        """Edge case: single word input should return one chunk."""
        result = chunk_text("hello", chunk_size=500, overlap=100)
        assert len(result) == 1
        assert result[0] == "hello"


# ── extract_text_from_pdf tests ───────────────────────────────────────────────

class TestExtractTextFromPdf:

    def test_valid_pdf_returns_string(self, tmp_path):
        """
        A valid text-based PDF should return a non-empty string.
        We create a minimal PDF using reportlab (if available) or fpdf2.
        Falls back to a raw minimal PDF bytes if neither is installed.
        """
        import fitz  # PyMuPDF

        # Create a simple PDF in memory using PyMuPDF itself
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Operating Systems\nProcess Scheduling\nMemory Management")
        pdf_bytes = doc.tobytes()
        doc.close()

        result = extract_text_from_pdf(pdf_bytes)
        assert isinstance(result, str)
        assert "Operating Systems" in result
        assert len(result) > 10

    def test_empty_pdf_returns_empty_string(self):
        """
        A PDF with no text content (blank pages) should return an empty string.
        """
        import fitz

        # Create a PDF with a blank page — no text inserted
        doc = fitz.open()
        doc.new_page()
        pdf_bytes = doc.tobytes()
        doc.close()

        result = extract_text_from_pdf(pdf_bytes)
        # Result should be an empty string or very short whitespace
        assert isinstance(result, str)
        assert len(result.strip()) == 0

    def test_multipage_pdf_extracts_all_pages(self):
        """Text from all pages should be present in the extracted output."""
        import fitz

        doc = fitz.open()
        page1 = doc.new_page()
        page1.insert_text((50, 100), "Chapter 1: Introduction to Algorithms")
        page2 = doc.new_page()
        page2.insert_text((50, 100), "Chapter 2: Sorting and Searching")
        pdf_bytes = doc.tobytes()
        doc.close()

        result = extract_text_from_pdf(pdf_bytes)
        assert "Chapter 1" in result
        assert "Chapter 2" in result

    def test_invalid_bytes_raises_exception(self):
        """Invalid (non-PDF) bytes should raise an exception."""
        with pytest.raises(Exception):
            extract_text_from_pdf(b"this is not a pdf at all")
