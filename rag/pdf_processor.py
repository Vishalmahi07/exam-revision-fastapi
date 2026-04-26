"""
rag/pdf_processor.py
--------------------
Handles all PDF-related operations:
  1. Extracting raw text from an uploaded PDF using PyMuPDF
  2. Splitting that text into overlapping chunks for embedding

Why chunking?
  LLMs have a limited context window. We cannot send the entire PDF as a
  single prompt. We split the text into smaller chunks and retrieve only
  the most relevant ones (RAG approach).

Why overlapping chunks?
  A concept at the boundary between two chunks would be split and lost.
  An overlap of 100 words ensures boundary content appears in both chunks.
"""

import fitz  # PyMuPDF — imported as 'fitz' (legacy naming from the MuPDF library)
from typing import List


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract all readable text from a PDF given its raw bytes.

    Args:
        pdf_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        A single string containing all text extracted page by page.

    Notes:
        - fitz.open with stream + filetype works directly on bytes,
          no need to write the file to disk first.
        - Only works on text-based PDFs. Scanned/image PDFs return empty string.
    """
    # Open the PDF directly from bytes — avoids writing temp files to disk
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    full_text = ""
    for page in doc:
        # get_text() returns all plain text on the page as a string
        full_text += page.get_text()

    doc.close()
    return full_text.strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """
    Split a long text string into smaller overlapping word-based chunks.

    Args:
        text:       Full extracted text from the PDF.
        chunk_size: Number of words per chunk (default 500).
                    500 words ≈ ~2000 tokens, safe for embedding models.
        overlap:    Words shared between consecutive chunks (default 100).
                    Prevents information loss at chunk boundaries.

    Returns:
        List of text chunk strings.

    Chunking strategy:
        chunk 1 → words   0 to 499
        chunk 2 → words 400 to 899   ← overlaps 100 words with chunk 1
        chunk 3 → words 800 to 1299  ← overlaps 100 words with chunk 2
    """
    words = text.split()  # Split on whitespace to get word tokens
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])  # Rejoin words into a readable string
        chunks.append(chunk)
        # Move forward by (chunk_size - overlap) so next chunk reuses
        # the last 'overlap' words of the current chunk
        start += chunk_size - overlap

    return chunks
