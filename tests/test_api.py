"""
tests/test_api.py
-----------------
Integration tests for the FastAPI endpoints using TestClient.

Updated to support Multi-PDF functionality:
  - GET  /pdfs       → List uploaded PDFs
  - DELETE /pdfs     → Clear all PDFs
  - Multiple uploads → Chunks are accumulated
"""

import pytest
import fitz
from fastapi.testclient import TestClient
from unittest.mock import patch
from main import app, session

# TestClient lets us make HTTP requests to the app without running a real server
client = TestClient(app)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_pdf_bytes(text: str = "Operating Systems\n" * 20) -> bytes:
    """
    Create a minimal valid PDF with given text using PyMuPDF.
    Default text is repeated to ensure it passes the 100-character minimum.
    """
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 100), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def reset_session():
    """Reset global session state between tests to match Multi-PDF structure."""
    session["chunks"] = []
    session["pdf_names"] = []
    session["faiss_index"] = None
    session["embedder"] = None


# ── Mock LLM responses ────────────────────────────────────────────────────────

MOCK_PLAN = {
    "subject": "Operating Systems",
    "total_days": 3,
    "plan": [
        {"day": 1, "focus": "Process Scheduling", "duration": "2 hours",
         "subtopics": ["Round Robin", "FCFS"], "study_tip": "Draw timelines"},
    ]
}

MOCK_FLASHCARDS = {
    "flashcards": [
        {"id": 1, "front": "Semaphore", "back": "A synchronisation primitive."},
    ]
}

MOCK_QUIZ = {
    "quiz": [
        {"id": 1, "type": "mcq", "question": "What is FCFS?",
         "options": {"A": "First Come First Served", "B": "Fast CPU"},
         "correct_answer": "A", "explanation": "Simple algorithm."},
    ]
}


# ── Frontend Route ────────────────────────────────────────────────────────────

class TestFrontend:
    def test_index_returns_html(self):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


# ── PDF Management & Upload ───────────────────────────────────────────────────

class TestPdfManagement:
    def setup_method(self):
        reset_session()

    def test_upload_valid_pdf(self):
        """Uploading a valid PDF should return 200 and update session."""
        pdf = make_pdf_bytes("Hello World " * 20)
        response = client.post("/upload", files={"file": ("test.pdf", pdf, "application/pdf")})
        assert response.status_code == 200
        assert "test.pdf" in session["pdf_names"]
        assert len(session["chunks"]) > 0

    def test_duplicate_upload_rejected(self):
        """Uploading the same filename twice should return 409."""
        pdf = make_pdf_bytes("Some text content " * 20)
        client.post("/upload", files={"file": ("dup.pdf", pdf, "application/pdf")})
        response = client.post("/upload", files={"file": ("dup.pdf", pdf, "application/pdf")})
        assert response.status_code == 409

    def test_list_pdfs(self):
        """GET /pdfs should return the list of uploaded filenames."""
        session["pdf_names"] = ["a.pdf", "b.pdf"]
        response = client.get("/pdfs")
        assert response.status_code == 200
        assert response.json()["pdf_names"] == ["a.pdf", "b.pdf"]

    def test_clear_pdfs(self):
        """DELETE /pdfs should empty the session."""
        session["chunks"] = ["chunk1"]
        session["pdf_names"] = ["test.pdf"]
        response = client.delete("/pdfs")
        assert response.status_code == 200
        assert session["chunks"] == []
        assert session["pdf_names"] == []


# ── Generation Endpoints ──────────────────────────────────────────────────────

class TestGenerationEndpoints:
    def setup_method(self):
        reset_session()

    def _upload_helper(self):
        pdf = make_pdf_bytes("Revision content " * 30)
        client.post("/upload", files={"file": ("notes.pdf", pdf, "application/pdf")})

    def test_plan_with_upload(self):
        self._upload_helper()
        with patch("main.generate_revision_plan", return_value=MOCK_PLAN):
            response = client.post("/plan")
        assert response.status_code == 200
        assert "subject" in response.json()

    def test_flashcards_with_upload(self):
        self._upload_helper()
        with patch("main.generate_flashcards", return_value=MOCK_FLASHCARDS):
            response = client.post("/flashcards")
        assert response.status_code == 200
        assert "flashcards" in response.json()

    def test_quiz_with_upload(self):
        self._upload_helper()
        with patch("main.generate_quiz", return_value=MOCK_QUIZ):
            response = client.post("/quiz")
        assert response.status_code == 200
        assert "quiz" in response.json()
