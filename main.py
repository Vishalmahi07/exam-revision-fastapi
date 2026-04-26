"""
main.py
-------
FastAPI backend for the Exam Revision Assistant.

Architecture:
  - This file defines all API endpoints (routes).
  - The RAG pipeline (PDF processing, embedding, retrieval) lives in rag/
  - LLM communication lives in llm/
  - The HTML frontend lives in templates/index.html
  - Static assets (CSS, JS) live in static/

Endpoints:
  POST   /upload     → Process uploaded PDF, merge into shared FAISS index
  GET    /pdfs       → List all uploaded PDF filenames
  DELETE /pdfs       → Clear all uploaded PDFs and reset the index
  POST   /plan       → Generate revision plan using RAG + Ollama
  POST   /flashcards → Generate flashcards using RAG + Ollama
  POST   /quiz       → Generate quiz using RAG + Ollama
  GET    /           → Serve the main HTML frontend
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import JSONResponse

from rag.pdf_processor import extract_text_from_pdf, chunk_text
from rag.embedder import load_embedder, build_faiss_index
from rag.retriever import get_context_for_topic
from llm.ollama_client import generate_revision_plan, generate_flashcards, generate_quiz

# ── App Initialization ────────────────────────────────────────────────────────

app = FastAPI(
    title="Exam Revision Assistant API",
    description="RAG-powered study assistant that generates revision plans, flashcards, and quizzes from PDF notes.",
    version="1.0.0"
)

# Mount static folder for CSS and JS files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Jinja2 templates for serving the HTML frontend
templates = Jinja2Templates(directory="templates")

# ── In-Memory Session State ───────────────────────────────────────────────────
# Accumulates data across multiple PDF uploads.
# Each new PDF's chunks are MERGED into the existing pool and the FAISS index
# is rebuilt from scratch over all chunks combined.
session = {
    "chunks": [],         # Accumulated text chunks from ALL uploaded PDFs
    "pdf_names": [],      # Filenames of all uploaded PDFs (for display)
    "faiss_index": None,  # FAISS index built over ALL accumulated chunks
    "embedder": None,     # SentenceTransformer model (loaded once, reused)
}


# ── Frontend Route ────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    """Serve the main HTML frontend page."""
    return templates.TemplateResponse(request, "index.html")


# ── PDF Upload & Indexing ─────────────────────────────────────────────────────

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Accept a PDF upload, extract text, chunk it, and MERGE into the shared FAISS index.

    Unlike single-PDF mode, this endpoint accumulates chunks across uploads:
      - New chunks are APPENDED to the existing chunk pool
      - The FAISS index is REBUILT over all chunks combined
      - Duplicate filenames are rejected to prevent re-indexing the same file

    Returns:
        JSON with success message, new chunk count, and total chunk count.
    """
    # Step 1: Validate file type
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Step 2: Prevent duplicate uploads of the same filename
    if file.filename in session["pdf_names"]:
        raise HTTPException(
            status_code=409,
            detail=f"'{file.filename}' has already been uploaded. Remove it first or upload a different PDF."
        )

    # Step 3: Read the uploaded file bytes
    pdf_bytes = await file.read()

    # Step 4: Extract text from PDF
    raw_text = extract_text_from_pdf(pdf_bytes)

    # Step 5: Guard against empty/scanned PDFs
    if len(raw_text.strip()) < 100:
        raise HTTPException(
            status_code=422,
            detail="PDF contains very little readable text. Please use a text-based PDF."
        )

    # Step 6: Chunk the new PDF's text (500 words, 100-word overlap)
    new_chunks = chunk_text(raw_text, chunk_size=500, overlap=100)

    # Step 7: Merge new chunks into the accumulated pool
    session["chunks"].extend(new_chunks)
    session["pdf_names"].append(file.filename)

    # Step 8: Load embedder once (reused across all uploads)
    if session["embedder"] is None:
        session["embedder"] = load_embedder()

    # Step 9: Rebuild FAISS index over ALL accumulated chunks
    index, _ = build_faiss_index(session["chunks"], session["embedder"])
    session["faiss_index"] = index

    total_chunks = len(session["chunks"])
    return {
        "message": f"'{file.filename}' indexed successfully. {len(new_chunks)} new chunks added.",
        "new_chunks": len(new_chunks),
        "total_chunks": total_chunks,
        "pdf_count": len(session["pdf_names"]),
        "pdf_names": session["pdf_names"],
    }


# ── PDF Management Endpoints ──────────────────────────────────────────────────

@app.get("/pdfs")
async def list_pdfs():
    """Return the list of all currently uploaded PDF filenames and stats."""
    return {
        "pdf_names": session["pdf_names"],
        "pdf_count": len(session["pdf_names"]),
        "total_chunks": len(session["chunks"]),
    }


@app.delete("/pdfs")
async def clear_pdfs():
    """
    Clear all uploaded PDFs and reset the session completely.
    The embedder model is kept loaded to avoid reloading on next upload.
    """
    session["chunks"] = []
    session["pdf_names"] = []
    session["faiss_index"] = None
    return {"message": "All PDFs cleared. You can start uploading fresh documents."}


# ── Generation Endpoints ──────────────────────────────────────────────────────

@app.post("/plan")
async def get_revision_plan():
    """
    Generate a structured revision plan from ALL currently indexed PDFs.

    Uses RAG:
      - Query: "main topics chapters overview structure"
      - Retrieves top-5 relevant chunks from the combined FAISS index
      - Sends context to Ollama to generate a JSON revision plan

    Returns:
        JSON revision plan with subject, total_days, and per-day details.
    """
    if not session["chunks"]:
        raise HTTPException(status_code=400, detail="No PDFs indexed. Please upload at least one PDF first.")

    context = get_context_for_topic(
        "main topics chapters overview structure",
        session["chunks"],
        session["faiss_index"],
        session["embedder"]
    )

    plan = generate_revision_plan(context)
    return JSONResponse(content=plan)


@app.post("/flashcards")
async def get_flashcards():
    """
    Generate flashcards from ALL currently indexed PDFs.

    Uses RAG:
      - Query: "key terms definitions concepts vocabulary"
      - Retrieves top-5 relevant chunks from the combined FAISS index
      - Sends context to Ollama to generate 12-15 JSON flashcards

    Returns:
        JSON with a list of flashcard objects (id, front, back).
    """
    if not session["chunks"]:
        raise HTTPException(status_code=400, detail="No PDFs indexed. Please upload at least one PDF first.")

    context = get_context_for_topic(
        "key terms definitions concepts vocabulary",
        session["chunks"],
        session["faiss_index"],
        session["embedder"]
    )

    cards = generate_flashcards(context)
    return JSONResponse(content=cards)


@app.post("/quiz")
async def get_quiz():
    """
    Generate a mixed quiz from ALL currently indexed PDFs.

    Uses RAG:
      - Query: "important facts questions answers exam topics"
      - Retrieves top-5 relevant chunks from the combined FAISS index
      - Sends context to Ollama to generate 10 mixed questions (MCQ + T/F)

    Returns:
        JSON with a list of quiz question objects including correct answers
        and explanations.
    """
    if not session["chunks"]:
        raise HTTPException(status_code=400, detail="No PDFs indexed. Please upload at least one PDF first.")

    context = get_context_for_topic(
        "important facts questions answers exam topics",
        session["chunks"],
        session["faiss_index"],
        session["embedder"]
    )

    quiz = generate_quiz(context)
    return JSONResponse(content=quiz)
