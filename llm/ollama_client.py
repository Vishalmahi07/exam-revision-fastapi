"""
llm/ollama_client.py
--------------------
Handles all communication with the locally running Ollama LLM server.

Why Ollama?
  Ollama runs large language models (like LLaMA 3.2) entirely on the local
  machine via a simple HTTP API on localhost:11434. No API key, no internet
  connection, and no data ever leaves the user's device.

Why format="json"?
  Ollama's built-in JSON mode forces the model at the engine level to ONLY
  output valid JSON tokens. This is far more reliable than asking the model
  politely in the prompt — it's enforced by the tokenizer itself.

Flow:
  context (retrieved chunks) + task-specific prompt → Ollama (JSON mode) → JSON string → dict
"""

import ollama
import json
import re
from fastapi import HTTPException


def _chat(prompt: str, retries: int = 3) -> str:
    """
    Send a prompt to the local Ollama instance in JSON mode and return
    the raw response text. Retries up to `retries` times if the response
    is empty.

    Args:
        prompt:  Full prompt string including context and instructions.
        retries: Number of attempts before giving up.

    Returns:
        Raw text response from the LLM (guaranteed to be valid JSON by Ollama).

    Raises:
        HTTPException: If Ollama is unreachable or returns empty responses.
    """
    for attempt in range(retries):
        try:
            response = ollama.chat(
                model="llama3.2",
                messages=[{"role": "user", "content": prompt}],
                format="json",                    # ← Forces valid JSON output at engine level
                options={"num_predict": 4096}     # ← Prevents truncation for long responses
            )
            text = response.message.content
            if text and text.strip():
                return text
        except Exception as e:
            if attempt == retries - 1:
                raise HTTPException(
                    status_code=503,
                    detail=f"Ollama is not reachable. Make sure it's running: `ollama serve`. Error: {e}"
                )
    raise HTTPException(
        status_code=502,
        detail="Ollama returned an empty response after multiple attempts. Try again."
    )


def _parse_json(text: str) -> dict | list:
    """
    Parse a JSON string returned by the LLM.

    With format="json" enabled in Ollama, the response should always be
    valid JSON. This function still handles edge cases as a safety net:
      - Markdown code fences (in case of unexpected wrapping)
      - Bare JSON arrays instead of wrapped objects

    Args:
        text: Raw LLM response (should be valid JSON).

    Returns:
        Parsed Python dict or list.

    Raises:
        HTTPException: If the response cannot be parsed as JSON.
    """
    cleaned = text.strip()

    # Safety net 1: Strip markdown code fences (```json ... ```)
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Safety net 2: Try to parse directly
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Safety net 3: Extract first {...} object from text
    brace_match = re.search(r"(\{[\s\S]*\})", cleaned)
    if brace_match:
        try:
            return json.loads(brace_match.group(1))
        except json.JSONDecodeError:
            pass

    # Safety net 4: Extract first [...] array from text
    bracket_match = re.search(r"(\[[\s\S]*\])", cleaned)
    if bracket_match:
        try:
            return json.loads(bracket_match.group(1))
        except json.JSONDecodeError:
            pass

    raise HTTPException(
        status_code=500,
        detail=f"The LLM did not return valid JSON. Raw response snippet: {text[:300]!r}"
    )


def generate_revision_plan(context: str) -> dict:
    """
    Generate a structured day-by-day revision plan from retrieved note context.

    Args:
        context: Concatenated relevant chunks retrieved from FAISS.

    Returns:
        Dict with keys: subject, total_days, plan (list of day objects).
    """
    prompt = f"""You are an expert study coach. Based on the following study notes, create a structured revision plan.

STUDY NOTES:
{context}

You MUST respond with ONLY a valid JSON object in exactly this structure:
{{
  "subject": "subject name inferred from notes",
  "total_days": 7,
  "plan": [
    {{
      "day": 1,
      "focus": "main topic for this day",
      "duration": "2 hours",
      "subtopics": ["subtopic 1", "subtopic 2", "subtopic 3"],
      "study_tip": "one specific actionable tip for this day"
    }}
  ]
}}

Rules:
- total_days must be exactly 7
- plan must contain exactly total_days entries
- Do NOT include any text outside the JSON object"""

    return _parse_json(_chat(prompt))


def generate_flashcards(context: str) -> dict:
    """
    Generate study flashcards from retrieved note context.

    Args:
        context: Concatenated relevant chunks retrieved from FAISS.

    Returns:
        Dict with key: flashcards (list of card objects with id, front, back).
    """
    prompt = f"""You are an expert tutor. Based on the following study notes, create flashcards for key concepts.

STUDY NOTES:
{context}

You MUST respond with ONLY a valid JSON object in exactly this structure:
{{
  "flashcards": [
    {{
      "id": 1,
      "front": "term or concept — keep it short and clear",
      "back": "concise explanation in 2-3 sentences max"
    }}
  ]
}}

Rules:
- Generate between 10 and 15 flashcards
- Prioritise key terms, definitions, and core concepts
- Do NOT include any text outside the JSON object"""

    result = _parse_json(_chat(prompt))
    if isinstance(result, list):
        result = {"flashcards": result}
    return result


def generate_quiz(context: str) -> dict:
    """
    Generate a mixed quiz (MCQ + True/False) from retrieved note context.

    Args:
        context: Concatenated relevant chunks retrieved from FAISS.

    Returns:
        Dict with key: quiz (list of question objects).
    """
    prompt = f"""You are an expert examiner. Based on the following study notes, create a mixed quiz.

STUDY NOTES:
{context}

You MUST respond with ONLY a valid JSON object in exactly this structure:
{{
  "quiz": [
    {{
      "id": 1,
      "type": "mcq",
      "question": "question text here",
      "options": {{"A": "option text", "B": "option text", "C": "option text", "D": "option text"}},
      "correct_answer": "A",
      "explanation": "one sentence explanation"
    }},
    {{
      "id": 2,
      "type": "truefalse",
      "question": "True or False: statement here",
      "options": {{"A": "True", "B": "False"}},
      "correct_answer": "A",
      "explanation": "one sentence explanation"
    }}
  ]
}}

Rules:
- Generate exactly 10 questions: 7 MCQ and 3 True/False
- Keep explanations to 1 sentence
- Test understanding, not just recall
- Do NOT include any text outside the JSON object"""

    result = _parse_json(_chat(prompt))
    if isinstance(result, list):
        result = {"quiz": result}
    return result
