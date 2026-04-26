/**
 * static/app.js
 * -------------
 * Frontend JavaScript for the Exam Revision Assistant.
 *
 * Responsibilities:
 *   - Handle PDF file selection and upload to FastAPI backend (/upload)
 *   - Display the running list of indexed PDFs with a Clear All option
 *   - Call generation endpoints (/plan, /flashcards, /quiz)
 *   - Render revision plan cards, flashcard navigator, and interactive quiz
 *   - Manage tab switching and loading overlay
 *
 * Multi-PDF behaviour:
 *   Each upload is sent individually. The backend ACCUMULATES chunks
 *   from all uploads into one shared FAISS index. This file keeps the
 *   UI in sync by refreshing the PDF list after every upload or clear.
 */

// ── State ─────────────────────────────────────────────────────────────────────
const state = {
  flashcards: [],
  fcIndex: 0,
  fcFlipped: false,
  quiz: [],
  quizIndex: 0,
  score: 0,
  answered: [],
};


// ── DOM References ────────────────────────────────────────────────────────────
const uploadZone      = document.getElementById("uploadZone");
const pdfInput        = document.getElementById("pdfInput");
const uploadBtn       = document.getElementById("uploadBtn");
const fileInfo        = document.getElementById("fileInfo");
const uploadStatus    = document.getElementById("uploadStatus");
const generateSection = document.getElementById("generateSection");
const resultsSection  = document.getElementById("resultsSection");
const loadingOverlay  = document.getElementById("loadingOverlay");
const loadingMsg      = document.getElementById("loadingMsg");
const pdfListSection  = document.getElementById("pdfListSection");
const pdfList         = document.getElementById("pdfList");
const chunkSummary    = document.getElementById("chunkSummary");
const clearBtn        = document.getElementById("clearBtn");


// ── Loading Helpers ───────────────────────────────────────────────────────────

function showLoading(msg = "Processing...") {
  loadingMsg.textContent = msg;
  loadingOverlay.classList.remove("hidden");
}

function hideLoading() {
  loadingOverlay.classList.add("hidden");
}


// ── Upload Zone Interactions ──────────────────────────────────────────────────

uploadZone.addEventListener("click", () => pdfInput.click());

pdfInput.addEventListener("change", (e) => {
  const files = Array.from(e.target.files);
  if (!files.length) return;
  fileInfo.innerHTML = files.map(f => `📄 ${f.name}`).join("<br>");
  fileInfo.classList.remove("hidden");
  uploadBtn.disabled = false;
});

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("dragover");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragover"));
uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("dragover");
  const pdfs = Array.from(e.dataTransfer.files).filter(f => f.name.endsWith(".pdf"));
  if (pdfs.length) {
    const dt = new DataTransfer();
    pdfs.forEach(f => dt.items.add(f));
    pdfInput.files = dt.files;
    fileInfo.innerHTML = pdfs.map(f => `📄 ${f.name}`).join("<br>");
    fileInfo.classList.remove("hidden");
    uploadBtn.disabled = false;
  }
});


// ── PDF Upload ────────────────────────────────────────────────────────────────

uploadBtn.addEventListener("click", async () => {
  const files = Array.from(pdfInput.files);
  if (!files.length) return;

  uploadBtn.disabled = true;
  let lastPdfNames = [];
  let lastTotalChunks = 0;
  let successCount = 0;
  const skipped = [];
  const failed = [];

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    showLoading(`Uploading ${i + 1} of ${files.length}: "${file.name}"...`);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res  = await fetch("/upload", { method: "POST", body: formData });
      const data = await res.json();

      if (res.status === 409) {
        skipped.push(file.name);
        continue;
      }
      if (!res.ok) {
        failed.push(`${file.name}: ${data.detail || "unknown error"}`);
        continue;
      }

      successCount++;
      lastPdfNames    = data.pdf_names;
      lastTotalChunks = data.total_chunks;

    } catch (err) {
      failed.push(`${file.name}: network error`);
    }
  }

  hideLoading();

  // Build summary status
  const parts = [];
  if (successCount > 0) parts.push(`✅ ${successCount} PDF${successCount > 1 ? "s" : ""} indexed`);
  if (skipped.length)   parts.push(`⚠️ ${skipped.length} already indexed (skipped)`);
  if (failed.length)    parts.push(`❌ ${failed.length} failed`);
  showStatus(parts.join(" · "), successCount > 0 ? "success" : "error");

  if (lastPdfNames.length > 0) {
    renderPdfList(lastPdfNames, lastTotalChunks);
    generateSection.classList.remove("hidden");
    resultsSection.classList.remove("hidden");
  }

  // Reset file picker
  pdfInput.value = "";
  fileInfo.classList.add("hidden");
  uploadBtn.disabled = true;
});


// ── PDF List Rendering ────────────────────────────────────────────────────────

/**
 * Render the list of indexed PDFs and show/hide the list panel accordingly.
 * @param {string[]} names        - Array of PDF filenames
 * @param {number}   totalChunks  - Total chunk count across all PDFs
 */
function renderPdfList(names, totalChunks) {
  if (!names || names.length === 0) {
    pdfListSection.classList.add("hidden");
    generateSection.classList.add("hidden");
    resultsSection.classList.add("hidden");
    return;
  }

  pdfListSection.classList.remove("hidden");

  pdfList.innerHTML = names
    .map((name, i) => `
      <li class="pdf-item">
        <span class="pdf-item-icon">📄</span>
        <span class="pdf-item-name">${name}</span>
        <span class="pdf-item-badge">#${i + 1}</span>
      </li>`)
    .join("");

  chunkSummary.textContent = `${totalChunks} total chunks indexed across ${names.length} PDF${names.length > 1 ? "s" : ""}`;
}


// ── Clear All PDFs ────────────────────────────────────────────────────────────

clearBtn.addEventListener("click", async () => {
  if (!confirm("Clear all indexed PDFs? This will reset the entire knowledge base.")) return;

  showLoading("Clearing all PDFs...");
  try {
    const res  = await fetch("/pdfs", { method: "DELETE" });
    const data = await res.json();

    showStatus(`🗑 ${data.message}`, "success");
    renderPdfList([], 0); // Hide the list + generate sections

    // Reset results sections
    document.getElementById("planContent").innerHTML    = `<div class="placeholder-msg">Click "Revision Plan" to generate your study schedule.</div>`;
    document.getElementById("flashContent").innerHTML   = `<div class="placeholder-msg">Click "Flashcards" to generate study cards.</div>`;
    document.getElementById("quizContent").innerHTML    = `<div class="placeholder-msg">Click "Quiz" to generate questions.</div>`;

  } catch (err) {
    showStatus("❌ Failed to clear PDFs. Is the server running?", "error");
  } finally {
    hideLoading();
  }
});


// ── Status Message ────────────────────────────────────────────────────────────

function showStatus(msg, type) {
  uploadStatus.textContent = msg;
  uploadStatus.className = `status-msg ${type}`;
  uploadStatus.classList.remove("hidden");
}


// ── Tab Switching ─────────────────────────────────────────────────────────────

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
  });
});


// ── Revision Plan ─────────────────────────────────────────────────────────────

document.getElementById("planBtn").addEventListener("click", async () => {
  showLoading("Generating revision plan via RAG + Ollama...");
  switchTab("plan");

  try {
    const res  = await fetch("/plan", { method: "POST" });
    const data = await res.json();
    if (!res.ok) { showTabError("planContent", data.detail); return; }
    renderPlan(data);
  } catch (err) {
    showTabError("planContent", "Failed to generate plan. Is Ollama running?");
  } finally {
    hideLoading();
  }
});

function renderPlan(data) {
  const el   = document.getElementById("planContent");
  const plan = data.plan || [];

  let html = `<h3 style="margin-bottom:1rem;color:#1F3864;">${data.subject || "Revision Plan"} — ${data.total_days || plan.length}-Day Plan</h3>`;
  plan.forEach(day => {
    const pills = (day.subtopics || []).map(t => `<span class="pill">${t}</span>`).join("");
    html += `
      <div class="day-card">
        <div class="day-label">Day ${day.day}</div>
        <div class="day-title">${day.focus}</div>
        <div class="day-meta">⏱ ${day.duration || ""}</div>
        <div class="topic-pills">${pills}</div>
        ${day.study_tip ? `<div class="day-tip">💡 ${day.study_tip}</div>` : ""}
      </div>`;
  });
  el.innerHTML = html;
}


// ── Flashcards ────────────────────────────────────────────────────────────────

document.getElementById("flashBtn").addEventListener("click", async () => {
  showLoading("Generating flashcards via RAG + Ollama...");
  switchTab("flashcards");

  try {
    const res  = await fetch("/flashcards", { method: "POST" });
    const data = await res.json();
    if (!res.ok) { showTabError("flashContent", data.detail); return; }

    state.flashcards = data.flashcards || [];
    state.fcIndex    = 0;
    state.fcFlipped  = false;
    renderFlashcard();
  } catch (err) {
    showTabError("flashContent", "Failed to generate flashcards. Is Ollama running?");
  } finally {
    hideLoading();
  }
});

function renderFlashcard() {
  const el    = document.getElementById("flashContent");
  const cards = state.flashcards;
  if (!cards.length) { el.innerHTML = `<div class="placeholder-msg">No flashcards generated.</div>`; return; }

  const card      = cards[state.fcIndex];
  const pct       = ((state.fcIndex + 1) / cards.length * 100).toFixed(0);
  const sideLabel = state.fcFlipped ? "Explanation" : "Concept";
  const text      = state.fcFlipped ? card.back : card.front;
  const hint      = state.fcFlipped ? "" : `<div class="fc-hint">Click card to reveal answer</div>`;
  const cardClass = state.fcFlipped ? "flashcard flipped" : "flashcard";

  el.innerHTML = `
    <div class="fc-wrapper">
      <div class="fc-counter">Card ${state.fcIndex + 1} of ${cards.length}</div>
      <div class="fc-progress"><div class="fc-progress-bar" style="width:${pct}%"></div></div>
      <div class="${cardClass}" id="fcCard">
        <div class="fc-side-label">${sideLabel}</div>
        <div class="fc-text">${text}</div>
        ${hint}
      </div>
      <div class="fc-nav">
        <button class="btn" onclick="prevCard()" ${state.fcIndex === 0 ? "disabled" : ""}>← Previous</button>
        <button class="btn" onclick="flipCard()">
          ${state.fcFlipped ? "🙈 Hide" : "👁 Reveal"}
        </button>
        <button class="btn" onclick="nextCard()" ${state.fcIndex === cards.length - 1 ? "disabled" : ""}>Next →</button>
      </div>
    </div>`;
}

function flipCard()  { state.fcFlipped = !state.fcFlipped; renderFlashcard(); }
function nextCard()  { if (state.fcIndex < state.flashcards.length - 1) { state.fcIndex++; state.fcFlipped = false; renderFlashcard(); } }
function prevCard()  { if (state.fcIndex > 0) { state.fcIndex--; state.fcFlipped = false; renderFlashcard(); } }


// ── Quiz ──────────────────────────────────────────────────────────────────────

document.getElementById("quizBtn").addEventListener("click", async () => {
  showLoading("Generating quiz via RAG + Ollama...");
  switchTab("quiz");

  try {
    const res  = await fetch("/quiz", { method: "POST" });
    const data = await res.json();
    if (!res.ok) { showTabError("quizContent", data.detail); return; }

    state.quiz      = data.quiz || [];
    state.quizIndex = 0;
    state.score     = 0;
    state.answered  = new Array(state.quiz.length).fill(null);
    renderQuestion();
  } catch (err) {
    showTabError("quizContent", "Failed to generate quiz. Is Ollama running?");
  } finally {
    hideLoading();
  }
});

function renderQuestion() {
  const el        = document.getElementById("quizContent");
  const questions = state.quiz;

  if (state.quizIndex >= questions.length) { renderScore(); return; }

  const q          = questions[state.quizIndex];
  const isAnswered = state.answered[state.quizIndex] !== null;

  const dots = questions.map((_, i) => {
    const cls = i < state.quizIndex ? "q-dot done" : i === state.quizIndex ? "q-dot current" : "q-dot";
    return `<div class="${cls}"></div>`;
  }).join("");

  const options = Object.entries(q.options || {}).map(([key, val]) => {
    let cls = "option";
    if (isAnswered) {
      cls += " locked";
      if (key === q.correct_answer) cls += " correct";
      else if (key === state.answered[state.quizIndex]) cls += " wrong";
    }
    return `<div class="${cls}" onclick="selectAnswer('${key}')">
      <span class="option-letter">${key}</span>
      <span>${val}</span>
    </div>`;
  }).join("");

  const typeCls   = q.type === "mcq" ? "mcq" : "tf";
  const typeLabel = q.type === "mcq" ? "Multiple Choice" : "True / False";

  el.innerHTML = `
    <div class="quiz-progress">${dots}</div>
    <div class="quiz-card">
      <div class="quiz-type ${typeCls}">● ${typeLabel}</div>
      <div class="quiz-question">Q${q.id}. ${q.question}</div>
      ${options}
      ${isAnswered ? `<div class="explanation">💡 ${q.explanation}</div>` : ""}
    </div>
    ${isAnswered ? `<div class="quiz-next"><button class="btn btn-next" onclick="nextQuestion()">Next →</button></div>` : ""}`;
}

function selectAnswer(letter) {
  const idx = state.quizIndex;
  if (state.answered[idx] !== null) return;
  state.answered[idx] = letter;
  if (letter === state.quiz[idx].correct_answer) state.score++;
  renderQuestion();
}

function nextQuestion() { state.quizIndex++; renderQuestion(); }

function renderScore() {
  const total = state.quiz.length;
  const pct   = Math.round((state.score / total) * 100);
  const msg   = pct >= 80 ? "🎉 Excellent work! You are well prepared."
               : pct >= 60 ? "👍 Good effort! Review the questions you missed."
               : "📖 Keep studying — you'll get there!";

  document.getElementById("quizContent").innerHTML = `
    <div class="score-card">
      <div class="score-big">${state.score}/${total}</div>
      <div class="score-pct">${pct}% correct</div>
      <div class="score-msg">${msg}</div>
      <button class="btn btn-retry" onclick="retryQuiz()">🔄 Retry Quiz</button>
    </div>`;
}

function retryQuiz() {
  state.quizIndex = 0;
  state.score     = 0;
  state.answered  = new Array(state.quiz.length).fill(null);
  renderQuestion();
}


// ── Utility Helpers ───────────────────────────────────────────────────────────

function switchTab(name) {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".tab-content").forEach(c => c.classList.toggle("active", c.id === `tab-${name}`));
}

function showTabError(containerId, msg) {
  document.getElementById(containerId).innerHTML =
    `<div class="placeholder-msg" style="color:#b22222;">❌ ${msg}</div>`;
}


// ── On Page Load: Sync PDF list with server state ─────────────────────────────
// In case the user refreshes the page while the server still has PDFs indexed,
// we fetch the current state and restore the UI accordingly.
(async () => {
  try {
    const res  = await fetch("/pdfs");
    const data = await res.json();
    if (data.pdf_names && data.pdf_names.length > 0) {
      renderPdfList(data.pdf_names, data.total_chunks);
      generateSection.classList.remove("hidden");
      resultsSection.classList.remove("hidden");
    }
  } catch (_) { /* server might not be ready yet, silently ignore */ }
})();
