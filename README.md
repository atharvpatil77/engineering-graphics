# Engineering Graphics AI

A research-grounded Retrieval-Augmented Generation (RAG) assistant designed for undergraduate Engineering Graphics curriculum (**ES-BTM101** / **ME111**).

The system integrates a curriculum-aligned knowledge base with a multi-stage neural retrieval pipeline, strict prompt-grounding constraints, and an interactive CAD-styled workstation to generate step-by-step procedural answers with LaTeX math rendering and lecture slide provenance.

---

## Current Status & Architecture

- **Knowledge Base:** **141 validated `KnowledgeUnit` records** spanning all 5 course modules (M1–M5), extracted and audited from official lecture courses and standard engineering textbooks (BIS SP-46 compliant):
  - **M1 (Geometrical Construction & Curves):** 47 KUs
  - **M2 (Orthographic Projections of Points & Lines):** 21 KUs
  - **M3 (Orthographic Projections of Planes):** 13 KUs
  - **M4 (Projections of Solids):** 28 KUs
  - **M5 (Sections of Solids & Isometric Projections):** 32 KUs
- **Multi-Stage Neural Retrieval Pipeline:**
  - **Stage 1 (Dense Vector Search):** 384-dimensional sentence-transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with SHA-256 corpus hash validation on startup.
  - **Stage 2 (Hybrid Lexical & Precision Signals):** Lexical alignment boosting and domain-specific HP/VP orientation constraint filtering.
  - **Stage 3 (Neural Cross-Encoder Reranking):** Cross-attention re-ranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) resolving fine-grained procedural ambiguities.
- **Evaluation Benchmark:** 98-question audited gold evaluation benchmark (`gold_questions_98.jsonl`) and multi-dimensional answer-quality evaluation metrics (reference coverage, groundedness, procedural order, and citation accuracy).
- **Web Application & UI:**
  - **Backend:** FastAPI with typed REST endpoints (`/api/chat`, `/api/health`, `/api/topics`).
  - **Frontend:** Futuristic CAD/AI engineering workstation with real-time procedural step parsing and KaTeX LaTeX mathematical equation rendering.
- **LLM Provider Architecture:**
  - **Live Gemini Mode:** Direct lightweight REST client for Google Gemini (`gemini-3.6-flash`) with exponential retry backoff on transient HTTP errors (429, 5xx).
  - **Mock Mode:** Deterministic `FakeLLMProvider` for hermetic offline tests and credential-free evaluation.
- **Test Suite:** ~280 automated unit and integration tests passing cleanly across retrieval, reranking, precision signals, evaluation runners, and web services.

---

## Architecture Overview

```text
User Question
      │
      ▼
┌─────────────────────────────────────────────────────────────┐
│ FastAPI Web Service / CLI Layer                             │
│ (Domain Classifier & Input Validation)                      │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Multi-Stage Knowledge Retrieval Engine                      │
│ 1. Dense Vector Search (all-MiniLM-L6-v2, 384-dim)          │
│ 2. Hybrid Lexical Scoring & HP/VP Precision Signals         │
│ 3. Neural Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)  │
└─────────────────────────────┬───────────────────────────────┘
                              │ Top-K Chunks
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Grounded Prompt Builder & Context Synthesizer               │
│ (Lecture Attribution & Hallucination Boundary Enforcement)  │
└─────────────────────────────┬───────────────────────────────┘
                              │ Full Grounded Prompt
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ LLM Generation Layer                                        │
│ • Live: GeminiProvider (gemini-3.6-flash + retry backoff)   │
│ • Offline: FakeLLMProvider (hermetic tests)                 │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Web UI / Client Rendering                                   │
│ • KaTeX Mathematical Equation Rendering ($...$, $$...$$)    │
│ • Procedural Step Hierarchy (STEP 01, STEP 02...)           │
│ • Source Provenance Badges                                  │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Environment Setup

```bash
# Create and activate Python 3.11+ virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# Install project dependencies
pip install -r requirements.txt
```

### 2. Configuration

To enable live Gemini generation, configure your API key in `.env` or in your terminal:

```env
EGAI_LLM_PROVIDER=gemini
EGAI_LLM_MODEL=gemini-3.6-flash
EGAI_LLM_TIMEOUT=60
EGAI_API_KEY=your_gemini_api_key_here
```

*(If no API key is set or `EGAI_LLM_PROVIDER=mock`, the system runs in explicit Mock Mode using deterministic offline responses).*

### 3. Launch the Web Application

```bash
# Start the FastAPI server
uvicorn app.main:app --reload --port 8000
```

Open your browser at `http://localhost:8000` to access the AI Workstation.

---

## Command-Line Interface (CLI)

Ask grounded Engineering Graphics questions directly via the CLI:

```bash
# 1. Default Production Execution (Hybrid + Neural Cross-Encoder Reranker)
python -m engineering_graphics_ai.ask "How do I construct an ellipse by focus-directrix method?"

# 2. Dense-Only Baseline Retrieval
python -m engineering_graphics_ai.ask --dense "What are the characteristics of a line parallel to both HP and VP?"

# 3. Hybrid Lexical Retrieval (Dense + Orientation Phrase Boost)
python -m engineering_graphics_ai.ask --hybrid "If a line is perpendicular to HP and parallel to VP, how do its projections appear?"

# 4. Explicit Neural Cross-Encoder Reranker
python -m engineering_graphics_ai.ask --rerank "Explain how to determine the Horizontal Trace (HT) and Vertical Trace (VT) of a line."
```

---

## Rebuilding Vector Embeddings

If KnowledgeUnits in `data/knowledge/` are updated, rebuild the vector index:

```bash
python -m engineering_graphics_ai.embeddings.build_index
```

The system generates `embeddings.npy`, `metadata.json`, and `manifest.json` with an updated SHA-256 corpus hash that protects against stale index states.

---

## Running Automated Tests

Run the full test suite (~280 tests):

```bash
# Run pytest with PYTHONPATH configured
$env:PYTHONPATH="src;."; pytest -q
```
