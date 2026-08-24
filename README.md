# Engineering Graphics AI

A research-oriented prototype for evaluating how domain-specific retrieval and
model adaptation affect LLM performance on Engineering Graphics tasks (ES-BTM101).

## Current status

**Phase 4 complete — RAG pipeline with real LLM provider.**

The project includes:

- A typed, curriculum-aligned taxonomy for ES-BTM101 (5 modules, 31 topics)
- A validated two-document PDF-ingestion pipeline for IIT Guwahati ME111
  Lectures 2 and 10
- A hand-crafted knowledge base of 50 validated `KnowledgeUnit` records
- A sentence-transformer embedding index (`all-MiniLM-L6-v2`, 384-dim)
- A vector-similarity retriever with corpus-hash staleness detection
- A grounded RAG context builder and prompt builder (with injection-resistance
  and prompt versioning)
- A provider-neutral `RAGGenerator` and `LLMProvider` interface
- A **Google Gemini** REST provider (`GeminiProvider`) with retry and
  configurable timeout — no vendor SDK required
- A `FakeLLMProvider` for deterministic testing and credential-free local runs
- A CLI (`python -m engineering_graphics_ai.ask`) for end-to-end queries
- An evaluation schema (`RubricScores`, `ExperimentRecord`) ready for Phase 6

## Quick start

```bash
# 1. Create and activate a Python 3.11+ virtual environment.
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. Install dependencies.
pip install -r requirements.txt

# 3. Copy the example config and edit as needed.
cp .env.example .env

# 4. Run the test suite.
pytest

# 5. Run a query (mock provider — no API key needed).
python -m engineering_graphics_ai.ask "How do I divide a line into equal parts?"
```

## Using the real Gemini provider

1. Obtain a free API key at <https://aistudio.google.com/app/apikey>
2. Configure via `.env` or shell environment:

```env
EGAI_LLM_PROVIDER=gemini
EGAI_LLM_MODEL=gemini-2.0-flash
EGAI_LLM_TIMEOUT=60
EGAI_API_KEY=AIza...
```

**PowerShell one-liner:**

```powershell
$env:EGAI_LLM_PROVIDER="gemini"
$env:EGAI_LLM_MODEL="gemini-2.0-flash"
$env:EGAI_API_KEY="AIza..."
python -m engineering_graphics_ai.ask "How do I divide a line into equal parts?"
```

The provider retries automatically on HTTP 429 (rate limit) and transient
5xx errors (up to 3 total attempts with exponential back-off).

## LLM provider configuration

| `EGAI_LLM_PROVIDER` | Behaviour | Key required |
|---|---|---|
| `mock` (default) | Returns a fixed string; no network call | No |
| `gemini` | Calls Gemini Developer REST API | Yes — `EGAI_API_KEY` |

## Curriculum taxonomy

The taxonomy models the five ES-BTM101 modules with stable IDs
(`M1`–`M5`), official learning objectives, question types, and difficulty
levels. Cross-module capabilities (construction, visual reasoning, CAD, AR)
are classification labels for future data workflows.

## Source registry

`data/raw/source_registry.json` records 14 sources with explicit lifecycle,
license, and usage gates (`allowed_for_ingestion`, `allowed_for_training`,
`allowed_for_evaluation`). Only sources with `allowed_for_ingestion = true`
have been ingested; none are yet approved for training.

## PDF ingestion

Phase 2B-3 processes IIT Guwahati ME111 Lectures 2 and 10 into page-level
JSON records with provenance, text-quality diagnostics, and conservative
visual classification. Ingestion outputs are in
`data/processed/ingestion_prototype/`.

## Knowledge base

`data/knowledge/` holds 50 validated `KnowledgeUnit` JSONL records
(23 from Lecture 2, 27 from Lecture 10). Each unit carries full source
provenance, taxonomy classification, key concepts, procedure steps, and
common mistakes.

## Rebuilding the embedding index

```bash
python -m engineering_graphics_ai.embeddings.build_index
```

The retriever detects corpus changes via SHA-256 hash and raises an
actionable error if the index is stale.

## Data policy

Knowledge-base records are written for schema demonstration and test
coverage only. They are not a benchmark, training corpus, or authoritative
engineering reference. Add materials to `knowledge_base/` only with complete
provenance and an explicit licence review.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the staged roadmap.
