# Engineering Graphics AI

A research-oriented prototype for evaluating how domain-specific retrieval and later model adaptation affect LLM performance on Engineering Graphics tasks.

## Current status

**Phase 2B-3B complete:** the project includes a typed, curriculum-aligned taxonomy and a validated two-document PDF-ingestion prototype for ES-BTM101 — Engineering Graphics. The prototype preserves page-level provenance, extracted text, taxonomy-safe mappings, rendered-page references, deterministic text-quality diagnostics, and conservative visual classifications. It does not perform diagram understanding, retrieval, embeddings, or model inference; local OCR is an unavailable optional fallback.

## Curriculum taxonomy

The common classification system models the five course modules, stable module/topic/subtopic IDs, official learning objectives, standardized question types, and easy/medium/hard difficulty definitions. Cross-module capabilities (`problem_solving`, `construction`, `drawing_interpretation`, `visual_reasoning`, `cad`, and `augmented_reality`) are labels for future data and workflows, not extra syllabus modules.

It also distinguishes future knowledge-item classification, response behavior, visual reasoning, CAD, and AR labels. RAG, model integration, multimodal analysis, CAD automation, and AR integration are not implemented.

## Source registry

Phase 2B-1 records prospective and user-provided sources in [source_registry.json](data/raw/source_registry.json), with explicit source type, lifecycle, curriculum alignment, and usage status. It is not a document collection or knowledge base: no registry entry is collected, ingested, or approved for training, evaluation, or derivative content.

Phase 2B-2 provides audited source-specific collection locations under `data/raw/`, with source IDs, original URLs where applicable, collection dates, file types, and checksums for collected files.

Phase 2B-3A processes only the collected IIT Guwahati ME111 Lecture 2 and Lecture 10 PDFs. Its deterministic page-level outputs and quality report are in `data/processed/ingestion_prototype/`. The remaining collected documents have not been ingested.

## Quick start

1. Create and activate a Python 3.11+ virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and set values when an LLM provider is introduced.
4. Run the checks: `pytest`

## Data policy

Sample data is written for schema demonstration and test coverage only. It is not a benchmark, training corpus, or source of engineering standards. Add authoritative, licensed materials to `knowledge_base/` only with complete provenance metadata.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the staged roadmap.
