# Project Plan

## Research question

How much do domain-specific retrieval and model adaptation improve an LLM's performance on Engineering Graphics tasks?

## Phase 1 — Knowledge & Dataset

Build an authorized source register; preserve source, document, chapter, page, and topic metadata; expand balanced datasets; create topic-balanced splits; and manually review a versioned gold set.

**Exit criterion:** validated datasets and a reviewed gold set with no test-set leakage.

## Phase 2A — Curriculum Taxonomy

The ES-BTM101 five-module taxonomy is the shared classification contract for future knowledge-base records, datasets, evaluations, and digital-capability metadata. It defines stable IDs, question types, difficulty, knowledge classifications, and cross-module CAD/AR labels only.

**Exit criterion:** a validated taxonomy and compatible structured data records; no ingestion, RAG, model, or multimodal implementation.

## Phase 2B-1 — Source Registry

**Complete:** a controlled, typed source registry records intended sources, their taxonomy alignment, lifecycle state, and explicit usage conditions. Registration is not collection or permission to reuse content.

## Phase 2B-2 — Source Collection

**Complete:** approved raw source files and a machine-readable user-provided curriculum record are stored under `data/raw/` with audited collection metadata, source IDs, URLs where applicable, and checksums.

## Phase 2B-3 — Document Ingestion

**Phase 2B-3A and 2B-3B complete:** a two-document PDF-ingestion prototype processed IIT Guwahati ME111 Lectures 2 and 10 into page-level JSON/JSONL records with provenance, page numbers, extracted text, taxonomy-safe mappings, rendered-page references, deterministic text-quality diagnostics, and conservative visual classifications. An optional local OCR fallback reports unavailable in the current environment and never silently replaces original text. No retrieval, embeddings, vector database, model calls, or diagram understanding were introduced. Review the prototype before scaling to other collected documents.

## Phase 3 — Baseline LLM

Implement configurable provider adapters and record model/version, prompts, answers, timestamps, configuration, and rubric scores on the fixed test set.

## Phase 4 — RAG

Implement ingestion, chunking, embedding, retrieval, and optional reranking behind stable interfaces. Evaluate citation-aware answers on the unchanged test set.

## Phase 5 — Fine-tuning

First use error analysis to determine whether adaptation is justified. If it is, select an open-weight model and run the smallest practical LoRA/QLoRA experiment, documenting hardware, data, and limitations.

## Phase 6 — Evaluation

Compare base LLM, base LLM + RAG, fine-tuned LLM, and fine-tuned LLM + RAG when available. Score correctness, completeness, relevance, hallucination, procedural quality, terminology, and exam quality on a 1–5 rubric.

## Phase 7 — Drawing/Image Understanding

Define an image-analysis interface and curate licensed, labeled evaluation data after text benchmarks are stable.

## Phase 8 — Web Application

Build a small interface for answer modes, citations, feedback, document upload, and later drawing upload.

## Experiment record

Every run records model/version, prompt, dataset version, retrieval configuration, retrieved-document count, evaluation output, timestamp, and full configuration.
