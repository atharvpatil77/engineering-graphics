# Engineering Graphics AI

A research-grounded Retrieval-Augmented Generation (RAG) assistant designed for undergraduate Engineering Graphics curriculum (**ES-BTM101** / **ME111**).

The system integrates a curriculum-aligned knowledge base with a multi-stage neural retrieval pipeline and strict prompt-grounding constraints to generate accurate, step-by-step procedural answers with direct lecture slide attributions.

---

## Current Status & Capabilities

- **Knowledge Base:** **128 validated `KnowledgeUnit` records** spanning all 5 course modules (M1–M5) extracted from 7 official IIT Guwahati ME111 lecture courses.
- **P0 Diagram & Formula Enrichment:** 28 procedural KnowledgeUnits enriched with exact geometric radii formulas ($(r+R), \|r-R\|, (R-R_1)$), perpendicular bisector division rules, orthographic projection symbols ($a'b', ab, HT, VT, TL$), and standard sectioning hatching rules ($45^\circ$).
- **Multi-Stage Neural Retrieval:**
  - **First-Stage Dense Search:** 384-dimensional sentence-transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with SHA-256 corpus hash staleness detection.
  - **Hybrid Lexical Rescoring:** Orientation phrase alignment boosting ($\alpha = 0.18$) for orthogonal projection symmetry (HP vs VP).
  - **Second-Stage Cross-Encoder Reranking:** Neural cross-attention re-ranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) resolving sibling procedural ambiguities.
- **Measured Retrieval Benchmark (85 Gold Questions):**
  - **Recall@1:** **88.24%** (75/85)
  - **Recall@3:** **97.65%** (83/85)
  - **Recall@5:** **100.00%** (85/85)
  - **Mean Reciprocal Rank (MRR):** **0.9322**
- **Grounded Prompt Framework:**
  - **Prompt V1 (Production Default):** Sub-2s latency, high citation attribution (97.96%), and strict hallucination boundaries.
  - **Prompt Variant D (Experimental / Procedural):** Numbered procedural step enforcement and +14.1% higher grounding score.
- **Provider-Neutral LLM Architecture:** Direct lightweight REST client for Google Gemini (`gemini-3.5-flash-lite`, `gemini-2.5-flash`) with automatic rate-limit backoff alongside a deterministic `FakeLLMProvider` for offline testing.
- **Evaluation Infrastructure:** 85-question audited gold evaluation dataset and automated multi-dimensional answer evaluator (reference coverage, groundedness, procedural ordering, citation accuracy).
- **Test Suite:** 144 automated unit and integration tests passing cleanly.

---

## Quick Start

### 1. Environment Setup

```bash
# Clone repository and create a Python 3.11+ virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# Install project dependencies
pip install -r requirements.txt
```

### 2. Configuration

Copy the example environment template:

```bash
cp .env.example .env
```

To enable live Gemini generation, configure your API key in `.env` or in your terminal:

```env
EGAI_LLM_PROVIDER=gemini
EGAI_LLM_MODEL=gemini-3.5-flash-lite
EGAI_LLM_TIMEOUT=60
EGAI_API_KEY=your_gemini_api_key_here
```

*(If no API key is provided, the system runs automatically in **Mock Mode** using deterministic fake responses).*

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

### Example CLI Output:

```text
[RETRIEVAL PIPELINE]
Mode: Hybrid + Neural Cross-Encoder Reranker

[ANSWER]
To construct an ellipse by the focus-directrix method with eccentricity e < 1:
1. Draw directrix line AB and axis perpendicular to AB intersecting at C.
2. Mark focus F on the axis. Locate vertex V such that VF/VC = e (where e < 1).
3. At vertex V, erect a vertical perpendicular VE equal to VF. Join CE and extend.
4. Mark points 1, 2, 3... along the axis and erect vertical ordinates intersecting the extended line CE at 1', 2', 3'.
5. With focus F as centre and radius equal to 1-1', 2-2'..., strike arcs cutting the vertical ordinates to locate points on the ellipse.
6. Connect all points smoothly to complete the ellipse.

[SOURCES]
- Ellipse by Eccentricity (Focus-Directrix Method) (source=S3-B, page=26)
- Conic Sections and Eccentricity (source=S3-B, page=25)
- Classification of Conic Sections (source=S3-B, page=25)
```

---

## Rebuilding the Vector Embeddings

If KnowledgeUnits in `data/knowledge/` are modified, rebuild the vector index:

```bash
python -m engineering_graphics_ai.embeddings.build_index
```

The system automatically generates `embeddings.npy`, `metadata.json`, and `manifest.json` with an updated SHA-256 corpus hash. The retriever verifies this hash on startup to protect against stale retrieval.

---

## Running Automated Tests

Run the full test suite (144 tests):

```bash
# Set PYTHONPATH and execute pytest
pytest
```

---

## Curriculum Taxonomy & Knowledge Base Organization

The knowledge base in `data/knowledge/` is structured into the 5 core course modules:

| Module ID | Module Title | Source Lectures | KnowledgeUnits |
|:---:|:---|:---|:---:|
| **M1** | Geometrical Construction & Engineering Curves | IITG Lec 2, Lec 3 | 43 KUs |
| **M2** | Orthographic Projections of Points and Lines | IITG Lec 6 | 20 KUs |
| **M3** | Orthographic Projections of Planes | IITG Lec 8 | 12 KUs |
| **M4** | Projections of Solids | IITG Lec 10 | 27 KUs |
| **M5** | Sections of Solids & Isometric Projections | IITG Lec 11, Lec 15 | 26 KUs |

---

## Future Roadmap (Post-Core)

- [ ] **Interactive Visual Rendering:** Parametric 2D/3D Matplotlib and CadQuery SVG drawing generation directly from RAG procedural steps.
- [ ] **Web User Interface:** Interactive Streamlit / React student Q&A web portal.
- [ ] **Vision Model Grounding:** Multimodal diagram inspection and automated student sketch critique.
- [ ] **Knowledge Base Expansion (P1):** Additional solid tilting sequences and oblique sectioning details.
