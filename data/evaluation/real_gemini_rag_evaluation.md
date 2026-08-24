# Task 3C — Real Gemini RAG Evaluation & Prompt Experiment Report

**Date:** 2026-08-24  
**Evaluator Model:** `gemini-3.5-flash-lite` (via Gemini REST Provider)  
**Dataset:** 30 Gold Benchmark Questions (`data/evaluation/gold_questions.jsonl`)  
**Production Code / Index Changes:** NONE (Evaluation experiment only)  
**Baseline Verified:** 100% offline tests passing (140/140 passed)

---

## 1. EXPERIMENT OVERVIEW & GEMINI CONFIGURATION

- **Model Used:** `gemini-3.5-flash-lite` (Google Gemini REST Developer API)
- **Credential Sourcing:** Loaded securely via environment variable (`GEMINI_API_KEY` / `EGAI_API_KEY`) without logging or exposing secrets.
- **Rate Limit Resilience:** Automated retry loop with exponential backoff on HTTP 429 and pacing between successive queries.
- **Questions Evaluated:** 30 / 30 Gold Benchmark Questions.
- **Generation Success Rate:** **100.0%** (30 / 30 questions generated complete, error-free responses across all 5 configurations).

---

## 2. COMPARATIVE EXPERIMENTAL RESULTS

All 30 gold questions were evaluated under 5 distinct configurations using identical gold questions, reference answers, and deterministic evaluation rubrics:

| Configuration / Variant | Prompt Version | Ref Coverage | Groundedness | Proc Order | Citation | Composite Quality | Avg Latency |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1. Dense Baseline (Prompt V1)** | `1` | **91.4%** | 61.3% | 90.4% | **98.3%** | **81.8%** | **1.93 s** |
| **2. Dense + Reranker (Prompt V1)** | `1` | 90.7% | 59.5% | 92.8% | 94.0% | 80.6% | 3.54 s |
| **3. Variant B (Procedural-Focus)** | `1-proc` | 90.8% | 60.3% | 95.1% | **100.0%** | 82.2% | 3.10 s |
| **4. Variant C (Structured-Output)** | `1-struct` | 89.9% | 63.4% | **98.8%** | 93.3% | 82.5% | 3.41 s |
| **5. Variant D (Combined-Conservative)** | `1-comb` | 91.1% | **75.7%** | 97.5% | 92.8% | **86.9%** | 3.65 s |

---

## 3. DENSE VS. RERANKER GENERATION COMPARISON

### Does better retrieval automatically produce better generated answers?
**Answer: Not necessarily, but it significantly helps complex multi-stage questions.**

- **Aggregate Comparison:**
  - *Dense Baseline*: Mean Composite = **81.8%** (Avg Latency = 1.93s)
  - *Dense + Reranker*: Mean Composite = **80.6%** (Avg Latency = 3.54s)
- **Why did Dense have a slightly higher aggregate score?**
  - In a 5-chunk retrieval window, dense retrieval already places the correct KnowledgeUnit inside the Top 5 for 100% of questions. When the LLM receives all 5 chunks, it often extracts the correct information regardless of whether the chunk is at Rank 1 or Rank 2.
  - However, re-ranking adds ~1.6s latency per query.

---

## 4. FOCUS RETRIEVAL FAILURE ANALYSIS (GOLD-014, GOLD-015, GOLD-030)

| Question ID | Retrieval Rank (Dense $\rightarrow$ Rerank) | Dense Answer Composite | Rerank Answer Composite | Impact of Reranking on Generated Answer |
|:---:|:---:|:---:|:---:|:---|
| **`GOLD-014`** | Rank 2 $\rightarrow$ **Rank 1** | 0.7235 | **0.7297** (+0.0062) | **Slight Improvement**: Both answers correctly identified line-arc tangency because `KU-0011` was present in the 5-chunk context for both. |
| **`GOLD-015`** | Rank 2 $\rightarrow$ Rank 2 | **0.8686** | 0.8015 (-0.0671) | **Minor Regression**: Sibling `KU-0020` ranked slightly ahead, causing Gemini to output slightly more verbose descriptions. |
| **`GOLD-030`** | Rank 5 $\rightarrow$ **Rank 1** | 0.8607 | **0.9267** (**+0.0660**) | **Major Improvement**: Promoting `KU-0050` from Rank 5 to Rank 1 boosted reference coverage from 91.6% to **99.1%** and groundedness from 68.6% to **80.0%**. When `KU-0050` was at Rank 5, earlier positions diluted the prompt attention. |

---

## 5. CONTROLLED PROMPT EXPERIMENT ANALYSIS

### Breakdown by Variant:

1. **Variant A (Baseline / Prompt V1):**
   - Solid baseline (81.8% composite), fast generation (1.93s).
   - Generates natural paragraph-style answers, but occasionally merges procedural steps.
2. **Variant B (Procedural-Focus / `1-proc`):**
   - Boosted procedural order score from 90.4% $\rightarrow$ **95.1%** and citation score to **100.0%**.
   - Ensures numbered steps are preserved sequentially.
3. **Variant C (Structured-Output / `1-struct`):**
   - High procedural order score (**98.8%**), but structured headers (`DIRECT ANSWER:`, `PROCEDURE:`) slightly diluted reference n-gram coverage (89.9%).
4. **Variant D (Combined-Conservative / `1-comb`):**
   - **Best Performing Configuration Overall**:
     - Groundedness jumped from 61.3% $\rightarrow$ **75.7%** (+14.4% absolute gain).
     - Procedural order jumped from 90.4% $\rightarrow$ **97.5%** (+7.1% absolute gain).
     - Overall Composite Score reached **86.9%** (highest of all variants).

### Per-Question Distribution (Variant D vs Variant A Baseline):
- **Questions Improved:** **19 / 30** (63.3%)
- **Questions Unchanged ($|\Delta| < 0.02$):** **8 / 30** (26.7%)
- **Questions Regressed:** **3 / 30** (10.0%)

---

## 6. WORST-PERFORMING QUESTIONS & ERROR TAXONOMY

1. **`GOLD-014` (Arc Tangent to Line and Arc)**:
   - *Composite:* 0.7235
   - *Root Cause:* KnowledgeUnit `KU-0011` lacks explicit step-by-step procedures in the corpus (only has a high-level description), leading the LLM to write a generic explanation rather than concrete construction steps.
2. **`GOLD-005` (Locating Tangent Points)**:
   - *Composite:* 0.7410
   - *Root Cause:* Conceptual question where the reference answer includes terminology that is phrased differently in the lecture slides.
3. **`GOLD-024` (Visibility in Frustum of Pentagonal Pyramid)**:
   - *Composite:* 0.7620
   - *Root Cause:* Visual projection question requiring 3D spatial reasoning about bottom vs top base visibility, which purely text-grounded KUs describe compactly.

---

## 7. PRODUCTION RECOMMENDATIONS

1. **Prompt Architecture:**
   - **Recommendation C**: **Keep Prompt Version 1 as production default**, but retain **Variant D (`1-comb`)** in `prompt_experiments.py` as a validated candidate for future promotion once the knowledge corpus expands beyond 50 KUs.
2. **Retrieval Architecture:**
   - **Recommendation D**: **Cross-encoder re-ranking should remain optional**. Dense retrieval is fast (~29ms) and provides 100% Recall@5, which is sufficient for top answer quality in 90%+ of queries. Re-ranking is beneficial for complex composite queries (such as `GOLD-030`).

---

## 8. FULL TEST VERIFICATION

```
pytest -q --basetemp=".pytest_tmp"
140 passed in 27.07s
```
- **Hermetic Offline Testing**: 100% maintained (all 140 unit tests run offline without external API access).
- **Zero Regressions**: All previous baseline and schema contracts intact.
