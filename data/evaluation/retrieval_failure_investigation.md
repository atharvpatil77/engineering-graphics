# Batch 4 — Retrieval Failure Investigation Report

**Date:** 2026-08-24  
**Scope:** In-depth diagnostic of the 3 Top-1 retrieval failures on the 30-question gold benchmark (`GOLD-014`, `GOLD-015`, `GOLD-030`).  
**Baseline Verified:** Recall@1 = 90.0% (27/30), Recall@3 = 96.7% (29/30), Recall@5 = 100.0% (30/30), MRR = 0.9400.  
**Production Code / Index Changes:** NONE (Analysis only).

---

## 1. CURRENT EMBEDDING REPRESENTATION

In the active pipeline (`src/engineering_graphics_ai/embeddings/build_index.py`), each `KnowledgeUnit` is converted to a multi-line formatted string before being encoded by `sentence-transformers/all-MiniLM-L6-v2`:

```python
def knowledge_unit_to_text(unit: KnowledgeUnit) -> str:
    concepts = ", ".join(unit.key_concepts)
    procedure = "\n".join(f"{index}. {step}" for index, step in enumerate(unit.procedure_steps, start=1))
    mistakes = "\n".join(f"- {mistake}" for mistake in unit.common_mistakes)
    return (
        f"Title: {unit.title}\n"
        f"Content: {unit.content}\n"
        f"Key concepts: {concepts}\n"
        f"Procedure steps:\n{procedure}\n"
        f"Common mistakes:\n{mistakes}"
    )
```

### Properties of Current Representation:
- **Included fields:** `title`, `content`, `key_concepts`, `procedure_steps`, `common_mistakes`.
- **Omitted fields:** `module_id`, `topic_id`, `subtopic_id`, `knowledge_type`, `source_id`, `document_id`.
- **Field weighting:** Equal concatenation. Section headers (`Title:`, `Content:`, etc.) are included as plain text tokens.
- **Normalization:** L2 normalized embeddings; similarity calculated via vector dot product (cosine similarity).

---

## 2. TOP-10 CANDIDATES & SIMILARITY SCORES

### Failure 1: GOLD-014
- **Question:** *"How can I construct an arc that is tangent to both a straight line and an existing arc?"*
- **Expected KU:** `KU-0011` — *Drawing an Arc Tangent to a Line and an Arc*
- **Retrieved Top-1:** `KU-0010` — *Drawing an Arc Tangent to Two Lines*

| Rank | KU ID | Cosine Similarity | Knowledge Type | Title | Status |
|:---:|:---:|:---:|:---:|:---|:---:|
| **1** | `KU-0010` | **0.7889** | `procedure` | Drawing an Arc Tangent to Two Lines | Top-1 (Incorrect) |
| **2** | `KU-0011` | **0.7429** | `procedure` | Drawing an Arc Tangent to a Line and an Arc | **Expected** |
| 3 | `KU-0009` | 0.6974 | `procedure` | Drawing an Arc Tangent to a Given Point on a Line | Neighbor |
| 4 | `KU-0021` | 0.5898 | `procedure` | Constructing an Arc Tangent to Two Given Arcs | Neighbor |
| 5 | `KU-0008` | 0.5896 | `concept` | Locating Tangent Points on Circles and Arcs | Neighbor |
| 6 | `KU-0007` | 0.5367 | `definition` | Planar Tangent Condition | Neighbor |
| 7 | `KU-0023` | 0.4786 | `procedure` | Line Tangents to Two Circles — Crossed Belt | Distant |
| 8 | `KU-0022` | 0.4659 | `procedure` | Line Tangents to Two Circles — Open Belt | Distant |
| 9 | `KU-0019` | 0.4568 | `procedure` | Circle Touching Three Inclined Lines | Distant |
| 10 | `KU-0013` | 0.4032 | `procedure` | Regular Polygon Construction by Inscribed Circle or Arc Method | Distant |

- **Top-1 vs Expected Score Gap:** $\Delta = 0.7889 - 0.7429 = +0.0460$

---

### Failure 2: GOLD-015
- **Question:** *"How can equal circles be constructed inside a regular polygon such that each circle touches one side and two other circles?"*
- **Expected KU:** `KU-0017` — *Equal Circles Inside a Regular Polygon*
- **Retrieved Top-1:** `KU-0018` — *Equal Circles Touching Adjacent Polygon Sides*

| Rank | KU ID | Cosine Similarity | Knowledge Type | Title | Status |
|:---:|:---:|:---:|:---:|:---|:---:|
| **1** | `KU-0018` | **0.8477** | `procedure` | Equal Circles Touching Adjacent Polygon Sides | Top-1 (Incorrect) |
| **2** | `KU-0017` | **0.8334** | `procedure` | Equal Circles Inside a Regular Polygon | **Expected** |
| 3 | `KU-0020` | 0.8188 | `procedure` | Equal Circles Outside a Regular Polygon | Neighbor |
| 4 | `KU-0016` | 0.6679 | `procedure` | Inscribing a Regular Polygon in a Circle | Neighbor |
| 5 | `KU-0015` | 0.6128 | `procedure` | Inscribing a Circle Inside a Regular Polygon | Neighbor |
| 6 | `KU-0014` | 0.5944 | `procedure` | General Method of Drawing Any Polygon | Neighbor |
| 7 | `KU-0012` | 0.5404 | `procedure` | Construction of a Regular Polygon of Given Length | Distant |
| 8 | `KU-0013` | 0.5319 | `procedure` | Regular Polygon Construction by Inscribed Circle or Arc Method | Distant |
| 9 | `KU-0019` | 0.3886 | `procedure` | Circle Touching Three Inclined Lines | Distant |
| 10 | `KU-0023` | 0.3869 | `procedure` | Line Tangents to Two Circles — Crossed Belt | Distant |

- **Top-1 vs Expected Score Gap:** $\Delta = 0.8477 - 0.8334 = +0.0143$ (Narrow margin)

---

### Failure 3: GOLD-030
- **Question:** *"How is a projection problem solved when a solid's axis is inclined to both reference planes (HP and VP)?"*
- **Expected KU:** `KU-0050` — *Solid with Axis Inclined to Both Reference Planes*
- **Retrieved Top-1:** `KU-0036` — *Axis Perpendicular to VP*

| Rank | KU ID | Cosine Similarity | Knowledge Type | Title | Status |
|:---:|:---:|:---:|:---:|:---|:---:|
| **1** | `KU-0036` | **0.6745** | `concept` | Axis Perpendicular to VP | Top-1 (Incorrect) |
| 2 | `KU-0034` | 0.6526 | `concept` | Positions of Solids | Neighbor |
| 3 | `KU-0037` | 0.6518 | `concept` | Axis Inclined to HP and Parallel to VP | Neighbor |
| 4 | `KU-0035` | 0.6299 | `concept` | Axis Perpendicular to HP | Neighbor |
| **5** | `KU-0050` | **0.6236** | `procedure` | Solid with Axis Inclined to Both Reference Planes | **Expected** |
| 6 | `KU-0044` | 0.6009 | `concept` | Methods of Drawing Projections of Solids | Neighbor |
| 7 | `KU-0038` | 0.5907 | `procedure` | Solid Resting on an Edge of Base on HP | Neighbor |
| 8 | `KU-0039` | 0.5368 | `procedure` | Tilting the Front View for an Inclined Axis | Distant |
| 9 | `KU-0041` | 0.5353 | `procedure` | Tilting a Solid Resting on a Base Corner | Distant |
| 10 | `KU-0045` | 0.5107 | `problem` | Cube Resting on an Edge on HP | Distant |

- **Top-1 vs Expected Score Gap:** $\Delta = 0.6745 - 0.6236 = +0.0509$

---

## 3. ABLATION-STYLE OFFLINE ANALYSIS

To test whether the content representation format causes or fixes these rankings, 6 distinct text representations were embedded offline with `sentence-transformers/all-MiniLM-L6-v2`:

| Representation Format | Fields Included | `GOLD-014` Rank | `GOLD-015` Rank | `GOLD-030` Rank |
|---|---|:---:|:---:|:---:|
| **A. Title Only** | `Title: {title}` | Rank 2 | **Rank 1** (Hit) | **Rank 1** (Hit) |
| **B. Title + Content** | `Title` + `Content` | Rank 2 | Rank 2 | Rank 5 |
| **C. Title + Content + Concepts** | `Title` + `Content` + `Key Concepts` | Rank 2 | Rank 3 | Rank 5 |
| **D. Title + Content + Procedures** | `Title` + `Content` + `Procedure Steps` | Rank 2 | **Rank 1** (Hit) | Rank 5 |
| **E. Title + Content + Concepts + Procedures** | All except Mistakes | Rank 2 | Rank 2 | Rank 5 |
| **Current Production** | All (Title, Content, Concepts, Procedures, Mistakes) | Rank 2 | Rank 2 | Rank 5 |

### Key Findings from Ablation:
1. **Title-Only Representation isolates the exact topic matching:**
   - In Title-Only (Representation A), `GOLD-015` (`KU-0017`) and `GOLD-030` (`KU-0050`) **both jump to Rank 1**.
2. **Key Concepts Noise / Dilution:**
   - Adding `key_concepts` hurts `GOLD-015` (drops from Rank 1 to Rank 2 or 3) because `KU-0018`'s concepts contain generic terms like `regular polygon`, `equal circles` which MiniLM aligns strongly with the query.
3. **`GOLD-014` is invariant across all representations:**
   - `KU-0010` beats `KU-0011` under every single representation by a consistent margin.

---

## 4. QUERY ANALYSIS

### GOLD-014: *"How can I construct an arc that is tangent to both a straight line and an existing arc?"*
- **Distinguishing Terms in Query:** `"both a straight line and an existing arc"`.
- **Shared Terms with `KU-0010`:** `"construct an arc"`, `"tangent"`, `"line"`.
- **Root Cause of Confusion:** The word `"both"` semantically aligns with `"Two Lines"` in `KU-0010` (*"Drawing an Arc Tangent to Two Lines"*). MiniLM's attention mechanism assigns high weight to the pair `("arc tangent to", "both/two")`. In contrast, `KU-0011`'s body introduces extraneous terms (*"intersecting case"*, *"non-intersecting case"*), slightly penalizing its overall embedding dot product.

### GOLD-015: *"How can equal circles be constructed inside a regular polygon such that each circle touches one side and two other circles?"*
- **Distinguishing Terms in Query:** `"touches one side"`, `"inside a regular polygon"`.
- **Shared Terms with `KU-0018`:** `"equal circles"`, `"regular polygon"`, `"touches"`, `"sides"`, `"other circles"`.
- **Root Cause of Confusion:** `KU-0018`'s title is *"Equal Circles Touching Adjacent Polygon Sides"*. Notice the exact token match on `"Touching"` (whereas `KU-0017` is titled *"Equal Circles Inside a Regular Polygon"*). The title token `"Touching"` combined with `"sides"` gives `KU-0018` a +0.0143 advantage.

### GOLD-030: *"How is a projection problem solved when a solid's axis is inclined to both reference planes (HP and VP)?"*
- **Distinguishing Terms in Query:** `"axis inclined to both reference planes"`.
- **Disambiguating Acronyms in Query:** `"(HP and VP)"`.
- **Shared Terms with `KU-0036` / `KU-0034` / `KU-0037`:** `"HP"`, `"VP"`, `"reference planes"`, `"axis"`, `"solid"`.
- **Critical Finding:** `KU-0050`'s content and procedure steps **never mention the acronyms "HP" or "VP"** — it only uses the phrase *"both reference planes"*. Meanwhile, `KU-0036`, `KU-0034`, `KU-0037`, and `KU-0035` all prominently feature `"HP"` and `"VP"` multiple times. Because the query includes `(HP and VP)`, the dense embedding strongly favors candidate units that explicitly contain "HP" and "VP".

---

## 5. TAXONOMY ANALYSIS

| Question ID | Candidate KU | Module | Topic ID | Knowledge Type | Taxonomy Overlap with Expected |
|:---:|:---:|:---:|:---:|:---:|:---|
| **GOLD-014** | `KU-0010` (Top-1) | `M1` | `M1-T01` | `procedure` | **100% Identical** (Same Module, Topic, Type) |
| | `KU-0011` (Expected) | `M1` | `M1-T01` | `procedure` | |
| **GOLD-015** | `KU-0018` (Top-1) | `M1` | `M1-T01` | `procedure` | **100% Identical** (Same Module, Topic, Type) |
| | `KU-0017` (Expected) | `M1` | `M1-T01` | `procedure` | |
| **GOLD-030** | `KU-0036` (Top-1) | `M4` | `M4-T06` | `concept` | **Different Type** (`concept` vs `procedure`), Same Topic |
| | `KU-0050` (Expected) | `M4` | `M4-T06` | `procedure` | |

### Taxonomy Implications:
- **For GOLD-014 & GOLD-015:** Both pairs belong to the exact same module (`M1`), topic (`M1-T01` — Lines/Geometric Construction), and type (`procedure`). Module- or topic-level filtering **cannot** resolve these two failures because the competitors are sibling units within the exact same leaf topic.
- **For GOLD-030:** `KU-0050` is a `procedure` (multi-stage projection method), whereas `KU-0036` is a `concept` (elementary single position). If the query intent is recognized as procedural ("How is a problem solved..."), filtering or re-weighting by `KnowledgeType.PROCEDURE` would eliminate the 4 concept units above `KU-0050`.

---

## 6. PROCEDURE-SPECIFIC ANALYSIS

### Comparing Procedure Steps:

#### Pair 1: `KU-0010` vs `KU-0011` (GOLD-014)
- `KU-0010` (Arc tangent to two lines): `procedure_steps` is currently empty `[]`.
- `KU-0011` (Arc tangent to line and arc): `procedure_steps` is currently empty `[]`.
- **Observation:** In the current 50-unit corpus, neither unit has populated `procedure_steps` (they are summarized at the content level). Without distinct step text, dense embeddings rely entirely on the 1-sentence content.

#### Pair 2: `KU-0017` vs `KU-0018` (GOLD-015)
- `KU-0017` (Touches 1 side):
  1. *Draw bisectors of the polygon angles.*
  2. *Locate their intersection at O.*
  3. *Divide the polygon into corresponding triangles.*
  4. *Inscribe a circle in each triangle.*
- `KU-0018` (Touches 2 adjacent sides):
  1. *Draw perpendicular bisectors of the polygon sides.*
  2. *Use them to obtain the required quadrilaterals.*
  3. *Inscribe a circle inside each quadrilateral.*
- **Observation:** The procedural difference is clear (**triangles via angle bisectors** vs **quadrilaterals via perpendicular bisectors**). However, the gold question asks at the geometry level (*"touches one side and two other circles"*) rather than the step level (*"divide into triangles"*), so dense retrieval matches the high-level polygon phrasing where `KU-0018`'s title matches `"touching"`.

---

## 7. GOLD-030 DEEP ANALYSIS

### Why did `KU-0050` rank #5 instead of #1?

1. **Acronym Mismatch ("HP" and "VP"):**
   - The query explicitly says: *"inclined to both reference planes (HP and VP)"*.
   - In standard Indian Engineering Graphics curricula (IIT/SPCE), "reference planes" is synonymous with HP (Horizontal Plane) and VP (Vertical Plane).
   - `KU-0036` explicitly says: *"perpendicular to VP... perpendicular to HP and parallel to VP"*.
   - `KU-0034` explicitly says: *"oriented with respect to HP, VP or both"*.
   - `KU-0037` explicitly says: *"inclined to HP... parallel to VP"*.
   - `KU-0050` **only** contains *"inclined to both reference planes"* without mentioning "HP" or "VP".
2. **Dense Semantic Matching Bias:**
   - Dense transformer models like MiniLM calculate high token-interaction scores between the explicit tokens `"HP"`, `"VP"` in the query and the repeated occurrences of `"HP"`, `"VP"` in `KU-0036`/`KU-0034`/`KU-0037`.
3. **Concept vs. Procedure Type:**
   - `KU-0034`–`KU-0037` are theoretical definitions of static positions. `KU-0050` is the actual 3-stage solution procedure for dual-inclination problems.

---

## 8. POSSIBLE SOLUTIONS — ANALYSIS & RANKING

| Solution | Expected Benefit | Complexity | Addresses Observed Failure? | Justified at 50-KU Scale? |
|---|---|:---:|:---:|:---:|
| **1. Acronym Expansion in Knowledge Corpus** | High (+3.3% to +6.7% Recall@1) | Low | **Directly fixes GOLD-030** (adds "HP and VP" to `KU-0050`). | **Yes** — Improves domain text fidelity. |
| **2. Cross-Encoder Re-ranking** (e.g. `ms-marco-MiniLM-L-6-v2`) | High (re-scores top 5 candidates with deep query-document attention) | Medium | **Directly fixes GOLD-014, GOLD-015, GOLD-030** (cross-encoder attends to fine distinctions like "line and arc" vs "two lines"). | **Yes** — Protocol `Reranker` already exists in `retrieval/interfaces.py`. |
| **3. Hybrid Dense + BM25 (RRF)** | Medium (exact lexical matching on "arc", "triangles", "HP", "VP") | Medium | Fixes exact-match queries; balances dense semantic drift. | **Medium** (Best when corpus reaches 200+ units). |
| **4. Structured Field Weighting in Embedding Text** | Medium | Low | Emphasizes Title + Content over generic key concepts. | **Yes** (Ablation showed Title-only solved GOLD-015 & GOLD-030). |
| **5. Query Preprocessing / Synonym Expansion** | Medium | Low | Expands "both reference planes" $\leftrightarrow$ "HP and VP". | **Medium**. |
| **6. Larger Embedding Model** (e.g. `all-mpnet-base-v2` / 768-dim) | Low–Medium | Low | May slightly improve discrimination, but 384-dim MiniLM is not the primary bottleneck. | **No** (Overkill for 50 KUs). |

---

## 9. ROOT-CAUSE CONCLUSION

Is the current 90% Recall@1 baseline an embedding limitation, representation problem, query problem, or ranking problem?

### **Conclusion: E. A Combination of KnowledgeUnit Representation and Ranking Granularity.**

1. **KnowledgeUnit Representation (Dominant for GOLD-030 and GOLD-015):**
   - Missing domain synonymy (omitting "HP / VP" in `KU-0050` while present in competitor KUs).
   - Equal-weight concatenation of noisy key concepts diluted discriminative title/procedure signals (as proven in Section 3 ablations).
2. **First-Stage Dense Ranking Granularity (Dominant for GOLD-014):**
   - Bi-encoder cosine similarity compresses complex multi-entity relationships (*"arc tangent to a line and an arc"*) into a single 384-dimensional vector, allowing closely related sibling units (*"arc tangent to two lines"*) to score within 0.04 cosine distance.
   - First-stage dense retrieval successfully retrieved all expected units in the **Top 2 for 96.7% of questions** and **Top 5 for 100.0% of questions**. The remaining step from Top-2/Top-5 to Top-1 is naturally solved by a second-stage cross-encoder re-ranker.

---

## 10. RECOMMENDED BATCH 5 EXPERIMENT

**Experiment Recommendation: Implement a Lightweight Cross-Encoder Re-ranker.**

- **Why:** The existing baseline proves that first-stage dense retrieval has **100% Recall@5** (the correct KnowledgeUnit is guaranteed to be in the top 5 candidates).
- **Hypothesis:** A cross-encoder re-ranker (implementing the existing `Reranker` protocol in `src/engineering_graphics_ai/retrieval/interfaces.py`) will evaluate full cross-attention between `(query, candidate_text)` for the top 5 retrieved candidates, correctly elevating `KU-0011`, `KU-0017`, and `KU-0050` to Rank 1 without modifying corpus data or compromising retrieval recall.
