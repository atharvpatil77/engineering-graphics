"""Comprehensive Task 12D benchmark evaluation and calibration experiment across 85, 13, and 98 question sets."""

import json
from pathlib import Path
from typing import Any

from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever

EVAL_DIR = Path("data/evaluation")
AUDITED_85_FILE = EVAL_DIR / "gold_questions.jsonl"
BHATT_13_FILE = EVAL_DIR / "bhatt_gold_questions.jsonl"
MASTER_98_FILE = EVAL_DIR / "gold_questions_98.jsonl"
OUTPUT_FILE = EVAL_DIR / "task12d_retrieval_comparison.json"


def evaluate_retriever_on_questions(retriever: Any, questions: list[dict], top_k: int = 5) -> dict:
    r1, r3, r5, reciprocal_ranks = 0, 0, 0, []
    per_question_results = []

    for q in questions:
        query = q["question"]
        expected = set(q.get("expected_knowledge_unit_ids", q.get("expected_ids", [])))
        if not expected and "expected_ku" in q:
            expected = {q["expected_ku"]}

        results = retriever.search(query, limit=top_k)
        retrieved_ids = [r.id for r in results]

        rank = None
        for idx, r_id in enumerate(retrieved_ids, start=1):
            if r_id in expected:
                rank = idx
                break

        if rank == 1:
            r1 += 1
            r3 += 1
            r5 += 1
            reciprocal_ranks.append(1.0)
        elif rank and rank <= 3:
            r3 += 1
            r5 += 1
            reciprocal_ranks.append(1.0 / rank)
        elif rank and rank <= 5:
            r5 += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        per_question_results.append({
            "id": q.get("question_id") or q.get("id"),
            "question": query,
            "expected_ids": list(expected),
            "retrieved_ids": retrieved_ids,
            "top1_id": retrieved_ids[0] if retrieved_ids else None,
            "rank": rank,
            "hit_top1": rank == 1,
            "hit_top3": bool(rank and rank <= 3),
            "hit_top5": bool(rank and rank <= 5)
        })

    n = len(questions)
    return {
        "total_questions": n,
        "recall@1": round(r1 / n, 5),
        "recall@3": round(r3 / n, 5),
        "recall@5": round(r5 / n, 5),
        "mrr": round(sum(reciprocal_ranks) / n, 5),
        "per_question": per_question_results
    }


def run_benchmarks():
    print("Loading benchmark questions...")
    with open(AUDITED_85_FILE, "r", encoding="utf-8") as f:
        q85 = [json.loads(line) for line in f if line.strip()]
    with open(BHATT_13_FILE, "r", encoding="utf-8") as f:
        q13 = [json.loads(line) for line in f if line.strip()]
    with open(MASTER_98_FILE, "r", encoding="utf-8") as f:
        q98 = [json.loads(line) for line in f if line.strip()]

    print("Initializing Retrievers...")
    dense = KnowledgeRetriever()
    reranker = CrossEncoderReranker()
    dense_rerank = KnowledgeRetriever(reranker=reranker, rerank_depth=15)
    hybrid = HybridKnowledgeRetriever(base_retriever=dense, alpha=0.18)
    hybrid_rerank = HybridKnowledgeRetriever(base_retriever=dense, reranker=reranker, alpha=0.18, candidate_depth=15)

    # 1. Evaluate on Audited 85 Questions
    print("Evaluating Audited 85-question benchmark...")
    e85_dense = evaluate_retriever_on_questions(dense, q85)
    e85_dense_rerank = evaluate_retriever_on_questions(dense_rerank, q85)
    e85_hybrid = evaluate_retriever_on_questions(hybrid, q85)
    e85_hybrid_rerank = evaluate_retriever_on_questions(hybrid_rerank, q85)

    # 2. Evaluate on 13 Bhatt Questions
    print("Evaluating 13-question Bhatt benchmark...")
    e13_dense = evaluate_retriever_on_questions(dense, q13)
    e13_dense_rerank = evaluate_retriever_on_questions(dense_rerank, q13)
    e13_hybrid = evaluate_retriever_on_questions(hybrid, q13)
    e13_hybrid_rerank = evaluate_retriever_on_questions(hybrid_rerank, q13)

    # 3. Evaluate on 98 Master Questions
    print("Evaluating 98-question Master benchmark...")
    e98_dense = evaluate_retriever_on_questions(dense, q98)
    e98_dense_rerank = evaluate_retriever_on_questions(dense_rerank, q98)
    e98_hybrid = evaluate_retriever_on_questions(hybrid, q98)
    e98_hybrid_rerank = evaluate_retriever_on_questions(hybrid_rerank, q98)

    # 4. Calibration Grid Experiment on 98 questions
    print("Running Calibration Grid Experiment on 98 questions...")
    calibration_results = []

    # Try different alphas and candidate depths for hybrid + reranker
    for a in [0.12, 0.18, 0.24]:
        for depth in [10, 15, 20]:
            h_r = HybridKnowledgeRetriever(base_retriever=dense, reranker=reranker, alpha=a, candidate_depth=depth)
            res = evaluate_retriever_on_questions(h_r, q98)
            calibration_results.append({
                "configuration": f"Hybrid (alpha={a}, depth={depth}) + CrossEncoder",
                "recall@1": res["recall@1"],
                "recall@3": res["recall@3"],
                "recall@5": res["recall@5"],
                "mrr": res["mrr"]
            })

    # Baseline 128-KU metrics
    baseline_dense = {"recall@1": 0.90588, "recall@3": 0.97647, "recall@5": 0.98824, "mrr": 0.94412}
    baseline_rerank = {"recall@1": 0.91765, "recall@3": 0.97647, "recall@5": 0.98824, "mrr": 0.95000}

    # Failure Categorization on 98 Master questions (using Hybrid + Reranker)
    failures_98 = []
    for p in e98_hybrid_rerank["per_question"]:
        if not p["hit_top1"]:
            qid = p["id"]
            # Classify category
            if qid in ["GOLD-068", "GOLD-069"]:
                category = "New-KU Semantic Density Competition (Definition vs Rich Development KU)"
                explanation = "Query asks for general solid definition/comparison; new Bhatt development KUs (KU-0129/KU-0130) rank higher due to rich geometry terminology."
            elif qid in ["GOLD-049", "GOLD-050", "GOLD-060", "GOLD-061", "GOLD-062"]:
                category = "HP/VP Symmetric Orientation Collision"
                explanation = "Dense embedding vector overlaps with symmetric coordinate inversions (parallel to HP vs parallel to VP)."
            elif qid in ["GOLD-009", "GOLD-013", "GOLD-014", "GOLD-015"]:
                category = "Sibling Procedure Confusion"
                explanation = "Closely related geometric construction variants (semicircle polygon vs general arc polygon, inscribed circle vs tangent circle)."
            elif qid in ["GOLD-081", "GOLD-082"]:
                category = "Overview vs Specific Scale Confusion"
                explanation = "Isometric scale construction (KU-0117) vs Isometric scale derivation (KU-0116)."
            else:
                category = "True Retrieval Ambiguity / Lexical Overlap"
                explanation = "Multiple KUs share dense lexical overlap across technical definitions."

            failures_98.append({
                "question_id": qid,
                "question": p["question"],
                "expected_ids": p["expected_ids"],
                "retrieved_top1": p["top1_id"],
                "rank_of_expected": p["rank"],
                "failure_category": category,
                "explanation": explanation
            })

    output_payload = {
        "timestamp": "2026-08-26T22:00:00Z",
        "baseline_128ku": {
            "dense": baseline_dense,
            "dense_plus_reranker": baseline_rerank
        },
        "audited_85_metrics": {
            "dense": {"recall@1": e85_dense["recall@1"], "recall@3": e85_dense["recall@3"], "recall@5": e85_dense["recall@5"], "mrr": e85_dense["mrr"]},
            "dense_plus_reranker": {"recall@1": e85_dense_rerank["recall@1"], "recall@3": e85_dense_rerank["recall@3"], "recall@5": e85_dense_rerank["recall@5"], "mrr": e85_dense_rerank["mrr"]},
            "hybrid": {"recall@1": e85_hybrid["recall@1"], "recall@3": e85_hybrid["recall@3"], "recall@5": e85_hybrid["recall@5"], "mrr": e85_hybrid["mrr"]},
            "hybrid_plus_reranker": {"recall@1": e85_hybrid_rerank["recall@1"], "recall@3": e85_hybrid_rerank["recall@3"], "recall@5": e85_hybrid_rerank["recall@5"], "mrr": e85_hybrid_rerank["mrr"]}
        },
        "bhatt_13_metrics": {
            "dense": {"recall@1": e13_dense["recall@1"], "recall@3": e13_dense["recall@3"], "recall@5": e13_dense["recall@5"], "mrr": e13_dense["mrr"]},
            "dense_plus_reranker": {"recall@1": e13_dense_rerank["recall@1"], "recall@3": e13_dense_rerank["recall@3"], "recall@5": e13_dense_rerank["recall@5"], "mrr": e13_dense_rerank["mrr"]},
            "hybrid": {"recall@1": e13_hybrid["recall@1"], "recall@3": e13_hybrid["recall@3"], "recall@5": e13_hybrid["recall@5"], "mrr": e13_hybrid["mrr"]},
            "hybrid_plus_reranker": {"recall@1": e13_hybrid_rerank["recall@1"], "recall@3": e13_hybrid_rerank["recall@3"], "recall@5": e13_hybrid_rerank["recall@5"], "mrr": e13_hybrid_rerank["mrr"]}
        },
        "master_98_metrics": {
            "dense": {"recall@1": e98_dense["recall@1"], "recall@3": e98_dense["recall@3"], "recall@5": e98_dense["recall@5"], "mrr": e98_dense["mrr"]},
            "dense_plus_reranker": {"recall@1": e98_dense_rerank["recall@1"], "recall@3": e98_dense_rerank["recall@3"], "recall@5": e98_dense_rerank["recall@5"], "mrr": e98_dense_rerank["mrr"]},
            "hybrid": {"recall@1": e98_hybrid["recall@1"], "recall@3": e98_hybrid["recall@3"], "recall@5": e98_hybrid["recall@5"], "mrr": e98_hybrid["mrr"]},
            "hybrid_plus_reranker": {"recall@1": e98_hybrid_rerank["recall@1"], "recall@3": e98_hybrid_rerank["recall@3"], "recall@5": e98_hybrid_rerank["recall@5"], "mrr": e98_hybrid_rerank["mrr"]}
        },
        "calibration_experiments": calibration_results,
        "failures_classification_98": failures_98
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print("\n" + "="*70)
    print("TASK 12D BENCHMARK REPORT:")
    print(f"Audited 85 Gold Dense+Rerank:   R@1={e85_dense_rerank['recall@1']:.4f}  R@3={e85_dense_rerank['recall@3']:.4f}  R@5={e85_dense_rerank['recall@5']:.4f}  MRR={e85_dense_rerank['mrr']:.4f}")
    print(f"Audited 85 Gold Hybrid+Rerank:  R@1={e85_hybrid_rerank['recall@1']:.4f}  R@3={e85_hybrid_rerank['recall@3']:.4f}  R@5={e85_hybrid_rerank['recall@5']:.4f}  MRR={e85_hybrid_rerank['mrr']:.4f}")
    print(f"Bhatt 13 Supplemental:          R@1={e13_hybrid_rerank['recall@1']:.4f}  R@3={e13_hybrid_rerank['recall@3']:.4f}  R@5={e13_hybrid_rerank['recall@5']:.4f}  MRR={e13_hybrid_rerank['mrr']:.4f}")
    print(f"Master 98 Benchmark Dense:      R@1={e98_dense['recall@1']:.4f}  R@3={e98_dense['recall@3']:.4f}  R@5={e98_dense['recall@5']:.4f}  MRR={e98_dense['mrr']:.4f}")
    print(f"Master 98 Benchmark Hybrid:     R@1={e98_hybrid['recall@1']:.4f}  R@3={e98_hybrid['recall@3']:.4f}  R@5={e98_hybrid['recall@5']:.4f}  MRR={e98_hybrid['mrr']:.4f}")
    print(f"Master 98 Benchmark Hyb+Rerank: R@1={e98_hybrid_rerank['recall@1']:.4f}  R@3={e98_hybrid_rerank['recall@3']:.4f}  R@5={e98_hybrid_rerank['recall@5']:.4f}  MRR={e98_hybrid_rerank['mrr']:.4f}")
    print("="*70)


if __name__ == "__main__":
    run_benchmarks()
