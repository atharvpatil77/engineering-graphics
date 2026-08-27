"""Comprehensive retrieval evaluation on expanded 141-KU corpus against 85-question gold benchmark and supplemental Bhatt questions."""

import json
from pathlib import Path
from typing import Any

from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever

GOLD_FILE = Path("data/evaluation/gold_questions.jsonl")
BASELINE_EVAL_FILE = Path("data/evaluation/retrieval_eval_85_questions.json")
OUTPUT_EVAL_FILE = Path("data/evaluation/nd_bhatt_retrieval_eval_comparison.json")

SUPPLEMENTAL_BHATT_QUESTIONS = [
    {
        "id": "BHATT-001",
        "question": "Explain the step-by-step procedure for the lateral surface development of a right prism using the parallel-line method.",
        "expected_ids": ["KU-0129"],
        "target_concept": "Development of Prisms (Parallel-Line)"
    },
    {
        "id": "BHATT-002",
        "question": "How is the development of a truncated cylinder drawn using virtual generators and stretch-out circumference length?",
        "expected_ids": ["KU-0130"],
        "target_concept": "Development of Cylinders (Parallel-Line)"
    },
    {
        "id": "BHATT-003",
        "question": "What is the formula for the development sector angle of a right circular cone and how is the radial-line method applied?",
        "expected_ids": ["KU-0131"],
        "target_concept": "Development of Cones (Radial-Line θ = (R/L)*360)"
    },
    {
        "id": "BHATT-004",
        "question": "How do you find the true length of a pyramid slant edge to draw its radial lateral surface development?",
        "expected_ids": ["KU-0132"],
        "target_concept": "Development of Pyramids (Radial-Line)"
    },
    {
        "id": "BHATT-005",
        "question": "What is the definition of an involute of a circle and how are the tangent and normal constructed at any point on the curve?",
        "expected_ids": ["KU-0133"],
        "target_concept": "Involute of a Circle Construction"
    },
    {
        "id": "BHATT-006",
        "question": "Describe the construction of the involute of a square or regular polygon using successive vertex arc centers.",
        "expected_ids": ["KU-0134"],
        "target_concept": "Involute of Regular Polygons"
    },
    {
        "id": "BHATT-007",
        "question": "How are epicycloids and hypocycloids constructed when a generating circle rolls along a directing circle arc?",
        "expected_ids": ["KU-0135"],
        "target_concept": "Epicycloid and Hypocycloid Construction"
    },
    {
        "id": "BHATT-008",
        "question": "What is a cylindrical helix and how is its pitch defined and developed into a right triangle?",
        "expected_ids": ["KU-0136"],
        "target_concept": "Helix on Cylindrical Surface & Pitch"
    },
    {
        "id": "BHATT-009",
        "question": "How does the trapezoid method determine the true length and inclinations of a straight line using end-point distances?",
        "expected_ids": ["KU-0137"],
        "target_concept": "Trapezoid Method for True Length"
    },
    {
        "id": "BHATT-010",
        "question": "How do successive auxiliary planes determine the edge view and true shape of an oblique plane lamina?",
        "expected_ids": ["KU-0138"],
        "target_concept": "Double Auxiliary Planes for Oblique Plane"
    },
    {
        "id": "BHATT-011",
        "question": "When a pyramid or solid is freely suspended from a base corner, why does the line joining the suspension point to the center of gravity hang vertical?",
        "expected_ids": ["KU-0139"],
        "target_concept": "Projections of Freely Suspended Solids (CG at h/4)"
    },
    {
        "id": "BHATT-012",
        "question": "How is the cutting-plane method used to determine the line of intersection of two interpenetrating cylinders?",
        "expected_ids": ["KU-0140"],
        "target_concept": "Cutting-Plane Method for Surface Intersection"
    },
    {
        "id": "BHATT-013",
        "question": "What is the procedure for deducing missing lines and drawing the missing orthographic view from two given views?",
        "expected_ids": ["KU-0141"],
        "target_concept": "Missing Lines and Missing Views Deduction"
    }
]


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
            "id": q.get("id") or q.get("question_id"),
            "question": query,
            "expected_ids": list(expected),
            "retrieved_ids": retrieved_ids,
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


def run_full_benchmark():
    print("Loading gold 85 questions...")
    gold_questions = []
    with open(GOLD_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                gold_questions.append(json.loads(line))

    # Initialize retrievers
    print("Initializing Dense Retriever...")
    dense = KnowledgeRetriever()

    print("Initializing Reranker...")
    reranker = CrossEncoderReranker()

    print("Initializing Dense + Reranker...")
    dense_rerank = KnowledgeRetriever(reranker=reranker, rerank_depth=15)

    print("Initializing Hybrid Retriever...")
    hybrid = HybridKnowledgeRetriever(base_retriever=dense)

    print("Initializing Hybrid + Reranker...")
    hybrid_rerank = HybridKnowledgeRetriever(base_retriever=dense, reranker=reranker)

    # 1. Evaluate on 85 Gold Questions
    print("Evaluating Dense on 85 Gold questions...")
    dense_85 = evaluate_retriever_on_questions(dense, gold_questions, top_k=5)

    print("Evaluating Dense + Reranker on 85 Gold questions...")
    dense_rerank_85 = evaluate_retriever_on_questions(dense_rerank, gold_questions, top_k=5)

    print("Evaluating Hybrid on 85 Gold questions...")
    hybrid_85 = evaluate_retriever_on_questions(hybrid, gold_questions, top_k=5)

    print("Evaluating Hybrid + Reranker on 85 Gold questions...")
    hybrid_rerank_85 = evaluate_retriever_on_questions(hybrid_rerank, gold_questions, top_k=5)

    # 2. Evaluate on Supplemental Bhatt Benchmark
    print("Evaluating Supplemental Bhatt Questions...")
    bhatt_dense = evaluate_retriever_on_questions(dense, SUPPLEMENTAL_BHATT_QUESTIONS, top_k=5)
    bhatt_rerank = evaluate_retriever_on_questions(dense_rerank, SUPPLEMENTAL_BHATT_QUESTIONS, top_k=5)
    bhatt_hybrid = evaluate_retriever_on_questions(hybrid, SUPPLEMENTAL_BHATT_QUESTIONS, top_k=5)
    bhatt_hybrid_rerank = evaluate_retriever_on_questions(hybrid_rerank, SUPPLEMENTAL_BHATT_QUESTIONS, top_k=5)

    # Baseline metrics from 128-KU evaluation
    baseline_dense = {"recall@1": 0.90588, "recall@3": 0.97647, "recall@5": 0.98824, "mrr": 0.94412}
    baseline_rerank = {"recall@1": 0.91765, "recall@3": 0.97647, "recall@5": 0.98824, "mrr": 0.95000}

    # Failure Analysis on 85 questions
    failures_dense_top1 = [p for p in dense_85["per_question"] if not p["hit_top1"]]
    failures_rerank_top1 = [p for p in dense_rerank_85["per_question"] if not p["hit_top1"]]

    eval_summary = {
        "benchmark_timestamp": "2026-08-26T21:21:00Z",
        "corpus_info": {
            "baseline_ku_count": 128,
            "expanded_ku_count": 141,
            "new_bhatt_kus": 13,
            "enriched_kus": 8
        },
        "gold_85_metrics": {
            "baseline_128ku_dense": baseline_dense,
            "baseline_128ku_rerank": baseline_rerank,
            "expanded_141ku_dense": {
                "recall@1": dense_85["recall@1"],
                "recall@3": dense_85["recall@3"],
                "recall@5": dense_85["recall@5"],
                "mrr": dense_85["mrr"]
            },
            "expanded_141ku_dense_rerank": {
                "recall@1": dense_rerank_85["recall@1"],
                "recall@3": dense_rerank_85["recall@3"],
                "recall@5": dense_rerank_85["recall@5"],
                "mrr": dense_rerank_85["mrr"]
            },
            "expanded_141ku_hybrid": {
                "recall@1": hybrid_85["recall@1"],
                "recall@3": hybrid_85["recall@3"],
                "recall@5": hybrid_85["recall@5"],
                "mrr": hybrid_85["mrr"]
            },
            "expanded_141ku_hybrid_rerank": {
                "recall@1": hybrid_rerank_85["recall@1"],
                "recall@3": hybrid_rerank_85["recall@3"],
                "recall@5": hybrid_rerank_85["recall@5"],
                "mrr": hybrid_rerank_85["mrr"]
            }
        },
        "supplemental_bhatt_metrics": {
            "question_count": len(SUPPLEMENTAL_BHATT_QUESTIONS),
            "dense": {
                "recall@1": bhatt_dense["recall@1"],
                "recall@3": bhatt_dense["recall@3"],
                "recall@5": bhatt_dense["recall@5"],
                "mrr": bhatt_dense["mrr"]
            },
            "dense_rerank": {
                "recall@1": bhatt_rerank["recall@1"],
                "recall@3": bhatt_rerank["recall@3"],
                "recall@5": bhatt_rerank["recall@5"],
                "mrr": bhatt_rerank["mrr"]
            },
            "hybrid": {
                "recall@1": bhatt_hybrid["recall@1"],
                "recall@3": bhatt_hybrid["recall@3"],
                "recall@5": bhatt_hybrid["recall@5"],
                "mrr": bhatt_hybrid["mrr"]
            },
            "hybrid_rerank": {
                "recall@1": bhatt_hybrid_rerank["recall@1"],
                "recall@3": bhatt_hybrid_rerank["recall@3"],
                "recall@5": bhatt_hybrid_rerank["recall@5"],
                "mrr": bhatt_hybrid_rerank["mrr"]
            },
            "details": bhatt_rerank["per_question"]
        },
        "failures_analysis_dense": failures_dense_top1,
        "failures_analysis_rerank": failures_rerank_top1
    }

    with open(OUTPUT_EVAL_FILE, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    print("\n" + "="*50)
    print("85-QUESTION GOLD BENCHMARK RESULTS:")
    print(f"128-KU Baseline Dense:        Recall@1={baseline_dense['recall@1']:.4f}  Recall@3={baseline_dense['recall@3']:.4f}  Recall@5={baseline_dense['recall@5']:.4f}  MRR={baseline_dense['mrr']:.4f}")
    print(f"Expanded 141-KU Dense:        Recall@1={dense_85['recall@1']:.4f}  Recall@3={dense_85['recall@3']:.4f}  Recall@5={dense_85['recall@5']:.4f}  MRR={dense_85['mrr']:.4f}")
    print(f"Expanded 141-KU Dense+Rerank: Recall@1={dense_rerank_85['recall@1']:.4f}  Recall@3={dense_rerank_85['recall@3']:.4f}  Recall@5={dense_rerank_85['recall@5']:.4f}  MRR={dense_rerank_85['mrr']:.4f}")
    print(f"Expanded 141-KU Hybrid:       Recall@1={hybrid_85['recall@1']:.4f}  Recall@3={hybrid_85['recall@3']:.4f}  Recall@5={hybrid_85['recall@5']:.4f}  MRR={hybrid_85['mrr']:.4f}")
    print(f"Expanded 141-KU Hybrid+Rerank:Recall@1={hybrid_rerank_85['recall@1']:.4f}  Recall@3={hybrid_rerank_85['recall@3']:.4f}  Recall@5={hybrid_rerank_85['recall@5']:.4f}  MRR={hybrid_rerank_85['mrr']:.4f}")
    print("="*50)
    print("SUPPLEMENTAL BHATT BENCHMARK (13 Questions):")
    print(f"Bhatt Dense:                  Recall@1={bhatt_dense['recall@1']:.4f}  Recall@3={bhatt_dense['recall@3']:.4f}  Recall@5={bhatt_dense['recall@5']:.4f}  MRR={bhatt_dense['mrr']:.4f}")
    print(f"Bhatt Dense+Rerank:           Recall@1={bhatt_rerank['recall@1']:.4f}  Recall@3={bhatt_rerank['recall@3']:.4f}  Recall@5={bhatt_rerank['recall@5']:.4f}  MRR={bhatt_rerank['mrr']:.4f}")
    print(f"Bhatt Hybrid+Rerank:          Recall@1={bhatt_hybrid_rerank['recall@1']:.4f}  Recall@3={bhatt_hybrid_rerank['recall@3']:.4f}  Recall@5={bhatt_hybrid_rerank['recall@5']:.4f}  MRR={bhatt_hybrid_rerank['mrr']:.4f}")
    print("="*50)


if __name__ == "__main__":
    run_full_benchmark()
