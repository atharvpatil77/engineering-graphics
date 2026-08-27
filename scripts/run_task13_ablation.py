"""Task 13 — Ablation evaluation for retrieval precision signals.

Runs 6 configurations on the 98-question master benchmark and reports
Recall@1, Recall@3, Recall@5, MRR, and failure count for each.

Configurations:
  A: Current baseline (no precision signals)
  B: Orientation signal only
  C: Intent signal only
  D: Object-relation signal only
  E: Specificity signal only
  F: All signals combined
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Ensure src is on path
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from engineering_graphics_ai.evaluation.runner import load_gold_questions, run_evaluation
from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_98 = PROJECT_ROOT / "data" / "evaluation" / "gold_questions_98.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "evaluation" / "task13_ablation_results.json"


CONFIGS: dict[str, dict[str, bool]] = {
    "A_baseline": {
        "precision_signals": False,
    },
    "B_orientation_only": {
        "precision_signals": True,
        "precision_config": {
            "enable_orientation": True,
            "enable_intent": False,
            "enable_object_relation": False,
            "enable_specificity": False,
        },
    },
    "C_intent_only": {
        "precision_signals": True,
        "precision_config": {
            "enable_orientation": False,
            "enable_intent": True,
            "enable_object_relation": False,
            "enable_specificity": False,
        },
    },
    "D_object_relation_only": {
        "precision_signals": True,
        "precision_config": {
            "enable_orientation": False,
            "enable_intent": False,
            "enable_object_relation": True,
            "enable_specificity": False,
        },
    },
    "E_specificity_only": {
        "precision_signals": True,
        "precision_config": {
            "enable_orientation": False,
            "enable_intent": False,
            "enable_object_relation": False,
            "enable_specificity": True,
        },
    },
    "F_combined": {
        "precision_signals": True,
        "precision_config": {
            "enable_orientation": True,
            "enable_intent": True,
            "enable_object_relation": True,
            "enable_specificity": True,
        },
    },
}


def run_ablation():
    """Run all ablation configurations and save results."""
    print("=" * 70)
    print("TASK 13 -- RETRIEVAL PRECISION ABLATION")
    print("=" * 70)
    print(f"Benchmark: {GOLD_98}")
    print(f"Questions: 98")
    print()

    gold_questions = load_gold_questions(GOLD_98)
    reranker = CrossEncoderReranker()
    results = {}

    for config_name, config in CONFIGS.items():
        print(f"\n{'-' * 50}")
        print(f"Configuration: {config_name}")
        print(f"{'-' * 50}")

        precision_signals = config.get("precision_signals", False)
        precision_config = config.get("precision_config", {})

        retriever = HybridKnowledgeRetriever(
            reranker=reranker,
            precision_signals=precision_signals,
            precision_config=precision_config,
        )

        t0 = time.time()
        run_result = run_evaluation(
            retriever=retriever,
            gold_questions=gold_questions,
            limit=5,
            experiment_id=f"task13-ablation-{config_name}",
        )
        elapsed = time.time() - t0

        summary = run_result.summary
        failures = [
            r for r in run_result.results
            if r.metrics.recall_at_1 == 0.0
        ]

        config_result = {
            "config_name": config_name,
            "precision_signals": precision_signals,
            "precision_config": precision_config,
            "recall_at_1": summary.mean_recall_at_1,
            "recall_at_3": summary.mean_recall_at_3,
            "recall_at_5": summary.mean_recall_at_5,
            "mrr": summary.mean_reciprocal_rank,
            "failure_count": len(failures),
            "failures": [
                {
                    "question_id": r.question_id,
                    "question": r.question,
                    "expected": r.expected_knowledge_unit_ids,
                    "top1": r.retrieved_chunk_ids[:1],
                    "top3": r.retrieved_chunk_ids[:3],
                    "top5": r.retrieved_chunk_ids[:5],
                    "rank_of_expected": r.metrics.first_relevant_rank,
                }
                for r in failures
            ],
            "elapsed_seconds": round(elapsed, 2),
        }
        results[config_name] = config_result

        print(f"  Recall@1: {summary.mean_recall_at_1:.4f}  ({summary.mean_recall_at_1 * 100:.1f}%)")
        print(f"  Recall@3: {summary.mean_recall_at_3:.4f}  ({summary.mean_recall_at_3 * 100:.1f}%)")
        print(f"  Recall@5: {summary.mean_recall_at_5:.4f}  ({summary.mean_recall_at_5 * 100:.1f}%)")
        print(f"  MRR:      {summary.mean_reciprocal_rank:.4f}")
        print(f"  Failures: {len(failures)} / 98")
        print(f"  Time:     {elapsed:.1f}s")

        if failures:
            print(f"\n  Failed questions:")
            for f_info in config_result["failures"]:
                rank_str = f"Rank {f_info['rank_of_expected']}" if f_info["rank_of_expected"] else "Not in top-5"
                print(f"    [{f_info['question_id']}] Expected: {f_info['expected']} | "
                      f"Got Top-1: {f_info['top1']} | {rank_str}")

    # Summary comparison table
    print("\n" + "=" * 70)
    print("ABLATION SUMMARY")
    print("=" * 70)
    print(f"{'Config':<28} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR':>7} {'Fail':>5}")
    print("-" * 70)
    for name, r in results.items():
        print(f"{name:<28} {r['recall_at_1']:>7.4f} {r['recall_at_3']:>7.4f} "
              f"{r['recall_at_5']:>7.4f} {r['mrr']:>7.4f} {r['failure_count']:>5}")

    # Save results
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to: {OUTPUT_FILE}")

    return results


if __name__ == "__main__":
    run_ablation()
