"""1-command quick benchmark reproduction script (~5 seconds on CPU, zero PyTorch).

Usage:
    python scripts/reproduce_quick.py
    python scripts/reproduce_quick.py --include-hybrid
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from minigat_rerank import DEFAULT_HF_REPO, from_pretrained
from minigat_rerank.data.splits import split_by_graph_id
from minigat_rerank.data.stress import build_noisy_graph_stress_set
from minigat_rerank.data.synthetic_gen import generate_synthetic_suite
from minigat_rerank.eval.metrics import evaluate_predictions, render_scoreboard_markdown
from minigat_rerank.retrieval.bm25 import BM25Baseline
from minigat_rerank.retrieval.ppr import FourHeadPPRBaseline


def _run_model(model, val_samples, test_samples, calibrate: bool = True):
    if calibrate:
        thr = model.calibrate_abstain_threshold(val_samples, target_fpir=0.05)
    else:
        thr = model.abstain_threshold
    lats = []
    results = []
    for s in test_samples:
        t0 = time.perf_counter()
        results.append(model.rerank(s))
        lats.append((time.perf_counter() - t0) * 1000.0)
    rep = evaluate_predictions(model.name, test_samples, results, abstain_threshold=thr)
    arr = np.array(lats, dtype=np.float64)
    rep.latency_p50_ms = float(np.percentile(arr, 50))
    rep.latency_p95_ms = float(np.percentile(arr, 95))
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce MiniGAT-Rerank CPU benchmark in ~5 seconds.")
    parser.add_argument("--repo", type=str, default=DEFAULT_HF_REPO)
    parser.add_argument("--include-hybrid", action="store_true", help="Also benchmark Hybrid mode (MiniLM INT8 + Mini-GATv2).")
    parser.add_argument("--graphs-per-domain", type=int, default=12)
    args = parser.parse_args()

    print("[reproduce_quick] Generating strictly disjoint Cybersec/SQL/Code benchmark (seed=42)...")
    all_samples = generate_synthetic_suite(num_graphs_per_domain=args.graphs_per_domain, queries_per_graph=10, seed=42)
    _, val_samples, test_samples = split_by_graph_id(all_samples, train_ratio=0.50, val_ratio=0.25, seed=42)
    noisy_test = build_noisy_graph_stress_set(test_samples, edge_drop_rate=0.20, noise_edge_ratio=0.10, paraphrase_queries=True, seed=2026)
    print(f"[reproduce_quick] val={len(val_samples)}, test={len(test_samples)}, noisy_stress={len(noisy_test)}")

    ul = from_pretrained(args.repo, mode="ultralight")
    ul.name = "minigat_ultralight_onnx"
    models = [
        (BM25Baseline(), True),
        (FourHeadPPRBaseline(), True),
        (ul, False),  # uses shipped Bayes threshold tau=0.50
    ]
    if args.include_hybrid:
        hy = from_pretrained(args.repo, mode="hybrid")
        hy.name = "minigat_hybrid_onnx"
        models.append((hy, False))

    clean_reps = [_run_model(m, val_samples, test_samples, cal) for m, cal in models]
    noisy_reps = [_run_model(m, val_samples, noisy_test, cal) for m, cal in models]

    print()
    print(render_scoreboard_markdown(f"Quick Reproduction — Clean Structured Holdout (n={len(test_samples)})", clean_reps))
    print(render_scoreboard_markdown(f"Quick Reproduction — Noisy Graph Stress Test (20% Edge Drop + Paraphrased, n={len(noisy_test)})", noisy_reps))


if __name__ == "__main__":
    main()
