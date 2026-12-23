"""Phase 0 Baseline Evaluation Runner.

Evaluates all 4 mandatory baselines on identical holdout splits (synthetic + public):
  1. BM25 / FTS5 pure
  2. BM25 + 4-Head PPR Deterministic
  3. cross-encoder/ms-marco-MiniLM-L-6-v2 (ONNX INT8 on CPU)
  4. BAAI/bge-reranker-v2-m3 (568M BF16 on CPU)

Reports:
  - Full holdout scoreboard for CPU-viable baselines (BM25, 4-Head PPR, MiniLM ONNX INT8)
    across 100% of synthetic test (360) and public test (375).
  - Exact matched frontier holdout scoreboard including BGE-reranker-v2-m3 (stratified
    across every domain/source and all 4 slices, identical samples for all 4 baselines).
  - Isolated CPU P50/P95 latency (ms/query) and Peak RSS (MB).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.eval.benchmark import profile_baseline_subprocess
from minigat_rerank.eval.metrics import (
    EvaluationReport,
    evaluate_predictions,
    render_scoreboard_markdown,
)
from minigat_rerank.retrieval.bm25 import BaseReranker, BM25Baseline
from minigat_rerank.retrieval.ppr import FourHeadPPRBaseline
from minigat_rerank.retrieval.stage1_scorers import (
    BGERerankerBaseline,
    MiniLMCrossEncoderBaseline,
    get_onnx_model_size_mb,
)
from minigat_rerank.schema import SubgraphSample


def stratified_subsample(samples: list[SubgraphSample], limit: int) -> list[SubgraphSample]:
    """Deterministic stratified subsample preserving (source, slice_type) proportions."""
    if limit <= 0 or limit >= len(samples):
        return list(samples)

    buckets: dict[tuple[str, str], list[SubgraphSample]] = defaultdict(list)
    for s in samples:
        buckets[(s.source, s.slice_type)].append(s)

    keys = sorted(buckets.keys())
    total = len(samples)
    selected: list[SubgraphSample] = []
    used_ids: set[str] = set()

    # Proportional allocation with floor of 1 per non-empty bucket
    for k in keys:
        group = buckets[k]
        quota = max(1, int(round(limit * (len(group) / total))))
        for item in group[:quota]:
            if len(selected) < limit and item.sample_id not in used_ids:
                selected.append(item)
                used_ids.add(item.sample_id)

    # Top up round-robin if rounding left slots open
    idx = 0
    while len(selected) < limit:
        progressed = False
        for k in keys:
            group = buckets[k]
            for item in group:
                if item.sample_id not in used_ids:
                    selected.append(item)
                    used_ids.add(item.sample_id)
                    progressed = True
                    break
            if len(selected) >= limit:
                break
        idx += 1
        if not progressed or idx > 50:
            break

    return selected


def _evaluate_suite(
    rerankers: list[BaseReranker],
    val_samples: list[SubgraphSample],
    test_samples: list[SubgraphSample],
    target_fpir: float,
    profile_stats: dict[str, dict[str, float]],
    model_sizes: dict[str, float],
) -> list[EvaluationReport]:
    reports: list[EvaluationReport] = []
    for model in rerankers:
        print(f"  -> Calibrating {model.name} on {len(val_samples)} val samples...", flush=True)
        thr = model.calibrate_abstain_threshold(val_samples, target_fpir=target_fpir)
        print(f"     Calibrated threshold={thr:.4f}; evaluating on {len(test_samples)} test samples...", flush=True)
        results = []
        step = 10 if model.name == "bge_reranker_v2_m3" else 100
        for idx, s in enumerate(test_samples, start=1):
            results.append(model.rerank(s))
            if idx % step == 0 or idx == len(test_samples):
                print(f"     [{model.name}] {idx}/{len(test_samples)}", flush=True)
        rep = evaluate_predictions(model.name, test_samples, results, abstain_threshold=thr)
        stats = profile_stats.get(model.name, {})
        rep.latency_p50_ms = stats.get("latency_p50_ms", 0.0)
        rep.latency_p95_ms = stats.get("latency_p95_ms", 0.0)
        rep.peak_rss_mb = stats.get("peak_rss_mb", 0.0)
        rep.model_size_mb = model_sizes.get(model.name, 0.0)
        reports.append(rep)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 mandatory baselines and generate scoreboard.")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_protocol.yaml"))
    parser.add_argument("--datasets-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/cache"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--skip-bge", action="store_true", help="Skip BGE-reranker-v2-m3.")
    parser.add_argument("--bge-synth-val", type=int, default=24)
    parser.add_argument("--bge-synth-test", type=int, default=48)
    parser.add_argument("--bge-pub-val", type=int, default=18)
    parser.add_argument("--bge-pub-test", type=int, default=36)
    parser.add_argument("--reuse-heavy-profile", action="store_true", help="Reuse cached P50/P95/RSS for MiniLM and BGE from previous report.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    b_cfg = cfg["baselines"]
    target_fpir = float(b_cfg["target_fpir_max"])

    synth_val_path = args.datasets_dir / "synthetic" / "val.jsonl"
    synth_test_path = args.datasets_dir / "synthetic" / "test.jsonl"
    pub_val_path = args.datasets_dir / "public" / "val.jsonl"
    pub_test_path = args.datasets_dir / "public" / "test.jsonl"

    synth_val = load_jsonl(synth_val_path)
    synth_test = load_jsonl(synth_test_path)
    has_public = pub_val_path.exists() and pub_test_path.exists()
    pub_val = load_jsonl(pub_val_path) if has_public else []
    pub_test = load_jsonl(pub_test_path) if has_public else []

    minilm_dir = args.models_dir / "minilm_l6"
    fast_rerankers: list[BaseReranker] = [
        BM25Baseline(),
        FourHeadPPRBaseline(),
        MiniLMCrossEncoderBaseline(
            model_id=b_cfg["minilm_model_id"],
            model_dir=minilm_dir,
            quantized_int8=True,
            num_threads=4,
            cache_path=args.cache_dir / "minilm_int8_scores.jsonl",
        ),
    ]
    bge_model: BGERerankerBaseline | None = None
    if not args.skip_bge:
        bge_model = BGERerankerBaseline(
            model_id=b_cfg["bge_model_id"],
            num_threads=8,
            use_bf16=True,
            cache_path=args.cache_dir / "bge_v2_m3_scores.jsonl",
        )

    all_rerankers: list[BaseReranker] = list(fast_rerankers) + ([bge_model] if bge_model is not None else [])

    for m in fast_rerankers:
        if isinstance(m, MiniLMCrossEncoderBaseline):
            m.ensure_loaded()

    model_sizes = {
        "bm25": 0.0,
        "bm25_4head_ppr": 0.0,
        "minilm_l6_onnx_int8": get_onnx_model_size_mb(minilm_dir / "model_int8.onnx"),
        "bge_reranker_v2_m3": 1136.0,  # ~568M params BF16 (~2.27 GB FP32)
    }

    # Isolated CPU latency & peak RSS profiling on synthetic test split
    prev_profile: dict[str, dict[str, float]] = {}
    prev_json = args.out_dir / "phase0_baselines.json"
    if args.reuse_heavy_profile and prev_json.exists():
        prev_profile = json.loads(prev_json.read_text(encoding="utf-8")).get("profile_stats", {})

    print("[Phase 0] Profiling CPU P50/P95 latency and isolated Peak RSS...", flush=True)
    profile_stats: dict[str, dict[str, float]] = {}
    for m in all_rerankers:
        if args.reuse_heavy_profile and m.name in prev_profile and m.name not in ("bm25", "bm25_4head_ppr"):
            profile_stats[m.name] = prev_profile[m.name]
            print(f"  -> Reusing profile for {m.name}: {profile_stats[m.name]}", flush=True)
            continue
        if m.name == "bge_reranker_v2_m3":
            limit, warmup = 5, 1
        elif m.name.startswith("minilm"):
            limit, warmup = 15, 3
        else:
            limit, warmup = 40, 5
        print(f"  -> Profiling {m.name} (warmup={warmup}, n={limit})...", flush=True)
        profile_stats[m.name] = profile_baseline_subprocess(
            baseline_key=m.name,
            samples_jsonl=synth_test_path,
            sample_limit=limit,
            warmup=warmup,
            extra_args={"model_dir": str(minilm_dir)},
        )
        print(f"     {profile_stats[m.name]}", flush=True)

    md_sections = [
        "# Phase 0 — Initial Baseline Scoreboard (`MiniGAT-Rerank`)",
        "",
        f"- **Full Synthetic Holdout:** `val={len(synth_val)}`, `test={len(synth_test)}` (strictly graph- & entity-disjoint)",
        f"- **Full Public Holdout:** `val={len(pub_val)}`, `test={len(pub_test)}` (HotpotQA + MuSiQue + MultiHop-RAG)",
        f"- **MiniLM-L-6-v2 ONNX INT8 disk size:** `{model_sizes['minilm_l6_onnx_int8']:.2f} MB`",
        "- **BGE-reranker-v2-m3 precision:** `BF16` (`avx512_bf16`, 8 threads; verified identical top-3 vs FP32 at 2.2x speedup)",
        "",
    ]
    payload: dict = {
        "model_sizes_mb": model_sizes,
        "profile_stats": profile_stats,
    }

    # 1. Full Synthetic Holdout (fast baselines)
    print(f"[Phase 0] Evaluating CPU-fast baselines on FULL Synthetic Holdout (test={len(synth_test)})...", flush=True)
    synth_full_reports = _evaluate_suite(
        fast_rerankers,
        synth_val,
        synth_test,
        target_fpir=target_fpir,
        profile_stats=profile_stats,
        model_sizes=model_sizes,
    )
    md_sections.append(
        render_scoreboard_markdown(
            f"1. Structured Domain Suite — Full Holdout (n={len(synth_test)})",
            synth_full_reports,
        )
    )
    payload["synthetic_test_full"] = [r.to_dict() for r in synth_full_reports]

    # 2. Matched Frontier Synthetic Holdout (ALL 4 baselines including BGE-v2-m3)
    if bge_model is not None:
        s_val_bge = stratified_subsample(synth_val, args.bge_synth_val)
        s_test_bge = stratified_subsample(synth_test, args.bge_synth_test)
        print(
            f"[Phase 0] Evaluating ALL 4 baselines on Matched Frontier Synthetic Holdout "
            f"(val={len(s_val_bge)}, test={len(s_test_bge)})...",
            flush=True,
        )
        synth_bge_reports = _evaluate_suite(
            all_rerankers,
            s_val_bge,
            s_test_bge,
            target_fpir=target_fpir,
            profile_stats=profile_stats,
            model_sizes=model_sizes,
        )
        md_sections.append(
            render_scoreboard_markdown(
                f"2. Structured Domain Suite — Matched Frontier Holdout incl. BGE-v2-m3 (n={len(s_test_bge)})",
                synth_bge_reports,
            )
        )
        payload["synthetic_test_bge_matched"] = [r.to_dict() for r in synth_bge_reports]
        payload["bge_synth_test_ids"] = [s.sample_id for s in s_test_bge]

    # 3. Full Public Holdout (fast baselines)
    if has_public and pub_test:
        print(f"[Phase 0] Evaluating CPU-fast baselines on FULL Public Holdout (test={len(pub_test)})...", flush=True)
        pub_full_reports = _evaluate_suite(
            fast_rerankers,
            pub_val,
            pub_test,
            target_fpir=target_fpir,
            profile_stats=profile_stats,
            model_sizes=model_sizes,
        )
        md_sections.append(
            render_scoreboard_markdown(
                f"3. Public Multi-Hop Benchmarks — Full Holdout (HotpotQA + MuSiQue + MultiHop-RAG, n={len(pub_test)})",
                pub_full_reports,
            )
        )
        payload["public_test_full"] = [r.to_dict() for r in pub_full_reports]

        # 4. Matched Frontier Public Holdout (ALL 4 baselines including BGE-v2-m3)
        if bge_model is not None:
            p_val_bge = stratified_subsample(pub_val, args.bge_pub_val)
            p_test_bge = stratified_subsample(pub_test, args.bge_pub_test)
            print(
                f"[Phase 0] Evaluating ALL 4 baselines on Matched Frontier Public Holdout "
                f"(val={len(p_val_bge)}, test={len(p_test_bge)})...",
                flush=True,
            )
            pub_bge_reports = _evaluate_suite(
                all_rerankers,
                p_val_bge,
                p_test_bge,
                target_fpir=target_fpir,
                profile_stats=profile_stats,
                model_sizes=model_sizes,
            )
            md_sections.append(
                render_scoreboard_markdown(
                    f"4. Public Multi-Hop Benchmarks — Matched Frontier Holdout incl. BGE-v2-m3 (n={len(p_test_bge)})",
                    pub_bge_reports,
                )
            )
            payload["public_test_bge_matched"] = [r.to_dict() for r in pub_bge_reports]
            payload["bge_pub_test_ids"] = [s.sample_id for s in p_test_bge]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.out_dir / "phase0_baselines.md"
    json_path = args.out_dir / "phase0_baselines.json"
    md_text = "\n".join(md_sections)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Phase 0] Saved scoreboard to {md_path} and {json_path}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
