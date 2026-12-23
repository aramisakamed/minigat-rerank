"""Phase 2 + Phase 3 Orchestrator: Train Mini-GATv2, run ablations, export ONNX, profile CPU, and generate final report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.eval.benchmark import profile_baseline_subprocess
from minigat_rerank.eval.metrics import (
    EvaluationReport,
    SliceMetrics,
    evaluate_predictions,
    render_scoreboard_markdown,
)
from minigat_rerank.model.gatv2 import MiniGATv2Config
from minigat_rerank.model.onnx_export import export_minigat_to_onnx
from minigat_rerank.model.trainer import PyTorchMiniGATReranker, TrainConfig, train_minigat
from minigat_rerank.retrieval.stage1_scorers import ScoreCache
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker
from minigat_rerank.schema import (
    SubgraphSample,
)


def _load_stage1_map(cache_path: Path) -> dict[str, dict[str, float]]:
    cache = ScoreCache(cache_path)
    return dict(cache._data)


def _eval_reranker_on_split(
    reranker: Any,
    val_samples: list[SubgraphSample],
    test_samples: list[SubgraphSample],
    target_fpir: float,
    profile_stats: dict[str, float] | None = None,
    model_size_mb: float = 0.0,
) -> tuple[EvaluationReport, list[Any]]:
    thr = reranker.calibrate_abstain_threshold(val_samples, target_fpir=target_fpir)
    results = [reranker.rerank(s) for s in test_samples]
    rep = evaluate_predictions(reranker.name, test_samples, results, abstain_threshold=thr)
    if profile_stats:
        rep.latency_p50_ms = profile_stats.get("latency_p50_ms", 0.0)
        rep.latency_p95_ms = profile_stats.get("latency_p95_ms", 0.0)
        rep.peak_rss_mb = profile_stats.get("peak_rss_mb", 0.0)
    rep.model_size_mb = model_size_mb
    return rep, results


def _error_analysis(
    name: str,
    samples: list[SubgraphSample],
    results: list[Any],
    max_examples: int = 5,
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for sample, res in zip(samples, results):
        if not sample.is_answerable and not res.abstain:
            failures.append(
                {
                    "type": "false_positive_injection",
                    "sample_id": sample.sample_id,
                    "source": sample.source,
                    "query": sample.query[:120],
                    "abstain_prob": round(res.abstain_prob, 4),
                    "top1": res.ranked_nodes[0].node_id if res.ranked_nodes else None,
                }
            )
        elif sample.is_answerable:
            top3 = [rn.node_id for rn in res.ranked_nodes[:3]]
            gold = set(sample.gold_node_ids)
            dep = set(sample.deprecated_or_contradicted_ids)
            if res.abstain:
                failures.append(
                    {
                        "type": "false_abstention",
                        "sample_id": sample.sample_id,
                        "source": sample.source,
                        "slice": sample.slice_type,
                        "query": sample.query[:120],
                        "abstain_prob": round(res.abstain_prob, 4),
                    }
                )
            elif dep and any(n in dep for n in top3):
                failures.append(
                    {
                        "type": "deprecated_leak_top3",
                        "sample_id": sample.sample_id,
                        "source": sample.source,
                        "query": sample.query[:120],
                        "top3": top3,
                        "gold": list(gold),
                        "deprecated": list(dep),
                    }
                )
            elif not any(n in gold for n in top3):
                failures.append(
                    {
                        "type": "missed_gold_top3",
                        "sample_id": sample.sample_id,
                        "source": sample.source,
                        "slice": sample.slice_type,
                        "query": sample.query[:120],
                        "top3": top3,
                        "gold": list(gold),
                    }
                )
        if len(failures) >= max_examples:
            break
    return failures


def _dict_to_eval_report(d: dict[str, Any]) -> EvaluationReport:
    slices = {k: SliceMetrics(**v) for k, v in d["slices"].items()}
    return EvaluationReport(
        model_name=d["model_name"],
        abstain_threshold=d["abstain_threshold"],
        slices=slices,
        latency_p50_ms=d.get("latency_p50_ms", 0.0),
        latency_p95_ms=d.get("latency_p95_ms", 0.0),
        peak_rss_mb=d.get("peak_rss_mb", 0.0),
        model_size_mb=d.get("model_size_mb", 0.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mini-GATv2 ablations, export ONNX, and produce final benchmark.")
    parser.add_argument("--datasets-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--cache-path", type=Path, default=Path("artifacts/cache/minilm_int8_scores.jsonl"))
    parser.add_argument("--phase0-json", type=Path, default=Path("artifacts/reports/phase0_baselines.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load all datasets
    comb_train = load_jsonl(args.datasets_dir / "combined" / "train.jsonl")
    comb_val = load_jsonl(args.datasets_dir / "combined" / "val.jsonl")
    synth_val = load_jsonl(args.datasets_dir / "synthetic" / "val.jsonl")
    synth_test = load_jsonl(args.datasets_dir / "synthetic" / "test.jsonl")
    pub_val = load_jsonl(args.datasets_dir / "public" / "val.jsonl")
    pub_test = load_jsonl(args.datasets_dir / "public" / "test.jsonl")

    phase0 = json.loads(args.phase0_json.read_text(encoding="utf-8"))
    bge_synth_ids = set(phase0.get("bge_synth_test_ids", []))
    bge_pub_ids = set(phase0.get("bge_pub_test_ids", []))
    synth_test_bge = [s for s in synth_test if s.sample_id in bge_synth_ids]
    pub_test_bge = [s for s in pub_test if s.sample_id in bge_pub_ids]

    stage1_map = _load_stage1_map(args.cache_path)
    print(f"[Phase 2] Loaded {len(stage1_map)} cached Stage-1 MiniLM INT8 sample scores.", flush=True)

    # Experiment matrix (explicitly covering all required ablations in Section 5 Phase 2)
    experiments: list[dict[str, Any]] = [
        {
            "name": "bm25_minigat_2L",
            "mode": "bm25",
            "cfg": MiniGATv2Config(hidden_dim=96, num_layers=2, num_heads=4, dropout=0.15, use_edge_types=True, use_abstention_head=True),
            "export": False,
        },
        {
            "name": "bm25_minigat_3L",
            "mode": "bm25",
            "cfg": MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, dropout=0.15, use_edge_types=True, use_abstention_head=True),
            "export": True,
        },
        {
            "name": "bm25_minigat_3L_no_edge_type",
            "mode": "bm25",
            "cfg": MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, dropout=0.15, use_edge_types=False, use_abstention_head=True),
            "export": False,
        },
        {
            "name": "bm25_minigat_3L_no_abstain",
            "mode": "bm25",
            "cfg": MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, dropout=0.15, use_edge_types=True, use_abstention_head=False),
            "export": False,
        },
        {
            "name": "minilm_minigat_2L",
            "mode": "hybrid",
            "cfg": MiniGATv2Config(hidden_dim=96, num_layers=2, num_heads=4, dropout=0.15, use_edge_types=True, use_abstention_head=True),
            "export": False,
        },
        {
            "name": "minilm_minigat_3L",
            "mode": "hybrid",
            "cfg": MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, dropout=0.15, use_edge_types=True, use_abstention_head=True),
            "export": True,
        },
    ]

    train_meta: dict[str, Any] = {}
    onnx_results: dict[str, Any] = {}
    synth_full_reps: list[EvaluationReport] = [_dict_to_eval_report(d) for d in phase0["synthetic_test_full"]]
    synth_bge_reps: list[EvaluationReport] = [_dict_to_eval_report(d) for d in phase0["synthetic_test_bge_matched"]]
    pub_full_reps: list[EvaluationReport] = [_dict_to_eval_report(d) for d in phase0["public_test_full"]]
    pub_bge_reps: list[EvaluationReport] = [_dict_to_eval_report(d) for d in phase0["public_test_bge_matched"]]

    ablation_synth_reps: list[EvaluationReport] = []
    ablation_pub_reps: list[EvaluationReport] = []
    error_samples: dict[str, Any] = {}

    for exp in experiments:
        name = exp["name"]
        is_hybrid = exp["mode"] == "hybrid"
        s1_map = stage1_map if is_hybrid else None
        tcfg = TrainConfig(
            epochs=args.epochs,
            seed=args.seed,
            abstain_lambda=0.0 if not exp["cfg"].use_abstention_head else 0.65,
        )
        print(f"\n[Phase 2] Training {name} (mode={exp['mode']}, params pending)...", flush=True)
        model, meta = train_minigat(
            name=name,
            model_cfg=exp["cfg"],
            train_cfg=tcfg,
            train_samples=comb_train,
            val_samples=comb_val,
            stage1_scores_map=s1_map,
            save_path=args.models_dir / name / "checkpoint.pt",
        )
        train_meta[name] = meta
        print(f"  -> {name} params={meta['params']:,} best_val={meta['best_val']}", flush=True)

        # Evaluate PyTorch model on synthetic & public holdouts
        pt_reranker = PyTorchMiniGATReranker(name=name, model=model, stage1_scores_map=s1_map)

        profile_stats: dict[str, float] = {}
        model_size_mb = (meta["params"] * 4.0) / (1024.0 * 1024.0)

        # Export primary models to ONNX (FP32 + INT8) & profile pure ONNX CPU runtime!
        if exp["export"]:
            bundle_dir = args.models_dir / name / "onnx"
            print(f"[Phase 3] Exporting {name} to ONNX FP32 + INT8 in {bundle_dir}...", flush=True)
            ex_res = export_minigat_to_onnx(model, out_dir=bundle_dir, stem="model", export_int8=True)
            onnx_results[name] = {
                "fp32_path": str(ex_res.fp32_path),
                "int8_path": str(ex_res.int8_path),
                "fp32_size_mb": round(ex_res.fp32_size_mb, 3),
                "int8_size_mb": round(ex_res.int8_size_mb or 0.0, 3),
                "max_abs_err_nodes_fp32": ex_res.max_abs_err_nodes_fp32,
                "max_abs_err_abstain_fp32": ex_res.max_abs_err_abstain_fp32,
                "max_abs_err_nodes_int8": ex_res.max_abs_err_nodes_int8,
                "max_abs_err_abstain_int8": ex_res.max_abs_err_abstain_int8,
            }
            print(f"  -> ONNX export: {onnx_results[name]}", flush=True)
            assert ex_res.max_abs_err_nodes_fp32 < 1e-4, f"ONNX node parity failed: {ex_res.max_abs_err_nodes_fp32}"
            assert ex_res.max_abs_err_abstain_fp32 < 1e-4, f"ONNX abstain parity failed: {ex_res.max_abs_err_abstain_fp32}"
            assert ex_res.fp32_size_mb < 5.0, f"ONNX FP32 exceeds 5 MB: {ex_res.fp32_size_mb}"

            # Save runtime_config.json with calibrated synthetic threshold
            synth_thr = pt_reranker.calibrate_abstain_threshold(synth_val, target_fpir=0.05)
            (bundle_dir / "runtime_config.json").write_text(
                json.dumps(
                    {
                        "name": name,
                        "mode": exp["mode"],
                        "abstain_threshold": synth_thr,
                        "max_nodes": 64,
                        "params": meta["params"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Profile pure-CPU ONNX runtime in isolated subprocess!
            if is_hybrid:
                profile_stats = profile_baseline_subprocess(
                    baseline_key="minilm_plus_minigat_onnx",
                    samples_jsonl=args.datasets_dir / "synthetic" / "test.jsonl",
                    sample_limit=15,
                    warmup=3,
                    extra_args={
                        "onnx_path": str(ex_res.fp32_path),
                        "minilm_dir": str(args.models_dir / "minilm_l6"),
                    },
                )
                # Also measure pure GATv2 module latency alone!
                gat_only_stats = profile_baseline_subprocess(
                    baseline_key="minigat_onnx",
                    samples_jsonl=args.datasets_dir / "synthetic" / "test.jsonl",
                    sample_limit=40,
                    warmup=5,
                    extra_args={"onnx_path": str(ex_res.fp32_path)},
                )
                onnx_results[name]["gat_module_only_latency"] = gat_only_stats
                model_size_mb = ex_res.fp32_size_mb + float(phase0["model_sizes_mb"]["minilm_l6_onnx_int8"])
            else:
                profile_stats = profile_baseline_subprocess(
                    baseline_key="minigat_onnx",
                    samples_jsonl=args.datasets_dir / "synthetic" / "test.jsonl",
                    sample_limit=40,
                    warmup=5,
                    extra_args={"onnx_path": str(ex_res.fp32_path)},
                )
                model_size_mb = ex_res.fp32_size_mb
            onnx_results[name]["profile_stats"] = profile_stats
            print(f"  -> Isolated ONNX CPU profile: {profile_stats}", flush=True)

            # Evaluate using the actual ONNX Runtime engine!
            eval_engine: Any = OnnxMiniGATReranker(
                onnx_path=ex_res.fp32_path,
                stage1_scores_map=s1_map,
                name=f"{name}_onnx",
            )
        else:
            eval_engine = pt_reranker

        s_rep, s_res = _eval_reranker_on_split(eval_engine, synth_val, synth_test, 0.05, profile_stats, model_size_mb)
        p_rep, p_res = _eval_reranker_on_split(eval_engine, pub_val, pub_test, 0.05, profile_stats, model_size_mb)

        ablation_synth_reps.append(s_rep)
        ablation_pub_reps.append(p_rep)

        if exp["export"]:
            synth_full_reps.append(s_rep)
            pub_full_reps.append(p_rep)

            # Also evaluate on exact BGE-matched holdouts (using same val calibration!)
            s_bge_rep, _ = _eval_reranker_on_split(eval_engine, synth_val, synth_test_bge, 0.05, profile_stats, model_size_mb)
            p_bge_rep, _ = _eval_reranker_on_split(eval_engine, pub_val, pub_test_bge, 0.05, profile_stats, model_size_mb)
            synth_bge_reps.append(s_bge_rep)
            pub_bge_reps.append(p_bge_rep)

            error_samples[name] = {
                "synthetic_errors": _error_analysis(name, synth_test, s_res, max_examples=5),
                "public_errors": _error_analysis(name, pub_test, p_res, max_examples=5),
            }

    # Build final comprehensive report
    md_parts = [
        "# Final Benchmark & Ablation Report — `MiniGAT-Rerank`",
        "",
        "## ONNX Export & Numerical Parity Verification",
        "",
        "| Model | Params | FP32 Size (MB) | INT8 Size (MB) | Max Err Nodes (FP32) | Max Err Abstain (FP32) | CPU P50 / P95 (ms) | Peak RSS (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, oinfo in onnx_results.items():
        pstats = oinfo["profile_stats"]
        md_parts.append(
            f"| `{name}` | `{train_meta[name]['params']:,}` | `{oinfo['fp32_size_mb']:.2f}` | `{oinfo['int8_size_mb']:.2f}` "
            f"| `{oinfo['max_abs_err_nodes_fp32']:.2e}` | `{oinfo['max_abs_err_abstain_fp32']:.2e}` "
            f"| `{pstats['latency_p50_ms']:.2f} / {pstats['latency_p95_ms']:.2f}` | `{pstats['peak_rss_mb']:.1f}` |"
        )
    md_parts.append("")
    md_parts.append(render_scoreboard_markdown("1. Structured Domain Suite — Full Holdout (n=360)", synth_full_reps))
    md_parts.append(render_scoreboard_markdown("2. Structured Domain Suite — Matched Frontier Holdout incl. BGE-v2-m3 (n=36)", synth_bge_reps))
    md_parts.append(render_scoreboard_markdown("3. Public Multi-Hop Benchmarks — Full Holdout (n=375)", pub_full_reps))
    md_parts.append(render_scoreboard_markdown("4. Public Multi-Hop Benchmarks — Matched Frontier Holdout incl. BGE-v2-m3 (n=24)", pub_bge_reps))
    md_parts.append(render_scoreboard_markdown("5. Ablation Matrix — Structured Domain Holdout (n=360)", ablation_synth_reps))
    md_parts.append(render_scoreboard_markdown("6. Ablation Matrix — Public Multi-Hop Holdout (n=375)", ablation_pub_reps))

    # Go / No-Go Check summary
    md_parts.append("## 7. Error Analysis Summary (Sample Failures)\n")
    md_parts.append("```json")
    md_parts.append(json.dumps(error_samples, indent=2, ensure_ascii=False))
    md_parts.append("```\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md_path = args.out_dir / "final_benchmark.md"
    json_path = args.out_dir / "final_benchmark.json"
    md_text = "\n".join(md_parts)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "train_meta": train_meta,
                "onnx_results": onnx_results,
                "synthetic_full": [r.to_dict() for r in synth_full_reps],
                "synthetic_bge_matched": [r.to_dict() for r in synth_bge_reps],
                "public_full": [r.to_dict() for r in pub_full_reps],
                "public_bge_matched": [r.to_dict() for r in pub_bge_reps],
                "ablations_synth": [r.to_dict() for r in ablation_synth_reps],
                "ablations_pub": [r.to_dict() for r in ablation_pub_reps],
                "error_samples": error_samples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[Phase 2+3] Saved final report to {md_path} and {json_path}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
