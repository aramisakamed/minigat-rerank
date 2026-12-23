"""Refinement round:
1. Export standalone `tokenizer.json` for zero-PyTorch/zero-transformers Hybrid ONNX runtime.
2. Augment `public/train` strictly in-train with 250 realistic open-domain cross-graph
   unanswerable pairs (hard lexical-overlap traps + random cross-topic negatives) so the
   global abstention head calibrates open-domain FPIR < 5% without touching val or test.
3. Precompute Stage-1 MiniLM INT8 scores for the new train-only unanswerables in parallel.
4. Retrain `bm25_minigat_3L` and `minilm_minigat_3L`, re-export ONNX FP32/INT8, verify
   numerical parity (<1e-4) and zero-PyTorch standalone RSS/latency, and emit final
   before-vs-after refinement report.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from minigat_rerank.data.splits import assert_zero_leakage, load_jsonl, save_jsonl
from minigat_rerank.eval.metrics import (
    EvaluationReport,
    SliceMetrics,
    evaluate_predictions,
    render_scoreboard_markdown,
)
from minigat_rerank.features import tokenize
from minigat_rerank.model.gatv2 import MiniGATv2Config
from minigat_rerank.model.onnx_export import export_minigat_to_onnx
from minigat_rerank.model.trainer import PyTorchMiniGATReranker, TrainConfig, train_minigat
from minigat_rerank.retrieval.stage1_scorers import ScoreCache
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker
from minigat_rerank.schema import SLICE_UNANSWERABLE, SubgraphSample


def ensure_minilm_tokenizer_json(model_dir: Path) -> Path:
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        return tok_json
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
    tmp_dir = model_dir / "_tok_tmp"
    tok.save_pretrained(str(tmp_dir))
    shutil.copyfile(tmp_dir / "tokenizer.json", tok_json)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return tok_json


def build_public_train_unanswerables(
    pub_train: list[SubgraphSample],
    num_hard_lexical: int = 160,
    num_random: int = 100,
    seed: int = 2026,
) -> list[SubgraphSample]:
    """Create strictly in-train open-domain unanswerable examples (zero val/test overlap).

    - Hard lexical negatives pair a query from train[i] with a distinct train[j] subgraph
      that shares 1-2 generic surface tokens (mimicking MultiHop-RAG null_query traps)
      while sharing zero gold titles/entities.
    - Random negatives pair a query from train[i] with an unrelated train[j] subgraph.
    """
    rng = random.Random(seed)
    n = len(pub_train)
    q_toks = [set(tokenize(s.query)) for s in pub_train]
    doc_toks = [set(tokenize(" ".join(f"{nd.title} {nd.text}" for nd in s.nodes))) for s in pub_train]
    gold_titles = [
        {nd.title.strip().lower() for nd in s.nodes if nd.node_id in set(s.gold_node_ids) and nd.title.strip()}
        for s in pub_train
    ]

    unans: list[SubgraphSample] = []
    used_pairs: set[tuple[int, int]] = set()
    indices = list(range(n))
    rng.shuffle(indices)

    # 1. Hard lexical-overlap unanswerables
    for i in indices:
        if len(unans) >= num_hard_lexical:
            break
        best_j = None
        best_overlap = 0
        # Sample 30 candidate subgraphs from train to find a moderate surface-overlap trap
        cand_js = rng.sample(range(n), k=min(30, n))
        for j in cand_js:
            if j == i or (i, j) in used_pairs:
                continue
            # Ensure target subgraph does NOT accidentally contain any gold title from i
            j_titles = {nd.title.strip().lower() for nd in pub_train[j].nodes if nd.title.strip()}
            if gold_titles[i] & j_titles:
                continue
            ov = len(q_toks[i] & doc_toks[j])
            if 1 <= ov <= 4 and ov > best_overlap:
                best_overlap = ov
                best_j = j
        if best_j is None:
            continue
        used_pairs.add((i, best_j))
        q_src = pub_train[i]
        g_src = pub_train[best_j]
        unans.append(
            SubgraphSample(
                sample_id=f"pub_unans_hard_{len(unans):04d}",
                source=f"{q_src.source}_unans",
                graph_id=f"pub_unans_g_{q_src.graph_id}__{g_src.graph_id}",
                domain="general",
                slice_type=SLICE_UNANSWERABLE,
                query=f"[neg-hard-{len(unans):04d}] {q_src.query}",
                query_entities=list(q_src.query_entities),
                query_domain="general",
                query_timestamp=g_src.query_timestamp,
                nodes=list(g_src.nodes),
                edges=list(g_src.edges),
                gold_node_ids=[],
                gold_hop_map={},
                is_answerable=False,
                metadata={"neg_type": "hard_lexical_overlap", "shared_tokens": best_overlap},
            )
        )

    # 2. Random cross-topic unanswerables
    rng.shuffle(indices)
    for i in indices:
        if len(unans) >= num_hard_lexical + num_random:
            break
        j = (i + rng.randint(17, n - 17)) % n
        if j == i or (i, j) in used_pairs:
            continue
        j_titles = {nd.title.strip().lower() for nd in pub_train[j].nodes if nd.title.strip()}
        if gold_titles[i] & j_titles:
            continue
        used_pairs.add((i, j))
        q_src = pub_train[i]
        g_src = pub_train[j]
        unans.append(
            SubgraphSample(
                sample_id=f"pub_unans_rand_{len(unans):04d}",
                source=f"{q_src.source}_unans",
                graph_id=f"pub_unans_g_{q_src.graph_id}__{g_src.graph_id}",
                domain="general",
                slice_type=SLICE_UNANSWERABLE,
                query=f"[neg-rand-{len(unans):04d}] {q_src.query}",
                query_entities=list(q_src.query_entities),
                query_domain="general",
                query_timestamp=g_src.query_timestamp,
                nodes=list(g_src.nodes),
                edges=list(g_src.edges),
                gold_node_ids=[],
                gold_hop_map={},
                is_answerable=False,
                metadata={"neg_type": "random_cross_graph"},
            )
        )

    return unans


def _score_chunk_pure(args: tuple[int, list[dict], str, str, int]) -> list[tuple[str, dict[str, float]]]:
    wid, raw_samples, onnx_path, tok_path, n_threads = args
    from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer

    scorer = PureOnnxMiniLMScorer(onnx_path=onnx_path, tokenizer_json_path=tok_path, num_threads=n_threads)
    out: list[tuple[str, dict[str, float]]] = []
    t0 = time.perf_counter()
    for idx, raw in enumerate(raw_samples, start=1):
        s = SubgraphSample.from_dict(raw)
        scores, _ = scorer.score_nodes(s)
        out.append((s.sample_id, scores))
        if idx % 30 == 0 or idx == len(raw_samples):
            print(f"  [pure-minilm worker {wid}] {idx}/{len(raw_samples)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def measure_standalone_zero_pytorch_profile(
    mode: str,
    onnx_path: Path,
    samples_jsonl: Path,
    minilm_dir: Path,
    sample_limit: int,
    warmup: int,
) -> dict[str, Any]:
    """Launch a clean bash-equivalent Python process to measure TRUE standalone RSS & verify ZERO torch/transformers."""
    if mode == "bm25":
        code = f"""
import json, sys, time, psutil, numpy as np
from pathlib import Path
from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker
samples = load_jsonl(Path(r"{samples_jsonl}"))[:{sample_limit}]
eng = OnnxMiniGATReranker(Path(r"{onnx_path}"), num_threads=2)
for s in samples[:{warmup}]: eng.score_nodes(s)
lats = []
for s in samples:
    t0 = time.perf_counter()
    eng.score_nodes(s)
    lats.append((time.perf_counter()-t0)*1000.0)
rss = psutil.Process().memory_info().rss / (1024*1024)
print(json.dumps({{
    "latency_p50_ms": float(np.percentile(lats, 50)),
    "latency_p95_ms": float(np.percentile(lats, 95)),
    "peak_rss_mb": float(rss),
    "torch_imported": "torch" in sys.modules,
    "transformers_imported": "transformers" in sys.modules,
}}))
"""
    else:
        code = f"""
import json, sys, time, psutil, numpy as np
from pathlib import Path
from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker
samples = load_jsonl(Path(r"{samples_jsonl}"))[:{sample_limit}]
s1 = PureOnnxMiniLMScorer(Path(r"{minilm_dir}")/"model_int8.onnx", Path(r"{minilm_dir}")/"tokenizer.json", num_threads=4)
eng = OnnxMiniGATReranker(Path(r"{onnx_path}"), num_threads=2, stage1_scorer=s1)
for s in samples[:{warmup}]: eng.score_nodes(s)
lats = []
for s in samples:
    t0 = time.perf_counter()
    eng.score_nodes(s)
    lats.append((time.perf_counter()-t0)*1000.0)
rss = psutil.Process().memory_info().rss / (1024*1024)
print(json.dumps({{
    "latency_p50_ms": float(np.percentile(lats, 50)),
    "latency_p95_ms": float(np.percentile(lats, 95)),
    "peak_rss_mb": float(rss),
    "torch_imported": "torch" in sys.modules,
    "transformers_imported": "transformers" in sys.modules,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _dict_to_rep(d: dict[str, Any]) -> EvaluationReport:
    return EvaluationReport(
        model_name=d["model_name"],
        abstain_threshold=d["abstain_threshold"],
        slices={k: SliceMetrics(**v) for k, v in d["slices"].items()},
        latency_p50_ms=d.get("latency_p50_ms", 0.0),
        latency_p95_ms=d.get("latency_p95_ms", 0.0),
        peak_rss_mb=d.get("peak_rss_mb", 0.0),
        model_size_mb=d.get("model_size_mb", 0.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniGAT-Rerank refinement round.")
    parser.add_argument("--datasets-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--cache-path", type=Path, default=Path("artifacts/cache/minilm_int8_scores.jsonl"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--phase0-json", type=Path, default=Path("artifacts/reports/phase0_baselines.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    minilm_dir = args.models_dir / "minilm_l6"
    tok_json = ensure_minilm_tokenizer_json(minilm_dir)
    print(f"[Refinement 1/4] Verified pure tokenizer.json at {tok_json}", flush=True)

    # Load existing splits
    synth_train = load_jsonl(args.datasets_dir / "synthetic" / "train.jsonl")
    synth_val = load_jsonl(args.datasets_dir / "synthetic" / "val.jsonl")
    synth_test = load_jsonl(args.datasets_dir / "synthetic" / "test.jsonl")
    pub_train = load_jsonl(args.datasets_dir / "public" / "train.jsonl")
    pub_val = load_jsonl(args.datasets_dir / "public" / "val.jsonl")
    pub_test = load_jsonl(args.datasets_dir / "public" / "test.jsonl")

    # Build strictly in-train open-domain unanswerables
    pub_unans = build_public_train_unanswerables(pub_train, num_hard_lexical=160, num_random=100, seed=2026)
    comb_train_v2 = synth_train + pub_train + pub_unans
    comb_val = synth_val + pub_val
    comb_test = synth_test + pub_test

    # Anti-leakage verification (graph_id & normalized query across train_v2/val/test + synthetic entities!)
    leak = assert_zero_leakage(
        {"train": comb_train_v2, "val": comb_val, "test": comb_test},
        check_source_docs=False,
        check_synthetic_entities=True,
    )
    print(f"[Refinement 2/4] Built {len(pub_unans)} in-train public unanswerables; leakage audit: {leak.summary()}", flush=True)
    save_jsonl(comb_train_v2, args.datasets_dir / "combined" / "train_v2.jsonl")

    # Precompute Stage-1 MiniLM scores for new unanswerables using pure Rust-tokenizer ONNX scorer!
    cache = ScoreCache(args.cache_path)
    missing = [s.to_dict() for s in pub_unans if cache.get(s.sample_id) is None]
    if missing:
        print(f"  -> Scoring {len(missing)} new public unanswerables with PureOnnxMiniLMScorer (4 workers)...", flush=True)
        chunks: list[list[dict]] = [[] for _ in range(4)]
        for idx, raw in enumerate(missing):
            chunks[idx % 4].append(raw)
        w_args = [
            (wid, ch, str(minilm_dir / "model_int8.onnx"), str(tok_json), 2)
            for wid, ch in enumerate(chunks)
            if ch
        ]
        with ProcessPoolExecutor(max_workers=len(w_args)) as ex:
            for res in ex.map(_score_chunk_pure, w_args):
                with args.cache_path.open("a", encoding="utf-8") as fh:
                    for sid, scores in res:
                        fh.write(json.dumps({"sample_id": sid, "scores": scores}) + "\n")
    stage1_map = dict(ScoreCache(args.cache_path)._data)
    print(f"  -> Total cached Stage-1 MiniLM scores: {len(stage1_map)}", flush=True)

    # Retrain primary models (Ultra-Light 3L & Hybrid 3L) with refined dataset
    phase0 = json.loads(args.phase0_json.read_text(encoding="utf-8"))
    bge_synth_ids = set(phase0["bge_synth_test_ids"])
    bge_pub_ids = set(phase0["bge_pub_test_ids"])
    synth_test_bge = [s for s in synth_test if s.sample_id in bge_synth_ids]
    pub_test_bge = [s for s in pub_test if s.sample_id in bge_pub_ids]

    synth_full_reps = [_dict_to_rep(d) for d in phase0["synthetic_test_full"]]
    synth_bge_reps = [_dict_to_rep(d) for d in phase0["synthetic_test_bge_matched"]]
    pub_full_reps = [_dict_to_rep(d) for d in phase0["public_test_full"]]
    pub_bge_reps = [_dict_to_rep(d) for d in phase0["public_test_bge_matched"]]

    refined_specs = [
        ("bm25_minigat_3L_v2", "bm25"),
        ("minilm_minigat_3L_v2", "hybrid"),
    ]
    onnx_summary: dict[str, Any] = {}

    for name, mode in refined_specs:
        is_hybrid = mode == "hybrid"
        s1_map = stage1_map if is_hybrid else None
        cfg = MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, dropout=0.15, use_edge_types=True, use_abstention_head=True)
        tcfg = TrainConfig(
            epochs=args.epochs,
            seed=args.seed,
            abstain_lambda=0.80,
            abstain_fp_weight=2.8,
            domain_dropout_p=0.35,
        )
        print(f"\n[Refinement 3/4] Training {name} on {len(comb_train_v2)} samples...", flush=True)
        model, meta = train_minigat(
            name=name,
            model_cfg=cfg,
            train_cfg=tcfg,
            train_samples=comb_train_v2,
            val_samples=comb_val,
            stage1_scores_map=s1_map,
            save_path=args.models_dir / name / "checkpoint.pt",
        )

        bundle_dir = args.models_dir / name / "onnx"
        ex_res = export_minigat_to_onnx(model, out_dir=bundle_dir, stem="model", export_int8=True)
        assert ex_res.max_abs_err_nodes_fp32 < 1e-4
        assert ex_res.max_abs_err_abstain_fp32 < 1e-4

        # Calibrate thresholds on val splits
        pt_wrap = PyTorchMiniGATReranker(name=name, model=model, stage1_scores_map=s1_map)
        synth_thr = pt_wrap.calibrate_abstain_threshold(synth_val, target_fpir=0.05)
        pub_thr = pt_wrap.calibrate_abstain_threshold(pub_val, target_fpir=0.05)

        (bundle_dir / "runtime_config.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "mode": mode,
                    "abstain_threshold": synth_thr,
                    "public_abstain_threshold": pub_thr,
                    "max_nodes": 64,
                    "params": meta["params"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # True standalone zero-PyTorch CPU profile!
        print(f"[Refinement 4/4] Measuring true standalone zero-PyTorch profile for {name}...", flush=True)
        pstats = measure_standalone_zero_pytorch_profile(
            mode=mode,
            onnx_path=ex_res.fp32_path,
            samples_jsonl=args.datasets_dir / "synthetic" / "test.jsonl",
            minilm_dir=minilm_dir,
            sample_limit=15 if is_hybrid else 40,
            warmup=3 if is_hybrid else 5,
        )
        print(f"  -> {name} standalone profile: {pstats}", flush=True)
        assert pstats["torch_imported"] is False, f"{name} imported torch in runtime!"
        assert pstats["transformers_imported"] is False, f"{name} imported transformers in runtime!"

        onnx_summary[name] = {
            "params": meta["params"],
            "fp32_size_mb": round(ex_res.fp32_size_mb, 3),
            "int8_size_mb": round(ex_res.int8_size_mb or 0.0, 3),
            "max_abs_err_nodes_fp32": ex_res.max_abs_err_nodes_fp32,
            "max_abs_err_abstain_fp32": ex_res.max_abs_err_abstain_fp32,
            "standalone_profile": pstats,
            "synth_thr": synth_thr,
            "pub_thr": pub_thr,
        }

        eng = OnnxMiniGATReranker(onnx_path=ex_res.fp32_path, stage1_scores_map=s1_map, name=f"{name}_onnx")

        # Evaluate on all 4 holdouts
        eng.abstain_threshold = synth_thr
        s_rep = evaluate_predictions(eng.name, synth_test, [eng.rerank(s) for s in synth_test], synth_thr)
        s_bge_rep = evaluate_predictions(eng.name, synth_test_bge, [eng.rerank(s) for s in synth_test_bge], synth_thr)

        eng.abstain_threshold = pub_thr
        p_rep = evaluate_predictions(eng.name, pub_test, [eng.rerank(s) for s in pub_test], pub_thr)
        p_bge_rep = evaluate_predictions(eng.name, pub_test_bge, [eng.rerank(s) for s in pub_test_bge], pub_thr)

        for r in (s_rep, s_bge_rep, p_rep, p_bge_rep):
            r.latency_p50_ms = pstats["latency_p50_ms"]
            r.latency_p95_ms = pstats["latency_p95_ms"]
            r.peak_rss_mb = pstats["peak_rss_mb"]

        synth_full_reps.append(s_rep)
        synth_bge_reps.append(s_bge_rep)
        pub_full_reps.append(p_rep)
        pub_bge_reps.append(p_bge_rep)

    md_parts = [
        "# Refinement Round Report — `MiniGAT-Rerank v2` (Zero-PyTorch Hybrid + Open-Domain Unanswerables)",
        "",
        "## Standalone Zero-PyTorch / Zero-Transformers ONNX Runtime Verification",
        "",
        "| Model | Params | FP32 / INT8 (MB) | Max Err Nodes (FP32) | Max Err Abstain (FP32) | CPU P50 / P95 (ms) | Standalone RSS (MB) | `torch` / `transformers` Imported |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, info in onnx_summary.items():
        ps = info["standalone_profile"]
        md_parts.append(
            f"| `{name}` | `{info['params']:,}` | `{info['fp32_size_mb']:.2f} / {info['int8_size_mb']:.2f}` "
            f"| `{info['max_abs_err_nodes_fp32']:.2e}` | `{info['max_abs_err_abstain_fp32']:.2e}` "
            f"| `{ps['latency_p50_ms']:.2f} / {ps['latency_p95_ms']:.2f}` | `{ps['peak_rss_mb']:.1f}` "
            f"| `{ps['torch_imported']}` / `{ps['transformers_imported']}` |"
        )
    md_parts.append("")
    md_parts.append(render_scoreboard_markdown("1. Structured Domain Suite — Full Holdout (n=360)", synth_full_reps))
    md_parts.append(render_scoreboard_markdown("2. Structured Domain Suite — Matched Frontier Holdout incl. BGE-v2-m3 (n=36)", synth_bge_reps))
    md_parts.append(render_scoreboard_markdown("3. Public Multi-Hop Benchmarks — Full Holdout (n=375)", pub_full_reps))
    md_parts.append(render_scoreboard_markdown("4. Public Multi-Hop Benchmarks — Matched Frontier Holdout incl. BGE-v2-m3 (n=24)", pub_bge_reps))

    md_path = args.out_dir / "refinement_v2_benchmark.md"
    json_path = args.out_dir / "refinement_v2_benchmark.json"
    md_text = "\n".join(md_parts)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "onnx_summary": onnx_summary,
                "synthetic_full": [r.to_dict() for r in synth_full_reps],
                "synthetic_bge_matched": [r.to_dict() for r in synth_bge_reps],
                "public_full": [r.to_dict() for r in pub_full_reps],
                "public_bge_matched": [r.to_dict() for r in pub_bge_reps],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[Refinement] Saved report to {md_path} and {json_path}\n", flush=True)
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
