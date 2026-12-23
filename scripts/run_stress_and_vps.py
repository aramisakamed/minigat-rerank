"""Run Noisy Graph Stress Test (20% edge drop + paraphrased queries) AND read-only VPS Mega-DAG smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from minigat_rerank.adapters.crag_memory import CRAGMemoryRerankAdapter
from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.data.stress import build_noisy_graph_stress_set
from minigat_rerank.eval.metrics import evaluate_predictions, render_scoreboard_markdown
from minigat_rerank.retrieval.bm25 import BM25Baseline
from minigat_rerank.retrieval.ppr import FourHeadPPRBaseline
from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker


def run_noisy_stress_benchmark(
    synth_val_path: Path,
    synth_test_path: Path,
    ultralight_bundle: Path,
    hybrid_bundle: Path,
    minilm_dir: Path,
    edge_drop: float = 0.20,
    noise_ratio: float = 0.10,
) -> tuple[str, list[dict[str, Any]]]:
    synth_val = load_jsonl(synth_val_path)
    synth_test = load_jsonl(synth_test_path)
    stressed_test = build_noisy_graph_stress_set(
        synth_test,
        edge_drop_rate=edge_drop,
        noise_edge_ratio=noise_ratio,
        paraphrase_queries=True,
        seed=2026,
    )

    # Pre-score stressed_test with pure zero-PyTorch MiniLM INT8 (only 360 short samples -> ~1.5 min, or cache!)
    stress_cache_path = Path("artifacts/cache/minilm_int8_noisy_stress.jsonl")
    stress_s1_map: dict[str, dict[str, float]] = {}
    if stress_cache_path.exists():
        for line in stress_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                stress_s1_map[row["sample_id"]] = row["scores"]

    pure_s1 = PureOnnxMiniLMScorer(
        onnx_path=minilm_dir / "model_int8.onnx",
        tokenizer_json_path=minilm_dir / "tokenizer.json",
        num_threads=4,
    )
    missing = [s for s in stressed_test if s.sample_id not in stress_s1_map]
    if missing:
        print(f"[Stress Test] Scoring {len(missing)} paraphrased stress queries with PureOnnxMiniLMScorer...", flush=True)
        stress_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with stress_cache_path.open("a", encoding="utf-8") as fh:
            for idx, s in enumerate(missing, start=1):
                sc, _ = pure_s1.score_nodes(s)
                stress_s1_map[s.sample_id] = sc
                fh.write(json.dumps({"sample_id": s.sample_id, "scores": sc}) + "\n")
                if idx % 60 == 0 or idx == len(missing):
                    print(f"  [stress minilm] {idx}/{len(missing)}", flush=True)

    # Load clean val MiniLM cache for calibration
    clean_cache = Path("artifacts/cache/minilm_int8_scores.jsonl")
    clean_s1_map: dict[str, dict[str, float]] = {}
    if clean_cache.exists():
        for line in clean_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                clean_s1_map[row["sample_id"]] = row["scores"]
    combined_s1 = {**clean_s1_map, **stress_s1_map}

    # Lightweight wrapper for MiniLM pure baseline on stressed test
    from minigat_rerank.retrieval.bm25 import BaseReranker

    class CachedMiniLM(BaseReranker):
        name = "minilm_l6_onnx_int8"

        def score_nodes(self, sample):
            sc = combined_s1[sample.sample_id]
            max_s = max(sc.values()) if sc else 0.0
            return sc, max(0.0, min(1.0, 1.0 - max_s))

    models = [
        BM25Baseline(),
        FourHeadPPRBaseline(),
        CachedMiniLM(),
        OnnxMiniGATReranker.from_bundle(ultralight_bundle, use_int8=False),
        OnnxMiniGATReranker.from_bundle(hybrid_bundle, use_int8=False, stage1_scores_map=combined_s1),
    ]

    reports = []
    for m in models:
        thr = m.calibrate_abstain_threshold(synth_val, target_fpir=0.05)
        res = [m.rerank(s) for s in stressed_test]
        reports.append(evaluate_predictions(m.name, stressed_test, res, abstain_threshold=thr))

    md = render_scoreboard_markdown(
        f"Noisy Graph Stress Test (20% Edge Drop + 10% Noise Edges + Paraphrased Queries, n={len(stressed_test)})",
        reports,
    )
    return md, [r.to_dict() for r in reports]


def run_vps_megadag_smoke_test(
    db_path: Path,
    ultralight_bundle: Path,
    hybrid_bundle: Path,
    minilm_dir: Path,
) -> dict[str, Any]:
    """Strict read-only live smoke test against the real VPS Mega-DAG SQLite."""
    if not db_path.exists():
        return {"skipped": True, "reason": f"{db_path} not found"}

    ul_engine = OnnxMiniGATReranker.from_bundle(ultralight_bundle, use_int8=False, num_threads=2)
    hy_s1 = PureOnnxMiniLMScorer(minilm_dir / "model_int8.onnx", minilm_dir / "tokenizer.json", num_threads=4)
    hy_engine = OnnxMiniGATReranker.from_bundle(hybrid_bundle, use_int8=False, stage1_scorer=hy_s1, num_threads=2)

    # Real queries spanning in-domain multi-hop, temporal/deprecated, biomed vs clinical boundary, and OOD!
    test_cases = [
        {
            "id": "biomed_in_domain",
            "category": "in_domain_biomed",
            "expected_abstain": False,
            "query": "How does an uncompetitive inhibitor affect Vmax and Km in enzyme kinetics?",
            "domain": "biomed",
            "entities": ["uncompetitive-inhibition-kinetics", "Vmax", "Km"],
        },
        {
            "id": "biomed_vs_clinical_cross_domain",
            "category": "ood_cross_domain",
            "expected_abstain": True,
            "query": "What is the recommended initial IV loading dose of vancomycin in septic ICU patients with AKI?",
            "domain": "clinical_icu",
            "entities": ["vancomycin", "septic_aki"],
        },
        {
            "id": "uncompetitive_kinetics_clinical_mismatch",
            "category": "ood_domain_mismatch",
            "expected_abstain": True,
            "query": "Uncompetitive inhibition kinetics protocol for emergency pediatric trauma transfusion?",
            "domain": "clinical_trauma",
            "entities": ["pediatric_trauma_transfusion"],
        },
        {
            "id": "postgres_rls_in_domain",
            "category": "in_domain_sql",
            "expected_abstain": False,
            "query": "How to enforce PostgreSQL row level security policy safely without bypassing tenant isolation?",
            "domain": "postgres_rls",
            "entities": ["postgres_rls"],
        },
        {
            "id": "cybersec_in_domain",
            "category": "in_domain_cybersec",
            "expected_abstain": False,
            "query": "How to harden VPS SSH and firewall rules against brute force and lateral movement?",
            "domain": "vps_devops",
            "entities": ["vps_devops", "ssh"],
        },
        {
            "id": "ood_agritech",
            "category": "ood_cross_domain",
            "expected_abstain": True,
            "query": "What variable-rate soil phosphorus threshold triggers fertigation in no-till soybean plots?",
            "domain": "agritech",
            "entities": ["soybean_phosphorus"],
        },
        {
            "id": "ood_aviation",
            "category": "ood_cross_domain",
            "expected_abstain": True,
            "query": "What is the minimum V1 takeoff decision speed correction for wet runway slush on Boeing 737 MAX?",
            "domain": "aviation",
            "entities": ["boeing_737_max", "v1_slush"],
        },
    ]

    out: dict[str, Any] = {"db_path": str(db_path), "read_only": True, "modes": {}}
    for mode_name, eng in (("ultralight_v2_onnx", ul_engine), ("hybrid_v2_onnx", hy_engine)):
        adapter = CRAGMemoryRerankAdapter(db_path, engine=eng, read_only=True, seed_limit=12, expand_hops=2, max_subgraph_nodes=32)
        rows = []
        ood_total = 0
        ood_fp = 0
        in_total = 0
        in_kept = 0
        dep_leaks = 0
        lats = []
        try:
            for tc in test_cases:
                res = adapter.retrieve_and_rerank(
                    query=tc["query"],
                    top_k=3,
                    query_domain=tc["domain"],
                    query_entities=tc["entities"],
                )
                lats.append(res["latency_ms"])
                top3 = [
                    {
                        "node_id": n["node_id"],
                        "score": round(n["score"], 3),
                        "deprecated": n["is_deprecated"],
                    }
                    for n in res["ranked_nodes"][:3]
                ]
                if tc["expected_abstain"]:
                    ood_total += 1
                    if not res["abstain"]:
                        ood_fp += 1
                else:
                    in_total += 1
                    if not res["abstain"]:
                        in_kept += 1
                    if any(n["deprecated"] for n in top3):
                        dep_leaks += 1

                rows.append(
                    {
                        "id": tc["id"],
                        "expected_abstain": tc["expected_abstain"],
                        "abstain": res["abstain"],
                        "abstain_prob": round(res["abstain_prob"], 4),
                        "latency_ms": round(res["latency_ms"], 2),
                        "subgraph": res["subgraph_stats"],
                        "top3": top3,
                    }
                )
        finally:
            adapter.close()

        lats_sorted = sorted(lats)
        p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
        out["modes"][mode_name] = {
            "p50_latency_ms": round(p50, 2),
            "ood_fpir": round(ood_fp / max(1, ood_total), 4),
            "ood_abstain_rate": round(1.0 - ood_fp / max(1, ood_total), 4),
            "in_domain_kept_rate": round(in_kept / max(1, in_total), 4),
            "deprecated_in_top3_count": dep_leaks,
            "cases": rows,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Noisy Graph Stress Test + Read-Only VPS Mega-DAG smoke test.")
    parser.add_argument("--ultralight-bundle", type=Path, default=Path("artifacts/models/bm25_minigat_3L_v2/onnx"))
    parser.add_argument("--hybrid-bundle", type=Path, default=Path("artifacts/models/minilm_minigat_3L_v2/onnx"))
    parser.add_argument("--minilm-dir", type=Path, default=Path("artifacts/models/minilm_l6"))
    parser.add_argument("--vps-db", type=Path, default=None, help="Optional path to an external bi-temporal SQLite DAG for read-only smoke test.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args()

    # Fallback to v1 bundles if v2 hasn't finished yet
    ul_bundle = args.ultralight_bundle if args.ultralight_bundle.exists() else Path("artifacts/models/bm25_minigat_3L/onnx")
    hy_bundle = args.hybrid_bundle if args.hybrid_bundle.exists() else Path("artifacts/models/minilm_minigat_3L/onnx")

    stress_md, stress_json = run_noisy_stress_benchmark(
        synth_val_path=Path("artifacts/datasets/synthetic/val.jsonl"),
        synth_test_path=Path("artifacts/datasets/synthetic/test.jsonl"),
        ultralight_bundle=ul_bundle,
        hybrid_bundle=hy_bundle,
        minilm_dir=args.minilm_dir,
    )
    if args.vps_db is not None:
        vps_res = run_vps_megadag_smoke_test(
            db_path=args.vps_db,
            ultralight_bundle=ul_bundle,
            hybrid_bundle=hy_bundle,
            minilm_dir=args.minilm_dir,
        )
    else:
        vps_res = {"skipped": True, "reason": "No --vps-db path provided."}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_md = (
        "# Noisy Graph Stress Test & Bi-Temporal SQLite Smoke Test\n\n"
        + stress_md
        + "\n## Bi-Temporal SQLite Read-Only Smoke Test\n\n"
        + "```json\n"
        + json.dumps(vps_res, indent=2, ensure_ascii=False)
        + "\n```\n"
    )
    (args.out_dir / "stress_and_vps_report.md").write_text(report_md, encoding="utf-8")
    (args.out_dir / "stress_and_vps_report.json").write_text(
        json.dumps({"stress_test": stress_json, "vps_smoke_test": vps_res}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(report_md, flush=True)


if __name__ == "__main__":
    main()
