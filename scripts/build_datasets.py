"""Build synthetic and public benchmark datasets and verify strict anti-leakage guarantees."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from minigat_rerank.data.public_benchmarks import load_public_benchmarks_from_hf
from minigat_rerank.data.splits import (
    assert_zero_leakage,
    check_split_leakage,
    save_jsonl,
    split_by_graph_id,
)
from minigat_rerank.data.synthetic_gen import generate_synthetic_suite
from minigat_rerank.schema import SubgraphSample


def _summarize_split(samples: list[SubgraphSample]) -> dict:
    return {
        "total": len(samples),
        "graphs": len({s.graph_id for s in samples}),
        "by_source": dict(Counter(s.source for s in samples)),
        "by_slice": dict(Counter(s.slice_type for s in samples)),
        "avg_nodes": round(sum(len(s.nodes) for s in samples) / max(1, len(samples)), 2),
        "avg_edges": round(sum(len(s.edges) for s in samples) / max(1, len(samples)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MiniGAT-Rerank datasets (synthetic + public).")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_protocol.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--skip-public", action="store_true", help="Build only deterministic synthetic suite.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    synth_cfg = cfg["datasets"]["synthetic"]
    pub_cfg = cfg["datasets"]["public"]

    # 1. Deterministic structured-domain suite
    print("[1/3] Generating deterministic structured-domain suite (Cybersec, SQL Lineage, Code AST)...")
    synth_all = generate_synthetic_suite(
        num_graphs_per_domain=int(synth_cfg["num_graphs_per_domain"]),
        queries_per_graph=int(synth_cfg["queries_per_graph"]),
        seed=seed,
    )
    s_train, s_val, s_test = split_by_graph_id(
        synth_all,
        train_ratio=float(synth_cfg["split_ratios"]["train"]),
        val_ratio=float(synth_cfg["split_ratios"]["val"]),
        seed=seed,
    )
    synth_splits = {"train": s_train, "val": s_val, "test": s_test}
    synth_leak = assert_zero_leakage(
        synth_splits,
        check_source_docs=True,
        check_synthetic_entities=True,
    )
    print(f"    Synthetic anti-leakage audit: {synth_leak.summary()}")

    for split_name, items in synth_splits.items():
        save_jsonl(items, args.out_dir / "synthetic" / f"{split_name}.jsonl")

    summary: dict = {
        "synthetic": {k: _summarize_split(v) for k, v in synth_splits.items()},
        "synthetic_leakage": synth_leak.summary(),
    }

    # 2. Public multi-hop benchmarks (HotpotQA, MuSiQue, MultiHop-RAG)
    if not args.skip_public:
        print("[2/3] Downloading & converting public multi-hop benchmarks (HotpotQA, MuSiQue, MultiHop-RAG)...")
        pub_splits = load_public_benchmarks_from_hf(
            hotpotqa_max_train=int(pub_cfg["hotpotqa_max_train"]),
            hotpotqa_max_val=int(pub_cfg["hotpotqa_max_val"]),
            hotpotqa_max_test=int(pub_cfg["hotpotqa_max_test"]),
            musique_max_train=int(pub_cfg["musique_max_train"]),
            musique_max_val=int(pub_cfg["musique_max_val"]),
            musique_max_test=int(pub_cfg["musique_max_test"]),
            multihop_rag_max_val=int(pub_cfg["multihop_rag_max_val"]),
            multihop_rag_max_test=int(pub_cfg["multihop_rag_max_test"]),
        )
        # Strict check on graph_id & normalized query overlap across public train/val/test
        pub_leak = assert_zero_leakage(
            pub_splits,
            check_source_docs=False,
            check_synthetic_entities=False,
        )
        # Also record Wikipedia/news corpus doc reuse across splits for full scientific transparency
        pub_doc_check = check_split_leakage(
            pub_splits,
            check_source_docs=True,
            check_synthetic_entities=False,
        )
        print(f"    Public graph/query anti-leakage audit: {pub_leak.summary()}")
        print(
            "    Public shared corpus-doc overlap diagnostic (Wikipedia/news reuse): "
            f"{ {k: len(v) for k, v in pub_doc_check.source_doc_overlaps.items()} }"
        )

        for split_name, items in pub_splits.items():
            save_jsonl(items, args.out_dir / "public" / f"{split_name}.jsonl")

        # Combined splits
        combined = {
            split_name: synth_splits[split_name] + pub_splits[split_name]
            for split_name in ("train", "val", "test")
        }
        assert_zero_leakage(combined, check_source_docs=False, check_synthetic_entities=True)
        for split_name, items in combined.items():
            save_jsonl(items, args.out_dir / "combined" / f"{split_name}.jsonl")

        summary["public"] = {k: _summarize_split(v) for k, v in pub_splits.items()}
        summary["public_leakage"] = pub_leak.summary()
        summary["combined"] = {k: _summarize_split(v) for k, v in combined.items()}

    print("[3/3] Writing dataset manifest...")
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
