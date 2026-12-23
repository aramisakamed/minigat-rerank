"""Parallel CPU precomputation of Stage-1 MiniLM-L-6-v2 ONNX INT8 scores for train splits."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.retrieval.stage1_scorers import MiniLMCrossEncoderBaseline, ScoreCache
from minigat_rerank.schema import SubgraphSample


def _score_chunk(args: tuple[int, list[dict], str, int]) -> list[tuple[str, dict[str, float]]]:
    worker_id, raw_samples, model_dir_str, num_threads = args
    os.environ["HF_HUB_OFFLINE"] = "1"
    scorer = MiniLMCrossEncoderBaseline(
        model_dir=Path(model_dir_str),
        quantized_int8=True,
        num_threads=num_threads,
        cache_path=None,
    )
    scorer.ensure_loaded()
    results: list[tuple[str, dict[str, float]]] = []
    t0 = time.perf_counter()
    for idx, raw in enumerate(raw_samples, start=1):
        sample = SubgraphSample.from_dict(raw)
        scores, _ = scorer.score_nodes(sample, use_cache=False)
        results.append((sample.sample_id, scores))
        if idx % 100 == 0 or idx == len(raw_samples):
            elapsed = time.perf_counter() - t0
            print(f"  [worker {worker_id}] {idx}/{len(raw_samples)} ({elapsed:.1f}s)", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Stage-1 MiniLM INT8 scores for train splits.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[
            Path("artifacts/datasets/synthetic/train.jsonl"),
            Path("artifacts/datasets/public/train.jsonl"),
        ],
    )
    parser.add_argument("--cache-path", type=Path, default=Path("artifacts/cache/minilm_int8_scores.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models/minilm_l6"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    args = parser.parse_args()

    cache = ScoreCache(args.cache_path)
    missing: list[dict] = []
    seen: set[str] = set()
    for p in args.inputs:
        if not p.exists():
            continue
        for s in load_jsonl(p):
            if s.sample_id in seen:
                continue
            seen.add(s.sample_id)
            cached = cache.get(s.sample_id)
            if cached is None or len(cached) != len(s.nodes):
                missing.append(s.to_dict())

    print(f"[Stage-1 Precompute] Total unique={len(seen)}, already cached={len(seen)-len(missing)}, to compute={len(missing)}", flush=True)
    if not missing:
        return

    chunks: list[list[dict]] = [[] for _ in range(args.workers)]
    for i, item in enumerate(missing):
        chunks[i % args.workers].append(item)

    worker_args = [
        (wid, chunk, str(args.model_dir), args.threads_per_worker)
        for wid, chunk in enumerate(chunks)
        if chunk
    ]

    t0 = time.perf_counter()
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0
    with ProcessPoolExecutor(max_workers=len(worker_args)) as ex:
        for chunk_res in ex.map(_score_chunk, worker_args):
            with args.cache_path.open("a", encoding="utf-8") as fh:
                for sid, scores in chunk_res:
                    fh.write(json.dumps({"sample_id": sid, "scores": scores}) + "\n")
                    total_written += 1

    print(f"[Stage-1 Precompute] Wrote {total_written} new sample score entries in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
