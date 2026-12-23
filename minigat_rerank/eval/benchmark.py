"""Isolated CPU latency (P50/P95 ms/query) and peak RSS (MB) benchmarking utility."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from minigat_rerank.data.splits import load_jsonl


def profile_reranker_in_process(
    reranker: Any,
    samples: list[Any],
    warmup: int = 5,
) -> dict[str, float]:
    """Measure uncached CPU latency P50/P95 (ms/query) and process peak RSS (MB)."""
    import resource

    import psutil

    if hasattr(reranker, "ensure_loaded"):
        reranker.ensure_loaded()

    # Warmup without cache
    for s in samples[: min(warmup, len(samples))]:
        if hasattr(reranker, "cache"):
            reranker.score_nodes(s, use_cache=False)
        else:
            reranker.score_nodes(s)

    latencies_ms: list[float] = []
    for s in samples:
        t0 = time.perf_counter()
        if hasattr(reranker, "cache"):
            reranker.score_nodes(s, use_cache=False)
        else:
            reranker.score_nodes(s)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Linux ru_maxrss is in KiB
    max_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    curr_rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    peak_rss_mb = max(max_rss_kb / 1024.0, curr_rss_mb)

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "latency_p50_ms": float(np.percentile(arr, 50)) if len(arr) else 0.0,
        "latency_p95_ms": float(np.percentile(arr, 95)) if len(arr) else 0.0,
        "peak_rss_mb": float(peak_rss_mb),
    }


def profile_baseline_subprocess(
    baseline_key: str,
    samples_jsonl: Path,
    sample_limit: int = 30,
    warmup: int = 5,
    extra_args: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Run profiling in a fresh Python subprocess so peak RSS is isolated per model."""
    payload = json.dumps(
        {
            "baseline_key": baseline_key,
            "samples_jsonl": str(samples_jsonl),
            "sample_limit": sample_limit,
            "warmup": warmup,
            "extra_args": extra_args or {},
        }
    )
    cmd = [
        sys.executable,
        "-m",
        "minigat_rerank.eval.benchmark",
        payload,
    ]
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Unexpected profiler output: {proc.stdout}\n{proc.stderr}")


def _build_baseline_for_profile(key: str, extra: dict[str, Any]) -> Any:
    if key == "bm25":
        from minigat_rerank.retrieval.bm25 import BM25Baseline

        return BM25Baseline()
    if key == "bm25_4head_ppr":
        from minigat_rerank.retrieval.ppr import FourHeadPPRBaseline

        return FourHeadPPRBaseline()
    if key == "minilm_l6_onnx_int8":
        from minigat_rerank.retrieval.stage1_scorers import MiniLMCrossEncoderBaseline

        return MiniLMCrossEncoderBaseline(
            model_dir=Path(extra.get("model_dir", "artifacts/models/minilm_l6")),
            quantized_int8=True,
            cache_path=None,
        )
    if key == "minilm_l6_onnx_fp32":
        from minigat_rerank.retrieval.stage1_scorers import MiniLMCrossEncoderBaseline

        return MiniLMCrossEncoderBaseline(
            model_dir=Path(extra.get("model_dir", "artifacts/models/minilm_l6")),
            quantized_int8=False,
            cache_path=None,
        )
    if key == "bge_reranker_v2_m3":
        from minigat_rerank.retrieval.stage1_scorers import BGERerankerBaseline

        return BGERerankerBaseline(cache_path=None)
    if key == "minigat_onnx":
        from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker

        return OnnxMiniGATReranker(
            onnx_path=Path(extra["onnx_path"]),
            abstain_threshold=float(extra.get("abstain_threshold", 0.5)),
            num_threads=int(extra.get("num_threads", 2)),
        )
    if key == "minilm_plus_minigat_onnx":
        from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer
        from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker

        minilm_dir = Path(extra.get("minilm_dir", "artifacts/models/minilm_l6"))
        s1 = PureOnnxMiniLMScorer(
            onnx_path=minilm_dir / "model_int8.onnx",
            tokenizer_json_path=minilm_dir / "tokenizer.json",
            num_threads=4,
        )
        return OnnxMiniGATReranker(
            onnx_path=Path(extra["onnx_path"]),
            abstain_threshold=float(extra.get("abstain_threshold", 0.5)),
            num_threads=int(extra.get("num_threads", 2)),
            stage1_scorer=s1,
        )
    raise ValueError(f"Unknown baseline_key: {key}")


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1])
    all_samples = load_jsonl(Path(cfg["samples_jsonl"]))
    subset = all_samples[: int(cfg["sample_limit"])]
    model = _build_baseline_for_profile(cfg["baseline_key"], cfg.get("extra_args", {}))
    stats = profile_reranker_in_process(model, subset, warmup=int(cfg.get("warmup", 5)))
    print(json.dumps(stats))
