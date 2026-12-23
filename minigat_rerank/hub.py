"""Hugging Face Hub & local bundle loader (`from_pretrained`) — zero PyTorch, zero transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker

DEFAULT_HF_REPO = "aramiskessler/minigat-rerank-v0.1.0"


def from_pretrained(
    repo_id_or_path: str | Path = DEFAULT_HF_REPO,
    mode: Literal["ultralight", "hybrid"] = "ultralight",
    use_int8: bool = False,
    num_threads: int = 2,
    stage1_threads: int = 4,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
) -> OnnxMiniGATReranker:
    """Load an ONNX MiniGAT-Rerank engine from a local bundle directory or Hugging Face Hub repo.

    Expected bundle layout (local or HF repo):
      - `ultralight/`: `model_fp32.onnx`, `model_int8.onnx`, `runtime_config.json` (or flat root)
      - `hybrid/`: `model_fp32.onnx`, `model_int8.onnx`, `runtime_config.json`
      - `minilm_l6/`: `model_int8.onnx`, `tokenizer.json` (required when `mode="hybrid"`)
    """
    local_candidate = Path(repo_id_or_path)
    if local_candidate.exists():
        root = local_candidate
    else:
        from huggingface_hub import snapshot_download

        allow_patterns = (
            ["ultralight/*", "model_*.onnx", "runtime_config.json"]
            if mode == "ultralight"
            else ["hybrid/*", "minilm_l6/*", "model_*.onnx", "runtime_config.json"]
        )
        root = Path(
            snapshot_download(
                repo_id=str(repo_id_or_path),
                revision=revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                allow_patterns=allow_patterns,
            )
        )

    # Resolve bundle directory (nested `ultralight/` or `hybrid/`, or flat root)
    bundle_dir = root / mode if (root / mode).is_dir() else root

    stage1 = None
    if mode == "hybrid":
        minilm_dir = root / "minilm_l6"
        if not minilm_dir.is_dir():
            # Fallback sibling directory convention (`artifacts/models/minilm_l6`)
            alt = bundle_dir.parent.parent / "minilm_l6"
            if alt.is_dir():
                minilm_dir = alt
            else:
                raise FileNotFoundError(
                    f"Hybrid mode requires `minilm_l6/model_int8.onnx` and `tokenizer.json` under {root}"
                )
        stage1 = PureOnnxMiniLMScorer(
            onnx_path=minilm_dir / "model_int8.onnx",
            tokenizer_json_path=minilm_dir / "tokenizer.json",
            num_threads=stage1_threads,
        )

    return OnnxMiniGATReranker.from_bundle(
        bundle_dir=bundle_dir,
        use_int8=use_int8,
        stage1_scorer=stage1,
        num_threads=num_threads,
    )
