"""Stage-1 neural cross-encoder baselines and score caching.

Provides:
- ScoreCache: deterministic disk cache keyed by (model_id, sample_id, node_id).
- MiniLMCrossEncoderBaseline: cross-encoder/ms-marco-MiniLM-L-6-v2 exported to ONNX (FP32 / INT8)
  and executed via onnxruntime on CPU. Also acts as Stage-1 text scorer for Hybrid Mini-GATv2.
- BGERerankerBaseline: BAAI/bge-reranker-v2-m3 (568M) frontier open-source baseline on CPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from minigat_rerank.retrieval.bm25 import BaseReranker, sigmoid
from minigat_rerank.schema import SubgraphSample


class ScoreCache:
    """Persistent JSONL cache of per-sample node scores keyed by (model_tag, sample_id)."""

    def __init__(self, cache_path: Path | None) -> None:
        self.cache_path = cache_path
        self._data: dict[str, dict[str, float]] = {}
        if cache_path is not None and cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    self._data[str(row["sample_id"])] = {
                        str(k): float(v) for k, v in row["scores"].items()
                    }

    def get(self, sample_id: str) -> dict[str, float] | None:
        return self._data.get(sample_id)

    def put(self, sample_id: str, scores: dict[str, float]) -> None:
        self._data[sample_id] = scores
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"sample_id": sample_id, "scores": scores}) + "\n")


def _load_tokenizer_cached_first(model_id: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_id)


def _export_minilm_to_onnx(
    model_id: str,
    onnx_fp32_path: Path,
    onnx_int8_path: Path | None = None,
) -> None:
    """Export Hugging Face cross-encoder to ONNX FP32 and optional dynamic INT8."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    dummy = tokenizer(
        ["query example"],
        ["candidate passage text"],
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    input_names = ["input_ids", "attention_mask"]
    inputs: tuple[Any, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }

    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        inputs = (*inputs, dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    class Wrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
            if token_type_ids is not None:
                return self.inner(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).logits
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = Wrapper(model)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            inputs,
            str(onnx_fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    if onnx_int8_path is not None:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QUInt8,
        )


class MiniLMCrossEncoderBaseline(BaseReranker):
    """Baseline 3 + Stage-1 scorer: cross-encoder/ms-marco-MiniLM-L-6-v2 on ONNX Runtime CPU."""

    name = "minilm_l6_onnx"

    def __init__(
        self,
        model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_dir: Path = Path("artifacts/models/minilm_l6"),
        quantized_int8: bool = True,
        max_length: int = 256,
        num_threads: int = 4,
        cache_path: Path | None = None,
        abstain_threshold: float = 0.50,
    ) -> None:
        super().__init__(abstain_threshold=abstain_threshold)
        self.model_id = model_id
        self.model_dir = Path(model_dir)
        self.quantized_int8 = quantized_int8
        self.max_length = max_length
        self.num_threads = num_threads
        self.cache = ScoreCache(cache_path) if cache_path is not None else None
        self.name = "minilm_l6_onnx_int8" if quantized_int8 else "minilm_l6_onnx_fp32"
        self._tokenizer: Any = None
        self._session: ort.InferenceSession | None = None
        self._input_names: list[str] = []

    def ensure_loaded(self) -> None:
        if self._session is not None:
            return

        fp32_path = self.model_dir / "model_fp32.onnx"
        int8_path = self.model_dir / "model_int8.onnx"
        target_path = int8_path if self.quantized_int8 else fp32_path

        if not target_path.exists():
            _export_minilm_to_onnx(
                self.model_id,
                onnx_fp32_path=fp32_path,
                onnx_int8_path=int8_path if self.quantized_int8 else None,
            )

        self._tokenizer = _load_tokenizer_cached_first(self.model_id)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(target_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]

    def score_texts(self, query: str, texts: list[str], batch_size: int = 32) -> list[float]:
        """Return sigmoid-normalized relevance probabilities in (0, 1) for each passage."""
        if not texts:
            return []
        self.ensure_loaded()
        assert self._session is not None and self._tokenizer is not None

        # Sort by text length to minimize padding waste, then restore original order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [0.0] * len(texts)
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_texts = [texts[i] for i in batch_idx]
            enc = self._tokenizer(
                [query] * len(batch_texts),
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feed = {
                name: enc[name].astype(np.int64)
                for name in self._input_names
                if name in enc
            }
            logits = self._session.run(["logits"], feed)[0].reshape(-1)
            for idx, logit in zip(batch_idx, logits):
                out[idx] = float(sigmoid(float(logit)))
        return out

    def score_nodes(
        self,
        sample: SubgraphSample,
        use_cache: bool = True,
    ) -> tuple[dict[str, float], float]:
        if use_cache and self.cache is not None:
            cached = self.cache.get(sample.sample_id)
            if cached is not None and len(cached) == len(sample.nodes):
                max_s = max(cached.values()) if cached else 0.0
                return cached, float(np.clip(1.0 - max_s, 0.0, 1.0))

        texts = [f"{n.title}. {n.text}".strip(". ") for n in sample.nodes]
        probs = self.score_texts(sample.query, texts)
        scores = {node.node_id: float(probs[i]) for i, node in enumerate(sample.nodes)}

        if use_cache and self.cache is not None:
            self.cache.put(sample.sample_id, scores)

        max_s = max(scores.values()) if scores else 0.0
        abstain_prob = float(np.clip(1.0 - max_s, 0.0, 1.0))
        return scores, abstain_prob


class BGERerankerBaseline(BaseReranker):
    """Baseline 4: BAAI/bge-reranker-v2-m3 (568M) frontier open-source baseline on CPU."""

    name = "bge_reranker_v2_m3"

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 256,
        num_threads: int = 8,
        use_bf16: bool = True,
        cache_path: Path | None = None,
        abstain_threshold: float = 0.50,
    ) -> None:
        super().__init__(abstain_threshold=abstain_threshold)
        self.model_id = model_id
        self.max_length = max_length
        self.num_threads = num_threads
        self.use_bf16 = use_bf16
        self.cache = ScoreCache(cache_path) if cache_path is not None else None
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def torch_dtype(self) -> Any:
        import torch

        return torch.bfloat16 if self.use_bf16 else torch.float32

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification

        torch.set_num_threads(self.num_threads)
        self._tokenizer = _load_tokenizer_cached_first(self.model_id)
        try:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id,
                dtype=self.torch_dtype,
                local_files_only=True,
            )
        except Exception:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id,
                dtype=self.torch_dtype,
            )
        self._model.eval()

    def score_texts(self, query: str, texts: list[str], batch_size: int = 32) -> list[float]:
        if not texts:
            return []
        import torch

        self.ensure_loaded()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [0.0] * len(texts)
        with torch.no_grad():
            for start in range(0, len(order), batch_size):
                batch_idx = order[start : start + batch_size]
                batch_texts = [texts[i] for i in batch_idx]
                enc = self._tokenizer(
                    [query] * len(batch_texts),
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self._model(**enc, return_dict=True).logits.view(-1).float().cpu().numpy()
                for idx, logit in zip(batch_idx, logits):
                    out[idx] = float(sigmoid(float(logit)))
        return out

    def score_nodes(
        self,
        sample: SubgraphSample,
        use_cache: bool = True,
    ) -> tuple[dict[str, float], float]:
        if use_cache and self.cache is not None:
            cached = self.cache.get(sample.sample_id)
            if cached is not None and len(cached) == len(sample.nodes):
                max_s = max(cached.values()) if cached else 0.0
                return cached, float(np.clip(1.0 - max_s, 0.0, 1.0))

        texts = [f"{n.title}. {n.text}".strip(". ") for n in sample.nodes]
        probs = self.score_texts(sample.query, texts)
        scores = {node.node_id: float(probs[i]) for i, node in enumerate(sample.nodes)}

        if use_cache and self.cache is not None:
            self.cache.put(sample.sample_id, scores)

        max_s = max(scores.values()) if scores else 0.0
        abstain_prob = float(np.clip(1.0 - max_s, 0.0, 1.0))
        return scores, abstain_prob


def get_onnx_model_size_mb(path: Path) -> float:
    if not path.exists():
        return math.nan
    return path.stat().st_size / (1024.0 * 1024.0)
