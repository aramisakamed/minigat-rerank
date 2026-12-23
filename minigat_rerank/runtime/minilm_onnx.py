"""Pure-CPU ONNX Runtime Stage-1 MiniLM scorer using Rust `tokenizers` (ZERO PyTorch, ZERO transformers)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from minigat_rerank.schema import SubgraphSample


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class PureOnnxMiniLMScorer:
    """Zero-PyTorch, zero-transformers Stage-1 cross-encoder using `tokenizers` + `onnxruntime`."""

    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer_json_path: Path | str,
        max_length: int = 256,
        num_threads: int = 4,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer_json_path = Path(tokenizer_json_path)
        self.max_length = max_length
        self.num_threads = num_threads

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_json_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self.session.get_inputs()]

    def score_texts(self, query: str, texts: list[str], batch_size: int = 32) -> list[float]:
        if not texts:
            return []
        out: list[float] = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            pairs = [(query, t) for t in batch_texts]
            encodings = self.tokenizer.encode_batch(pairs)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            token_type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)

            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self._input_names:
                feed["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feed["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = token_type_ids

            logits = self.session.run(["logits"], feed)[0].reshape(-1)
            out.extend(_sigmoid(float(x)) for x in logits)
        return out

    def score_nodes(self, sample: SubgraphSample) -> tuple[dict[str, float], float]:
        texts = [f"{n.title}. {n.text}".strip(". ") for n in sample.nodes]
        probs = self.score_texts(sample.query, texts)
        scores = {node.node_id: float(probs[i]) for i, node in enumerate(sample.nodes)}
        max_s = max(scores.values()) if scores else 0.0
        return scores, float(np.clip(1.0 - max_s, 0.0, 1.0))
