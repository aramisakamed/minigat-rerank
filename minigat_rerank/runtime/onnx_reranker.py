"""Pure-CPU ONNX Runtime inference for MiniGAT-Rerank (zero PyTorch runtime dependency).

Exposes:
- OnnxMiniGATReranker: drop-in BaseReranker backed exclusively by NumPy + onnxruntime.
- rerank(query, nodes, edges, ...) -> {"ranked_nodes": ..., "abstain": bool, "confidence": float}
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from minigat_rerank.features import build_subgraph_tensors
from minigat_rerank.retrieval.bm25 import BaseReranker
from minigat_rerank.schema import EdgeRecord, NodeRecord, SubgraphSample


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class OnnxMiniGATReranker(BaseReranker):
    """Zero-PyTorch CPU reranker powered by onnxruntime + deterministic NumPy features."""

    def __init__(
        self,
        onnx_path: Path | str,
        abstain_threshold: float = 0.50,
        max_nodes: int = 64,
        num_threads: int = 2,
        stage1_scorer: Any | None = None,
        stage1_scores_map: dict[str, dict[str, float]] | None = None,
        name: str = "minigat_v2_onnx",
    ) -> None:
        super().__init__(abstain_threshold=abstain_threshold)
        self.name = name
        self.onnx_path = Path(onnx_path)
        self.max_nodes = max_nodes
        self.num_threads = num_threads
        self.stage1_scorer = stage1_scorer
        self.stage1_scores_map = stage1_scores_map

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path | str,
        use_int8: bool = False,
        stage1_scorer: Any | None = None,
        stage1_scores_map: dict[str, dict[str, float]] | None = None,
        num_threads: int = 2,
    ) -> OnnxMiniGATReranker:
        bdir = Path(bundle_dir)
        meta_path = bdir / "runtime_config.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        onnx_file = bdir / ("model_int8.onnx" if use_int8 else "model_fp32.onnx")
        return cls(
            onnx_path=onnx_file,
            abstain_threshold=float(meta.get("abstain_threshold", 0.50)),
            max_nodes=int(meta.get("max_nodes", 64)),
            num_threads=num_threads,
            stage1_scorer=stage1_scorer,
            stage1_scores_map=stage1_scores_map,
            name=str(meta.get("name", "minigat_v2_onnx")),
        )

    def score_nodes(self, sample: SubgraphSample) -> tuple[dict[str, float], float]:
        text_scores: dict[str, float] | None = None
        if self.stage1_scores_map is not None and sample.sample_id in self.stage1_scores_map:
            text_scores = self.stage1_scores_map[sample.sample_id]
        elif self.stage1_scorer is not None:
            text_scores, _ = self.stage1_scorer.score_nodes(sample)

        tensors = build_subgraph_tensors(
            sample,
            text_scores=text_scores,
            max_nodes=self.max_nodes,
            pad_to_max=False,
        )
        n = tensors.num_nodes
        if n == 0:
            return {}, 1.0

        m = max(2, n)
        if m > tensors.node_features.shape[0]:
            nf = np.zeros((m, tensors.node_features.shape[1]), dtype=np.float32)
            nf[:n] = tensors.node_features[:n]
            nm = np.zeros((m,), dtype=np.float32)
            nm[:n] = tensors.node_mask[:n]
            am = np.zeros((m, m), dtype=np.float32)
            am[:n, :n] = tensors.adj_mask[:n, :n]
            et = np.full((m, m), 24, dtype=np.int64)
            et[:n, :n] = tensors.edge_type_ids[:n, :n]
            es = np.zeros((m, m, tensors.edge_scalars.shape[2]), dtype=np.float32)
            es[:n, :n] = tensors.edge_scalars[:n, :n]
        else:
            nf = tensors.node_features
            nm = tensors.node_mask
            am = tensors.adj_mask
            et = tensors.edge_type_ids
            es = tensors.edge_scalars

        ort_nodes, ort_abs = self.session.run(
            ["node_scores", "abstain_logit"],
            {
                "node_features": nf[None, :, :],
                "node_mask": nm[None, :],
                "adj_mask": am[None, :, :],
                "edge_type_ids": et[None, :, :],
                "edge_scalars": es[None, :, :, :],
            },
        )
        node_scores = ort_nodes[0, :n]
        abstain_prob = _sigmoid(float(ort_abs[0]))
        scores = {nid: float(node_scores[i]) for i, nid in enumerate(tensors.node_ids)}
        return scores, abstain_prob


def rerank(
    query: str,
    nodes: list[NodeRecord | dict[str, Any]],
    edges: list[EdgeRecord | dict[str, Any]],
    engine: OnnxMiniGATReranker,
    top_k: int = 5,
    query_domain: str = "general",
    query_entities: list[str] | None = None,
    query_timestamp: float = 0.0,
) -> dict[str, Any]:
    """Clean drop-in Python API: rerank(query, nodes, edges) -> {ranked_nodes, abstain, confidence}."""
    t0 = time.perf_counter()
    node_objs = [n if isinstance(n, NodeRecord) else NodeRecord.from_dict(n) for n in nodes]
    edge_objs = [e if isinstance(e, EdgeRecord) else EdgeRecord.from_dict(e) for e in edges]

    sample = SubgraphSample(
        sample_id="live_query",
        source="live",
        graph_id="live",
        domain=query_domain,
        slice_type="live",
        query=query,
        query_entities=list(query_entities or []),
        query_domain=query_domain,
        query_timestamp=query_timestamp,
        nodes=node_objs,
        edges=edge_objs,
        gold_node_ids=[],
        is_answerable=True,
    )
    res = engine.rerank(sample)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    node_map = {n.node_id: n for n in node_objs}

    ranked_payload = [
        {
            "node_id": rn.node_id,
            "score": rn.score,
            "rank": rn.rank,
            "title": node_map[rn.node_id].title,
            "text": node_map[rn.node_id].text,
            "is_deprecated": node_map[rn.node_id].is_deprecated,
        }
        for rn in res.ranked_nodes[:top_k]
    ]
    return {
        "ranked_nodes": [] if res.abstain else ranked_payload,
        "abstain": res.abstain,
        "abstain_prob": res.abstain_prob,
        "confidence": res.confidence,
        "latency_ms": elapsed_ms,
    }
