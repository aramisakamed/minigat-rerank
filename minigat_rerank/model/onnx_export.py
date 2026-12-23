"""ONNX FP32 / INT8 exporter and numerical parity verifier for MiniGATv2Reranker."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from minigat_rerank.model.gatv2 import MiniGATv2Reranker
from minigat_rerank.schema import EDGE_SCALAR_NAMES, NODE_FEATURE_NAMES, NUM_DIRECTED_RELATIONS


@dataclass
class OnnxExportResult:
    fp32_path: Path
    int8_path: Path | None
    fp32_size_mb: float
    int8_size_mb: float | None
    max_abs_err_nodes_fp32: float
    max_abs_err_abstain_fp32: float
    max_abs_err_nodes_int8: float | None
    max_abs_err_abstain_int8: float | None


def export_minigat_to_onnx(
    model: MiniGATv2Reranker,
    out_dir: Path,
    stem: str = "minigat_v2",
    export_int8: bool = True,
    opset_version: int = 17,
) -> OnnxExportResult:
    """Export MiniGATv2Reranker to ONNX FP32 (+ optional dynamic INT8) and verify parity vs PyTorch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{stem}_fp32.onnx"
    int8_path = out_dir / f"{stem}_int8.onnx" if export_int8 else None

    model.eval()
    bsz, n_dummy = 1, 24
    rng = np.random.default_rng(12345)
    nf = torch.from_numpy(rng.random((bsz, n_dummy, len(NODE_FEATURE_NAMES)), dtype=np.float32))
    nm = torch.ones((bsz, n_dummy), dtype=torch.float32)
    am = torch.from_numpy((rng.random((bsz, n_dummy, n_dummy)) > 0.7).astype(np.float32))
    for i in range(n_dummy):
        am[0, i, i] = 1.0
    et = torch.from_numpy(rng.integers(0, NUM_DIRECTED_RELATIONS, size=(bsz, n_dummy, n_dummy), dtype=np.int64))
    es = torch.from_numpy(rng.random((bsz, n_dummy, n_dummy, len(EDGE_SCALAR_NAMES)), dtype=np.float32))

    input_names = ["node_features", "node_mask", "adj_mask", "edge_type_ids", "edge_scalars"]
    output_names = ["node_scores", "abstain_logit"]
    dynamic_axes = {
        "node_features": {0: "batch", 1: "num_nodes"},
        "node_mask": {0: "batch", 1: "num_nodes"},
        "adj_mask": {0: "batch", 1: "num_nodes", 2: "num_nodes"},
        "edge_type_ids": {0: "batch", 1: "num_nodes", 2: "num_nodes"},
        "edge_scalars": {0: "batch", 1: "num_nodes", 2: "num_nodes"},
        "node_scores": {0: "batch", 1: "num_nodes"},
        "abstain_logit": {0: "batch"},
    }

    with torch.no_grad():
        torch.onnx.export(
            model,
            (nf, nm, am, et, es),
            str(fp32_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

    # Verify numerical parity across multiple subgraph sizes (N=8, N=24, N=48)
    max_err_nodes_fp32, max_err_abs_fp32 = _verify_parity(model, fp32_path)

    max_err_nodes_int8: float | None = None
    max_err_abs_int8: float | None = None
    int8_mb: float | None = None

    if int8_path is not None:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        max_err_nodes_int8, max_err_abs_int8 = _verify_parity(model, int8_path)
        int8_mb = int8_path.stat().st_size / (1024.0 * 1024.0)

    return OnnxExportResult(
        fp32_path=fp32_path,
        int8_path=int8_path,
        fp32_size_mb=fp32_path.stat().st_size / (1024.0 * 1024.0),
        int8_size_mb=int8_mb,
        max_abs_err_nodes_fp32=max_err_nodes_fp32,
        max_abs_err_abstain_fp32=max_err_abs_fp32,
        max_abs_err_nodes_int8=max_err_nodes_int8,
        max_abs_err_abstain_int8=max_err_abs_int8,
    )


def _verify_parity(model: MiniGATv2Reranker, onnx_path: Path) -> tuple[float, float]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(2026)
    worst_nodes = 0.0
    worst_abs = 0.0
    for n_nodes in (8, 24, 48):
        nf_np = rng.random((1, n_nodes, len(NODE_FEATURE_NAMES)), dtype=np.float32)
        nm_np = np.ones((1, n_nodes), dtype=np.float32)
        if n_nodes > 8:
            nm_np[0, -3:] = 0.0
        am_np = (rng.random((1, n_nodes, n_nodes)) > 0.75).astype(np.float32)
        for i in range(n_nodes):
            am_np[0, i, i] = nm_np[0, i]
        am_np *= nm_np[:, :, None] * nm_np[:, None, :]
        et_np = rng.integers(0, NUM_DIRECTED_RELATIONS, size=(1, n_nodes, n_nodes), dtype=np.int64)
        es_np = rng.random((1, n_nodes, n_nodes, len(EDGE_SCALAR_NAMES)), dtype=np.float32)

        with torch.no_grad():
            pt_nodes, pt_abs = model(
                torch.from_numpy(nf_np),
                torch.from_numpy(nm_np),
                torch.from_numpy(am_np),
                torch.from_numpy(et_np),
                torch.from_numpy(es_np),
            )
            pt_nodes_np = pt_nodes.cpu().numpy()
            pt_abs_np = pt_abs.cpu().numpy()

        ort_nodes, ort_abs = sess.run(
            ["node_scores", "abstain_logit"],
            {
                "node_features": nf_np,
                "node_mask": nm_np,
                "adj_mask": am_np,
                "edge_type_ids": et_np,
                "edge_scalars": es_np,
            },
        )
        valid = nm_np > 0.5
        err_nodes = float(np.max(np.abs(pt_nodes_np[valid] - ort_nodes[valid])))
        err_abs = float(np.max(np.abs(pt_abs_np - ort_abs)))
        worst_nodes = max(worst_nodes, err_nodes)
        worst_abs = max(worst_abs, err_abs)

    return worst_nodes, worst_abs
