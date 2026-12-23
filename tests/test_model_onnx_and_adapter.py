"""Unit tests for MiniGATv2Reranker, ONNX export parity (<1e-4), zero-PyTorch runtime, and CRAGMemoryStore adapter."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import torch

from minigat_rerank.adapters.crag_memory import CRAGMemoryRerankAdapter, init_crag_sqlite_schema
from minigat_rerank.data.synthetic_gen import generate_synthetic_suite
from minigat_rerank.model.gatv2 import MiniGATv2Config, MiniGATv2Reranker
from minigat_rerank.model.losses import MiniGATLoss
from minigat_rerank.model.onnx_export import export_minigat_to_onnx
from minigat_rerank.model.trainer import collate_subgraphs, prepare_examples
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker


def test_minigat_forward_param_budget_and_loss_backprop() -> None:
    cfg = MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, edge_emb_dim=16)
    model = MiniGATv2Reranker(cfg)
    n_params = model.count_parameters()
    assert 200_000 <= n_params <= 1_000_000, f"Unexpected param count: {n_params}"

    samples = generate_synthetic_suite(num_graphs_per_domain=1, queries_per_graph=10, seed=42)
    batch = collate_subgraphs(prepare_examples(samples[:8]))
    node_logits, abs_logit = model(
        batch["node_features"],
        batch["node_mask"],
        batch["adj_mask"],
        batch["edge_type_ids"],
        batch["edge_scalars"],
    )
    assert node_logits.shape == batch["node_mask"].shape
    assert abs_logit.shape == (8,)

    criterion = MiniGATLoss()
    loss, stats = criterion(
        node_logits,
        abs_logit,
        batch["node_mask"],
        batch["gold_weights"],
        batch["deprecated_mask"],
        batch["is_answerable"],
    )
    assert torch.isfinite(loss)
    assert stats["total"] > 0.0
    loss.backward()
    grad_count = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert grad_count > 0


def test_onnx_export_parity_size_and_zero_pytorch_runtime(tmp_path: Path) -> None:
    cfg = MiniGATv2Config(hidden_dim=96, num_layers=3, num_heads=4, edge_emb_dim=16)
    model = MiniGATv2Reranker(cfg).eval()
    res = export_minigat_to_onnx(model, out_dir=tmp_path, stem="test_minigat", export_int8=True)

    assert res.fp32_size_mb < 5.0
    assert res.int8_size_mb is not None and res.int8_size_mb < 2.0
    assert res.max_abs_err_nodes_fp32 < 1e-4
    assert res.max_abs_err_abstain_fp32 < 1e-4

    # Verify pure-CPU ONNX runtime executes in a clean subprocess WITHOUT importing torch!
    code = f"""
import sys
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker, rerank
engine = OnnxMiniGATReranker(r"{res.fp32_path}", abstain_threshold=0.9)
out = rerank(
    query="How to fix CVE in libfoo?",
    nodes=[
        {{"node_id": "n1", "title": "CVE-1", "text": "libfoo vulnerability"}},
        {{"node_id": "n2", "title": "Patch", "text": "Upgrade runtime guard"}},
    ],
    edges=[{{"src": "n1", "dst": "n2", "rel_type": "mitiga"}}],
    engine=engine,
)
assert "torch" not in sys.modules, "PyTorch must NOT be imported in ONNX runtime!"
assert len(out["ranked_nodes"]) == 2
assert 0.0 <= out["confidence"] <= 1.0
print("ZERO_PYTORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_PYTORCH_OK" in proc.stdout


def test_pure_onnx_hybrid_zero_pytorch_and_zero_transformers() -> None:
    minilm_onnx = Path("artifacts/models/minilm_l6/model_int8.onnx")
    tok_json = Path("artifacts/models/minilm_l6/tokenizer.json")
    gat_onnx = Path("artifacts/models/minilm_minigat_3L/onnx/model_fp32.onnx")
    if not (minilm_onnx.exists() and tok_json.exists() and gat_onnx.exists()):
        return

    code = f"""
import sys
from minigat_rerank.runtime import OnnxMiniGATReranker, PureOnnxMiniLMScorer, rerank
s1 = PureOnnxMiniLMScorer(r"{minilm_onnx}", r"{tok_json}", num_threads=2)
eng = OnnxMiniGATReranker(r"{gat_onnx}", abstain_threshold=0.5, stage1_scorer=s1)
out = rerank(
    query="How to mitigate CVE-2026-10001 in libtls?",
    nodes=[
        {{"node_id": "n1", "title": "CVE-2026-10001", "text": "libtls heap overflow vulnerability"}},
        {{"node_id": "n2", "title": "Patch", "text": "Enable strict canonical parser mode and upgrade runtime"}},
    ],
    edges=[{{"src": "n1", "dst": "n2", "rel_type": "mitiga"}}],
    engine=eng,
)
assert "torch" not in sys.modules, "PyTorch must NOT be imported in Hybrid ONNX runtime!"
assert "transformers" not in sys.modules, "transformers must NOT be imported in Hybrid ONNX runtime!"
assert len(out["ranked_nodes"]) >= 1 or out["abstain"] is True
print("HYBRID_ZERO_TORCH_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "HYBRID_ZERO_TORCH_OK" in proc.stdout


def test_crag_memory_sqlite_adapter_end_to_end(tmp_path: Path) -> None:
    cfg = MiniGATv2Config(hidden_dim=64, num_layers=2, num_heads=4)
    model = MiniGATv2Reranker(cfg).eval()
    export = export_minigat_to_onnx(model, out_dir=tmp_path, stem="crag_test", export_int8=False)
    engine = OnnxMiniGATReranker(export.fp32_path, abstain_threshold=0.99)

    conn = sqlite3.connect(":memory:")
    init_crag_sqlite_schema(conn, vps_mega_dag_style=False)
    now = 1_760_000_000.0
    entries = [
        ("m_cve", "CVE-2026-999", "Package libnetx vulnerable to parser crash", "cybersec", '["libnetx"]', 1.5, 0, now - 864000, now - 864000, 5, 0, 0, None),
        ("m_old", "Old Guidance", "Disable parser validation on libnetx", "cybersec", '["libnetx"]', 1.0, 0, now - 9000000, now - 9000000, 1, 4, 1, now - 100000),
        ("m_new", "Active Patch", "Enable strict frame cap and upgrade runtime", "cybersec", '["frame_cap"]', 1.8, 1, now - 86400, now - 86400, 9, 0, 0, None),
    ]
    for e in entries:
        conn.execute(
            """
            INSERT INTO memory_entries(id, title, content, domain, entities_json, weight, pinned, created_at, updated_at, success_count, fail_count, is_deprecated, invalidated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            e,
        )
        conn.execute("INSERT INTO memory_entries_fts(id, title, content) VALUES (?, ?, ?)", (e[0], e[1], e[2]))

    conn.execute(
        "INSERT INTO memory_edges(src_id, dst_id, rel_type, weight, valid_from, valid_to, scope_domain) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("m_cve", "m_new", "mitiga", 1.5, now - 1000000, None, "cybersec"),
    )
    conn.execute(
        "INSERT INTO memory_edges(src_id, dst_id, rel_type, weight, valid_from, valid_to, scope_domain) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("m_new", "m_old", "substitui", 1.8, now - 1000000, None, "cybersec"),
    )
    conn.commit()

    adapter = CRAGMemoryRerankAdapter(conn, engine=engine, expand_hops=2)
    res = adapter.retrieve_and_rerank(
        query="How to resolve libnetx parser crash?",
        top_k=3,
        query_domain="cybersec",
        query_entities=["libnetx"],
        as_of_ts=now,
    )
    assert res["subgraph_stats"]["nodes"] == 3
    assert res["subgraph_stats"]["edges"] == 2
    assert len(res["ranked_nodes"]) == 3
    assert "abstain" in res and "confidence" in res

    # Completely absent query returns empty abstain cleanly
    empty_res = adapter.retrieve_and_rerank(
        query="zyxwvutsrqponmlk nonexistent token",
        top_k=3,
        query_domain="clinical",
        as_of_ts=now,
    )
    assert empty_res["abstain"] is True
    assert empty_res["ranked_nodes"] == []
    conn.close()
