"""Unit tests for MCP server (6 tools + 2 resources + security guards), Noisy Stress Test, and from_pretrained."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from minigat_rerank.data.stress import build_noisy_graph_stress_set
from minigat_rerank.data.synthetic_gen import generate_synthetic_suite
from minigat_rerank.hub import from_pretrained
from minigat_rerank.mcp_server.security import WorkspaceGuard, redact_secrets
from minigat_rerank.mcp_server.server import MiniGATGraphService, build_fastmcp_server
from minigat_rerank.model.gatv2 import MiniGATv2Config, MiniGATv2Reranker
from minigat_rerank.model.onnx_export import export_minigat_to_onnx
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker


def test_workspace_guard_and_secret_redaction(tmp_path: Path) -> None:
    allowed = tmp_path / "repo"
    outside = tmp_path / "other"
    allowed.mkdir()
    outside.mkdir()
    secret_file = allowed / ".env.production"
    secret_file.write_text("API_KEY=sk-proj-1234567890abcdefghijklmno", encoding="utf-8")
    safe_file = allowed / "app.py"
    safe_file.write_text("def hello(): return 1\n", encoding="utf-8")

    guard = WorkspaceGuard([allowed])
    assert guard.validate_path(safe_file) == safe_file.resolve()
    assert guard.is_blocked_file(secret_file) is True
    assert guard.is_blocked_file(safe_file) is False

    with pytest.raises(PermissionError):
        guard.validate_path(outside)

    raw = (
        "AWS=AKIA1234567890ABCDEF "
        "GH=ghp_1234567890abcdefghijklmnop "
        "DB=postgresql://admin:supersecretpass@db.internal/app"
    )
    cleaned, count = redact_secrets(raw)
    assert count >= 3
    assert "AKIA1234567890ABCDEF" not in cleaned
    assert "ghp_1234567890abcdefghijklmnop" not in cleaned
    assert "supersecretpass" not in cleaned


def test_mcp_service_all_6_tools_and_2_resources_and_fastmcp_binding(tmp_path: Path) -> None:
    # Build tiny ONNX bundle for self-contained test
    bundle_dir = tmp_path / "bundle"
    model = MiniGATv2Reranker(MiniGATv2Config(hidden_dim=64, num_layers=2, num_heads=4)).eval()
    export_minigat_to_onnx(model, out_dir=bundle_dir, stem="model", export_int8=False)
    (bundle_dir / "runtime_config.json").write_text(
        json.dumps({"name": "test_mcp", "abstain_threshold": 0.99, "max_nodes": 64}),
        encoding="utf-8",
    )

    # Test local from_pretrained loader
    engine = from_pretrained(bundle_dir, mode="ultralight", use_int8=False)
    assert isinstance(engine, OnnxMiniGATReranker)

    # Create miniature workspace with Python, SQL, SBOM, Docs, and a blocked .env file
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / ".env").write_text("SECRET_TOKEN=ghp_shouldneverbeindexed1234567890\n", encoding="utf-8")
    (ws / "service.py").write_text(
        'def verify_token(x):\n    """Checks JWT signature."""\n    raise ValueError("bad sig")\n\ndef handle_req(x):\n    return verify_token(x)\n',
        encoding="utf-8",
    )
    (ws / "schema.sql").write_text(
        "CREATE TABLE orders (id INT, tenant_id INT);\n"
        "CREATE VIEW vw_orders AS SELECT * FROM orders;\n"
        "CREATE POLICY rls_tenant ON orders USING (tenant_id = 1);\n"
        "CREATE INDEX idx_orders_tenant ON orders(tenant_id);\n",
        encoding="utf-8",
    )
    (ws / "requirements.txt").write_text("fastapi==0.115.0\nonnxruntime>=1.19\n", encoding="utf-8")
    (ws / "RUNBOOK.md").write_text("# Deploy Guide\nRun migrations before restart.\n## Rollback\nRevert tag.\n", encoding="utf-8")

    db_path = tmp_path / "graph.sqlite"
    svc = MiniGATGraphService(db_path=db_path, engine=engine, allowed_workspaces=[ws])

    # Tool 2: graph_index_workspace
    idx_res = svc.graph_index_workspace(str(ws), kinds=["code_ast", "sql_schema", "sbom_cve", "docs"])
    assert idx_res["files_scanned"] == 4  # .env MUST be skipped!
    assert idx_res["entries_upserted"] >= 8
    assert idx_res["edges_upserted"] >= 4

    # Tool 3: graph_upsert_knowledge with superseding & secret redaction
    up1 = svc.graph_upsert_knowledge(
        slug="policy:rls-v1",
        title="Legacy RLS Policy",
        content="Use unindexed subquery filter.",
        domain="sql_lineage",
    )
    up2 = svc.graph_upsert_knowledge(
        slug="policy:rls-v2",
        title="Hardened RLS Policy",
        content="Enforce tenant_id index; leaked token sk-proj-abcdefghijklmnopqrstuvwx99 must be redacted.",
        domain="sql_lineage",
        supersedes_slug="policy:rls-v1",
        edges=[{"dst_slug": "sql_table:orders", "rel": "mitiga", "weight": 1.5}],
    )
    assert up1["slug"] == "policy:rls-v1"
    assert up2["secrets_redacted"] >= 1
    assert up2["superseded"] == "policy:rls-v1"

    # Tool 4: graph_feedback
    fb = svc.graph_feedback("policy:rls-v2", outcome="helpful", note="Worked in prod")
    assert fb["updated"]["success_count"] == 1

    # Tool 5: graph_explain_path
    path_res = svc.graph_explain_path("policy:rls-v2", "policy:rls-v1", max_hops=3)
    assert path_res["found"] is True
    assert path_res["hops"] == 1
    assert path_res["path"][0]["rel"] == "substitui"

    # Tool 1: graph_retrieve
    ret = svc.graph_retrieve("Hardened RLS Policy on orders", top_k=3, domain="sql_lineage")
    assert ret["subgraph_stats"]["nodes"] >= 1
    assert len(ret["ranked_nodes"]) >= 1

    # Tool 6: graph_maintain
    maint = svc.graph_maintain(action="check_integrity", rebuild_fts=True)
    assert maint["integrity"] == "ok"
    assert maint["fts_rebuilt"] is True

    # Resources: minigat://stats & minigat://conflicts
    stats = svc.get_stats()
    assert stats["journal_mode"].lower() == "wal"
    assert stats["nodes_total"] >= 10
    conflicts = svc.get_conflicts()
    assert conflicts["conflict_edges_count"] >= 1

    # Verify FastMCP binds cleanly without error
    mcp = build_fastmcp_server(svc)
    assert mcp is not None
    svc.close()


def test_noisy_graph_stress_drops_edges_and_paraphrases() -> None:
    clean = generate_synthetic_suite(num_graphs_per_domain=2, queries_per_graph=10, seed=42)
    stressed = build_noisy_graph_stress_set(clean, edge_drop_rate=0.20, noise_edge_ratio=0.10, paraphrase_queries=True, seed=2026)
    assert len(stressed) == len(clean)
    changed_queries = sum(1 for a, b in zip(clean, stressed) if a.query != b.query)
    assert changed_queries >= len(clean) // 2
    assert stressed[0].sample_id.endswith("_noisy")
