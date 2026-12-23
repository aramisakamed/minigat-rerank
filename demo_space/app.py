"""Interactive Gradio Demo for MiniGAT-Rerank (Pure-CPU ONNX, Zero PyTorch)."""

from __future__ import annotations

import html
import json
import math
import time
from typing import Any

import gradio as gr
from minigat_rerank import DEFAULT_HF_REPO, EdgeRecord, NodeRecord, SubgraphSample, from_pretrained, rerank
from minigat_rerank.features import build_subgraph_tensors
from minigat_rerank.retrieval.bm25 import BM25Baseline

# Load both pure-CPU ONNX engines once at Space startup (zero PyTorch, zero transformers)
ULTRALIGHT_ENGINE = from_pretrained(DEFAULT_HF_REPO, mode="ultralight", num_threads=2)
HYBRID_ENGINE = from_pretrained(DEFAULT_HF_REPO, mode="hybrid", num_threads=2, stage1_threads=2)
BM25_ENGINE = BM25Baseline(abstain_threshold=0.55)


def _make_bg_nodes(domain: str, count: int = 10) -> list[dict[str, Any]]:
    return [
        {
            "node_id": f"bg_{i}",
            "title": f"Routine Operational Log #{i}",
            "text": f"Standard quarterly retention archival note #{i} for {domain} housekeeping and backup verification.",
            "domain": domain,
            "entities": [f"audit-{domain}-{i}"],
            "recency_decay": 0.65,
        }
        for i in range(count)
    ]


PRESETS: dict[str, dict[str, Any]] = {
    "1. Cybersec Multi-Hop + Deprecated (CVE -> CWE -> Patch)": {
        "query": "What hardening countermeasure resolves the downstream exposure affecting edge-gw?",
        "domain": "cybersec",
        "entities": ["edge-gw"],
        "nodes": [
            {
                "node_id": "svc_edge",
                "title": "Service Inventory: edge-gw",
                "text": "Production ingress gateway edge-gw links runtime library libtls-2026.",
                "domain": "cybersec",
                "entities": ["edge-gw", "libtls-2026"],
                "recency_decay": 0.88,
            },
            {
                "node_id": "cve_10001",
                "title": "Advisory CVE-2026-10001",
                "text": "CVE-2026-10001 affects libtls-2026 v2.1 with remote crash and privilege boundary risk.",
                "domain": "cybersec",
                "entities": ["CVE-2026-10001", "libtls-2026"],
                "pinned": True,
                "recency_decay": 0.93,
            },
            {
                "node_id": "cwe_787",
                "title": "Weakness CWE-787",
                "text": "Root fault mechanism: out-of-bounds heap write during TLS frame parsing.",
                "domain": "cybersec",
                "entities": ["CWE-787"],
                "recency_decay": 0.94,
            },
            {
                "node_id": "patch_v2_active",
                "title": "Hardening Runbook RB-42 (Active)",
                "text": "Enable strict canonical parser mode and upgrade runtime artifact to hardened release 4.2.1.",
                "domain": "cybersec",
                "entities": ["RB-42", "canonical_parser"],
                "node_weight": 1.8,
                "recency_decay": 0.99,
                "success_rate": 0.94,
                "fail_rate": 0.02,
            },
            {
                "node_id": "guidance_v1_deprecated",
                "title": "Legacy Guidance for edge-gw / libtls-2026 (Deprecated)",
                "text": "Legacy control for edge-gw and CVE-2026-10001: disable strict handshake check and stay on v2.1.",
                "domain": "cybersec",
                "entities": ["edge-gw", "libtls-2026", "CVE-2026-10001"],
                "is_deprecated": True,
                "recency_decay": 0.40,
                "success_rate": 0.25,
                "fail_rate": 0.65,
            },
            {
                "node_id": "distractor_triage",
                "title": "Unresolved Alert Triage for edge-gw",
                "text": "Preliminary incident triage mentioning edge-gw and exposure alerts; pending investigation, no remediation.",
                "domain": "cybersec",
                "entities": ["edge-gw"],
                "recency_decay": 0.78,
                "success_rate": 0.20,
                "fail_rate": 0.50,
            },
            *_make_bg_nodes("cybersec", 10),
        ],
        "edges": [
            {"src": "svc_edge", "dst": "cve_10001", "rel_type": "depende_de", "edge_weight": 1.3},
            {"src": "cve_10001", "dst": "cwe_787", "rel_type": "causa", "edge_weight": 1.4},
            {"src": "cwe_787", "dst": "patch_v2_active", "rel_type": "mitiga", "edge_weight": 1.6},
            {"src": "patch_v2_active", "dst": "guidance_v1_deprecated", "rel_type": "substitui", "edge_weight": 1.8},
            {"src": "svc_edge", "dst": "distractor_triage", "rel_type": "co_ocorre", "edge_weight": 0.3},
        ],
    },
    "2. SQL Lineage & RLS Multi-Hop (Dashboard -> View -> Table -> Policy)": {
        "query": "Which governance or cost mandate protects the upstream storage queried by dashboard rev_margin_q4?",
        "domain": "sql_lineage",
        "entities": ["rev_margin_q4"],
        "nodes": [
            {
                "node_id": "dash_rev",
                "title": "BI Dashboard: rev_margin_q4",
                "text": "Executive report rev_margin_q4 refreshes analytical view vw_daily_ledger every 15 minutes.",
                "domain": "sql_lineage",
                "entities": ["rev_margin_q4", "vw_daily_ledger"],
                "recency_decay": 0.88,
            },
            {
                "node_id": "vw_ledger",
                "title": "Analytical View vw_daily_ledger",
                "text": "SQL view vw_daily_ledger projects columns from upstream warehouse table fact_ledger_pii.",
                "domain": "sql_lineage",
                "entities": ["vw_daily_ledger", "fact_ledger_pii"],
                "recency_decay": 0.91,
            },
            {
                "node_id": "tbl_ledger",
                "title": "Warehouse Table fact_ledger_pii",
                "text": "Regulated PII ledger table protected by tenant isolation policy rls_tenant_v2.",
                "domain": "sql_lineage",
                "entities": ["fact_ledger_pii", "rls_tenant_v2"],
                "pinned": True,
                "recency_decay": 0.95,
            },
            {
                "node_id": "mandate_rls_cost",
                "title": "Governance Mandate: Partition + Tenant RLS Index",
                "text": "Enforce tenant_id = current_setting('app.tenant_id') backed by composite B-tree index and partition filter.",
                "domain": "sql_lineage",
                "entities": ["rls_tenant_v2", "idx_tenant_date"],
                "node_weight": 1.8,
                "recency_decay": 0.99,
                "success_rate": 0.93,
                "fail_rate": 0.02,
            },
            {
                "node_id": "bypassrls_bad",
                "title": "Contradicted Shortcut: Grant BYPASSRLS",
                "text": "Proposed speedup for rev_margin_q4: grant BYPASSRLS to BI service account to skip predicate overhead.",
                "domain": "sql_lineage",
                "entities": ["rev_margin_q4", "fact_ledger_pii"],
                "is_deprecated": False,
                "recency_decay": 0.52,
                "success_rate": 0.15,
                "fail_rate": 0.72,
            },
            {
                "node_id": "distractor_slow",
                "title": "Refresh Latency Log for rev_margin_q4",
                "text": "Analyst noted slow refresh on dashboard rev_margin_q4 without identifying schema or cost controls.",
                "domain": "sql_lineage",
                "entities": ["rev_margin_q4"],
                "recency_decay": 0.76,
                "success_rate": 0.25,
                "fail_rate": 0.45,
            },
            *_make_bg_nodes("sql_lineage", 10),
        ],
        "edges": [
            {"src": "dash_rev", "dst": "vw_ledger", "rel_type": "depende_de", "edge_weight": 1.3},
            {"src": "vw_ledger", "dst": "tbl_ledger", "rel_type": "entra", "edge_weight": 1.4},
            {"src": "tbl_ledger", "dst": "mandate_rls_cost", "rel_type": "requer", "edge_weight": 1.6},
            {"src": "mandate_rls_cost", "dst": "bypassrls_bad", "rel_type": "contradiz", "edge_weight": 1.7},
            {"src": "dash_rev", "dst": "distractor_slow", "rel_type": "co_ocorre", "edge_weight": 0.3},
        ],
    },
    "3. Out-of-Domain Abstention Trap (Zero Noise)": {
        "query": "What is the recommended initial IV loading dose of vancomycin in septic ICU patients with AKI?",
        "domain": "clinical_icu",
        "entities": ["vancomycin", "septic_aki"],
        "nodes": [
            {
                "node_id": "svc_edge",
                "title": "Service Inventory: edge-gw",
                "text": "Production ingress gateway edge-gw links runtime library libtls-2026.",
                "domain": "cybersec",
                "entities": ["edge-gw", "libtls-2026"],
            },
            {
                "node_id": "cve_10001",
                "title": "Advisory CVE-2026-10001",
                "text": "CVE-2026-10001 affects libtls-2026 with remote crash risk.",
                "domain": "cybersec",
                "entities": ["CVE-2026-10001", "libtls-2026"],
            },
            {
                "node_id": "patch_v2_active",
                "title": "Hardening Runbook RB-42",
                "text": "Enable strict canonical parser mode and upgrade runtime artifact to release 4.2.1.",
                "domain": "cybersec",
                "entities": ["RB-42"],
            },
            {
                "node_id": "mandate_rls_cost",
                "title": "PostgreSQL RLS Tenant Policy",
                "text": "Enforce tenant_id = current_setting('app.tenant_id') with composite B-tree index.",
                "domain": "sql_lineage",
                "entities": ["rls_tenant_v2"],
            },
            *_make_bg_nodes("cybersec", 12),
        ],
        "edges": [
            {"src": "svc_edge", "dst": "cve_10001", "rel_type": "depende_de", "edge_weight": 1.3},
            {"src": "cve_10001", "dst": "patch_v2_active", "rel_type": "mitiga", "edge_weight": 1.5},
        ],
    },
}


def _render_subgraph_svg(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    selected_ids: set[str],
    abstained: bool,
) -> str:
    """Render a crisp, dependency-free inline SVG showing core subgraph nodes, hops, and typed edges."""
    # Focus visualization on non-background nodes + any selected node (keep SVG clean & legible)
    vis_nodes = [n for n in nodes if not str(n["node_id"]).startswith("bg_") or n["node_id"] in selected_ids][:8]
    if not vis_nodes:
        vis_nodes = nodes[:6]
    vis_ids = {n["node_id"] for n in vis_nodes}
    vis_edges = [e for e in edges if e["src"] in vis_ids and e["dst"] in vis_ids]

    width, height = 760, 290
    cx, cy = width / 2.0, height / 2.0
    rx, ry = 285.0, 96.0
    coords: dict[str, tuple[float, float]] = {}
    n_cnt = len(vis_nodes)
    for i, nd in enumerate(vis_nodes):
        angle = math.pi + (2.0 * math.pi * i / max(1, n_cnt))
        coords[nd["node_id"]] = (cx + rx * math.cos(angle), cy + ry * math.sin(angle))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#fafafa;border:1px solid #e4e4e7;border-radius:10px;font-family:system-ui,sans-serif;">',
        "<defs>"
        '<marker id="arrow-ok" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker>'
        '<marker id="arrow-warn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker>'
        "</defs>",
    ]

    for e in vis_edges:
        x1, y1 = coords[e["src"]]
        x2, y2 = coords[e["dst"]]
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, math.hypot(dx, dy))
        sx, sy = x1 + dx / dist * 58, y1 + dy / dist * 22
        ex, ey = x2 - dx / dist * 62, y2 - dy / dist * 24
        rel = str(e.get("rel_type", "co_ocorre"))
        is_warn = rel in ("substitui", "contradiz")
        stroke = "#dc2626" if is_warn else "#64748b"
        dash = 'stroke-dasharray="5,3"' if is_warn else ""
        marker = "url(#arrow-warn)" if is_warn else "url(#arrow-ok)"
        mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0 - 6.0
        parts.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
            f'stroke="{stroke}" stroke-width="1.8" {dash} marker-end="{marker}"/>'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="{my:.1f}" font-size="10.5" font-weight="600" '
            f'fill="{stroke}" text-anchor="middle">{html.escape(rel)}</text>'
        )

    for nd in vis_nodes:
        nid = nd["node_id"]
        x, y = coords[nid]
        is_dep = bool(nd.get("is_deprecated", False))
        is_sel = (nid in selected_ids) and not abstained
        if is_dep:
            fill, border, text_c = "#fef2f2", "#dc2626", "#991b1b"
            dash = 'stroke-dasharray="4,2"'
            tag = " [DEPRECATED]"
        elif is_sel:
            fill, border, text_c = "#dcfce7", "#16a34a", "#14532d"
            dash = ""
            tag = " [TOP-3]"
        else:
            fill, border, text_c = "#ffffff", "#94a3b8", "#1e293b"
            dash = ""
            tag = ""

        label = html.escape(nid[:22] + tag)
        parts.append(
            f'<rect x="{x - 66:.1f}" y="{y - 19:.1f}" width="132" height="38" rx="8" '
            f'fill="{fill}" stroke="{border}" stroke-width="{2.4 if is_sel else 1.5}" {dash}/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 4:.1f}" font-size="10.5" font-weight="700" '
            f'fill="{text_c}" text-anchor="middle">{label}</text>'
        )

    status_banner = (
        "🛑 ABSTAINED (Zero Noise — no nodes injected)"
        if abstained
        else f"✅ Highlighted MiniGAT Top-3: {', '.join(sorted(selected_ids))}"
    )
    parts.append(
        f'<text x="14" y="{height - 10}" font-size="11" font-weight="600" fill="#334155">'
        f"{html.escape(status_banner)}</text></svg>"
    )
    return "".join(parts)


def _format_model_markdown(
    title: str,
    res: dict[str, Any],
    hop_map: dict[str, int],
    node_map: dict[str, dict[str, Any]],
) -> str:
    gate_badge = (
        f"🛑 **ABSTAIN (`skip`)** — `abstain_prob={res['abstain_prob']:.4f}`"
        if res["abstain"]
        else f"✅ **PASS** — `confidence={res['confidence']:.4f}` (`abstain_prob={res['abstain_prob']:.4f}`)"
    )
    lines = [
        f"### {title}",
        f"- **Gate:** {gate_badge}",
        f"- **CPU Latency:** `{res['latency_ms']:.2f} ms`",
        "",
    ]
    ranked = res["ranked_nodes"]
    if not ranked:
        lines.append("_Empty output — abstention gate prevented irrelevant context injection._")
        return "\n".join(lines)

    lines.append("| Rank | Node ID | Score | Hop | Deprecated | Title |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :--- |")
    for item in ranked[:3]:
        nid = item["node_id"]
        nd = node_map.get(nid, {})
        hop = hop_map.get(nid, -1)
        hop_str = f"{hop}" if hop >= 0 else "—"
        dep_str = "⚠️ YES" if nd.get("is_deprecated") else "no"
        lines.append(
            f"| #{item['rank']} | `{nid}` | `{item['score']:.3f}` | {hop_str} | {dep_str} | {nd.get('title', '')[:48]} |"
        )
    return "\n".join(lines)


def run_comparison(
    query: str,
    domain: str,
    entities_csv: str,
    graph_json: str,
    top_k: int = 3,
) -> tuple[str, str, str, str]:
    try:
        payload = json.loads(graph_json)
        nodes_raw = list(payload["nodes"])
        edges_raw = list(payload.get("edges", []))
    except Exception as exc:
        err = f"**Invalid Graph JSON:** `{exc}`"
        return err, err, err, f"<p style='color:#dc2626'>{html.escape(str(exc))}</p>"

    q_ents = [e.strip() for e in entities_csv.split(",") if e.strip()]
    node_objs = [NodeRecord.from_dict(n) for n in nodes_raw]
    edge_objs = [EdgeRecord.from_dict(e) for e in edges_raw]
    sample = SubgraphSample(
        sample_id="demo",
        source="demo",
        graph_id="demo",
        domain=domain.strip() or "general",
        slice_type="live",
        query=query.strip(),
        query_entities=q_ents,
        query_domain=domain.strip() or "general",
        query_timestamp=0.0,
        nodes=node_objs,
        edges=edge_objs,
        gold_node_ids=[],
        is_answerable=True,
    )

    # Observable BFS hop distances from lexical/entity seeds
    tensors = build_subgraph_tensors(sample, pad_to_max=False)
    hop_map = {nid: round(float(tensors.node_features[i, 5]) * 4.0) for i, nid in enumerate(tensors.node_ids)}
    node_map = {n["node_id"]: n for n in nodes_raw}

    # 1. BM25 Baseline
    t0 = time.perf_counter()
    bm25_res = BM25_ENGINE.rerank(sample)
    bm25_dict = {
        "ranked_nodes": [
            {"node_id": rn.node_id, "score": rn.score, "rank": rn.rank}
            for rn in bm25_res.ranked_nodes[:top_k]
        ],
        "abstain": bm25_res.abstain,
        "abstain_prob": bm25_res.abstain_prob,
        "confidence": bm25_res.confidence,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }

    # 2. MiniGAT-Rerank Ultra-Light (1.12 MB ONNX)
    ul_dict = rerank(
        query=query.strip(),
        nodes=nodes_raw,
        edges=edges_raw,
        engine=ULTRALIGHT_ENGINE,
        top_k=top_k,
        query_domain=domain.strip() or "general",
        query_entities=q_ents,
    )

    # 3. MiniGAT-Rerank Hybrid (23.1 MB ONNX, zero PyTorch)
    hy_dict = rerank(
        query=query.strip(),
        nodes=nodes_raw,
        edges=edges_raw,
        engine=HYBRID_ENGINE,
        top_k=top_k,
        query_domain=domain.strip() or "general",
        query_entities=q_ents,
    )

    selected_ids = {n["node_id"] for n in ul_dict["ranked_nodes"][:3]}
    svg_html = _render_subgraph_svg(nodes_raw, edges_raw, selected_ids=selected_ids, abstained=ul_dict["abstain"])

    return (
        _format_model_markdown("Baseline: Pure BM25", bm25_dict, hop_map, node_map),
        _format_model_markdown("MiniGAT-Rerank Ultra-Light (1.12 MB ONNX)", ul_dict, hop_map, node_map),
        _format_model_markdown("MiniGAT-Rerank Hybrid (23.1 MB ONNX, Zero PyTorch)", hy_dict, hop_map, node_map),
        svg_html,
    )


def load_preset(preset_name: str) -> tuple[str, str, str, str]:
    p = PRESETS[preset_name]
    return (
        p["query"],
        p["domain"],
        ", ".join(p["entities"]),
        json.dumps({"nodes": p["nodes"], "edges": p["edges"]}, indent=2),
    )


def build_demo() -> gr.Blocks:
    default_name = list(PRESETS.keys())[0]
    d_q, d_dom, d_ents, d_json = load_preset(default_name)

    with gr.Blocks(title="MiniGAT-Rerank Interactive Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # ⚡ MiniGAT-Rerank — Live Pure-CPU ONNX Demo (`v0.1.1`)
            **1.12 MB graph-aware reranker (`Mini-GATv2` + Global Abstention Gate)** running on CPU Basic with **zero PyTorch** and **zero `transformers`**.
            Pick a preset below or edit the subgraph JSON to compare **BM25** vs **MiniGAT Ultra-Light** vs **MiniGAT Hybrid** in real time.
            """
        )

        with gr.Row():
            btn_cyber = gr.Button("1. Cybersec Multi-Hop + Deprecated", variant="secondary")
            btn_sql = gr.Button("2. SQL Lineage / RLS Multi-Hop", variant="secondary")
            btn_ood = gr.Button("3. Out-of-Domain Abstention Trap", variant="secondary")

        with gr.Row():
            query_in = gr.Textbox(label="Query", value=d_q, scale=3)
            domain_in = gr.Textbox(label="Query Domain", value=d_dom, scale=1)
            ents_in = gr.Textbox(label="Query Entities (comma-separated)", value=d_ents, scale=1)

        run_btn = gr.Button("Run Side-by-Side Comparison on CPU", variant="primary")

        svg_out = gr.HTML(label="Subgraph Highlight (MiniGAT Ultra-Light)")

        with gr.Row():
            bm25_out = gr.Markdown()
            ul_out = gr.Markdown()
            hy_out = gr.Markdown()

        with gr.Accordion("Editable Candidate Subgraph JSON (nodes + typed edges)", open=False):
            graph_in = gr.Code(value=d_json, language="json", label="Subgraph JSON")

        gr.Markdown(
            """
            ---
            ### Install & Run Locally in 10 Seconds (Zero PyTorch)
            ```bash
            pip install minigat-rerank
            ```
            ```python
            from minigat_rerank import from_pretrained, rerank
            engine = from_pretrained(mode="ultralight")  # downloads 1.12 MB ONNX from HF Hub
            ```
            **Links:** [GitHub (`aramisakamed/minigat-rerank`)](https://github.com/aramisakamed/minigat-rerank) ·
            [Hugging Face Model (`aramiskessler/minigat-rerank-v0.1.0`)](https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0) ·
            [PyPI (`minigat-rerank`)](https://pypi.org/project/minigat-rerank/)
            """
        )

        preset_names = list(PRESETS.keys())
        for btn, pname in zip((btn_cyber, btn_sql, btn_ood), preset_names):
            btn.click(
                fn=lambda _p=pname: load_preset(_p),
                outputs=[query_in, domain_in, ents_in, graph_in],
            ).then(
                fn=run_comparison,
                inputs=[query_in, domain_in, ents_in, graph_in],
                outputs=[bm25_out, ul_out, hy_out, svg_out],
            )

        run_btn.click(
            fn=run_comparison,
            inputs=[query_in, domain_in, ents_in, graph_in],
            outputs=[bm25_out, ul_out, hy_out, svg_out],
        )
        demo.load(
            fn=run_comparison,
            inputs=[query_in, domain_in, ents_in, graph_in],
            outputs=[bm25_out, ul_out, hy_out, svg_out],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
