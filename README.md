---
license: apache-2.0
library_name: onnx
pipeline_tag: text-ranking
tags:
  - reranker
  - gnn
  - gatv2
  - onnx
  - rag
  - multi-hop
  - mcp
  - cpu
datasets:
  - hotpotqa/hotpot_qa
  - dgslibisey/MuSiQue
  - yixuantt/MultiHopRAG
---

# MiniGAT-Rerank

[![PyPI version](https://img.shields.io/pypi/v/minigat-rerank?color=blue)](https://pypi.org/project/minigat-rerank/)
[![PyPI Downloads](https://static.pepy.tech/badge/minigat-rerank)](https://pepy.tech/projects/minigat-rerank)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://github.com/aramisakamed/minigat-rerank/blob/main/LICENSE)
[![CI](https://github.com/aramisakamed/minigat-rerank/actions/workflows/ci.yml/badge.svg)](https://github.com/aramisakamed/minigat-rerank/actions/workflows/ci.yml)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-minigat--rerank--v0.1.0-yellow)](https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0)
[![Live Demo Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-In--Browser%20ONNX-brightgreen)](https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/minigat-rerank/)

**Ultralight graph-aware hybrid reranker (`Mini-GATv2` + Global Abstention Gate) for Multi-Hop RAG, Temporal/Contradiction Graphs, and Agent Memory on pure CPU — `1.12 MB` ONNX, `< 3.5 ms` CPU, zero PyTorch and zero `transformers` in runtime.**

> **[▶ Try the Live In-Browser ONNX Demo (WASM — runs the real 1.12 MB model in your tab, no login)](https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo)**

---

## Why MiniGAT-Rerank?

Standard cross-encoders (`ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-v2-m3`) score `(query, chunk)` pairs in isolation. That creates three structural blind spots in graph-backed RAG and agent memory:

1. **Multi-Hop Chains (2–3 hops):** when the target fix, RLS policy, or patch does not repeat terms from the query, pure cross-encoders rank hop-0 lexical distractors above the actual answer.
2. **Temporal Superseding & Contradictions:** when `v2` supersedes (`substitui`) or contradicts (`contradiz`) a nearly identical `v1` node, pure cross-encoders leak stale nodes into Top-3 **`96.5%–100%`** of the time.
3. **Zero-Noise Abstention:** enforcing `< 5%` False Positive Injection Rate (`FPIR`) with a single-node `max(score)` threshold collapses recall on valid multi-hop queries. `MiniGAT-Rerank` adds a learned **Global Abstention Gate** over subgraph attention/max pooling + top-2 score margin (`FPIR = 0.0%`).

![CPU Latency vs Multi-Hop + Temporal Recall@3](docs/assets/latency_vs_recall.svg)

![Temporal Safety & Public Multi-Hop Abstention Ablation](docs/assets/safety_ablation.svg)

---

## When to Use vs. When NOT to Use

| Scenario | Recommended Choice | Why |
| :--- | :--- | :--- |
| **Structured / Technical RAG with edges** (CVE/SBOM, SQL/RLS lineage, Code AST/call-graph) | **`MiniGAT-Rerank` (Ultra-Light or Hybrid)** | `100%` clean / `81.1%` noisy-stress R@3, `0.0%` deprecated leaks, `~3 ms` CPU (`>4,000×` faster than `BGE-v2-m3`). |
| **Bi-temporal Agent Memory** (SQLite `memory_entries` + `memory_edges`, small 3B–8B LLMs) | **`MiniGAT-Rerank` + `minigat-rerank-mcp`** | Zero PyTorch (`74.7 MB` RSS), `0.0%` OOD FPIR prevents small-LLM context poisoning. |
| **Open-domain Multi-Hop with noisy entity/title graphs on CPU** (`HotpotQA`, `MuSiQue`) | **`MiniGAT-Rerank Hybrid`** | **`+9.7 p.p.`** Multi-Hop R@3 over pure `MiniLM` (`64.0%` vs `54.3%`) at `0.0%` FPIR and `20–58×` lower latency than `BGE-v2-m3`. |
| **Flat unstructured text chunks with NO graph edges, NO versioning, and GPU available** | **`BAAI/bge-reranker-v2-m3`** *(do NOT force a graph reranker)* | Without graph topology or temporal metadata, a 568M cross-encoder still leads on pure free-text semantics (`65.9%` vs `54.5%` on our matched public slice). |

---

## Benchmarks (Holdout — Zero Leakage Verified)

### 1. ONNX Export Parity & Standalone Zero-PyTorch CPU Footprint

| Model | Params | Disk Size (FP32 / INT8) | Max Abs Err vs PyTorch (FP32) | CPU P50 / P95 (`ms/query`) | Standalone RSS (`MB`) | `torch` / `transformers` Imported |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mini-GATv2` module only (`N=24`)** | `281,011` | `1.12 / 0.37 MB` | `2.38e-06` | **`1.33 / 5.43 ms`** | `71.7 MB` | `False` / `False` |
| **Ultra-Light (`bm25_minigat_3L_v2`)** | `281,011` | **`1.12 / 0.37 MB`** | `3.22e-06` (nodes) / `2.38e-06` (abstain) | **`2.62–3.39 / 7.61 ms`** *(INT8: `2.27 ms`)* | **`74.7 MB`** | **`False` / `False`** |
| **Hybrid (`minilm_minigat_3L_v2`)** | `22M + 281k` | **`23.11 MB` total** | `2.86e-06` (nodes) / `1.91e-06` (abstain) | `70–279 ms`* | **`265.7 MB`** | **`False` / `False`** |
| `BAAI/bge-reranker-v2-m3` (`BF16`, 8t) | `568M` | `1.14 GB` (`2.27 GB` FP32) | n/a | **`16,344 / 22,088 ms`** | **`3,978.0 MB`** | `True` / `True` |

*\*Hybrid latency scales linearly with Stage-1 candidate count (`16` passages ≈ `70 ms`; `24` passages ≈ `279 ms` on CPU).*

### 2. Structured Domain Suite & Noisy Graph Stress Test (`n=360` Holdout)

| Model | Clean Single-Hop R@3 | Clean Multi-Hop R@3 | Clean Temporal R@3 (`Dep@3`) | Clean Multi+Temp R@3 | **Noisy Stress Multi+Temp R@3** *(20% Edge Drop + Paraphrased)* | FPIR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 100.0% | 5.3% | 100.0% (`100.0%`) | 35.3% | 21.7% | 0.0% |
| `bm25_4head_ppr` | 100.0% | 14.6% | 68.4% (`0.0%`) | 31.7% | 20.0% | 0.0% |
| `minilm_l6_onnx_int8` | 100.0% | 0.0% | 96.5% (`96.5%`) | 30.6% | 2.8% | 0.0% |
| `bge_reranker_v2_m3` *(matched `n=36`)* | 100.0% | 37.5% | 100.0% (`100.0%`) | 58.3% | — | 0.0% |
| **`bm25_minigat_3L_v2` (`τ=0.50`)** | **100.0%** | **100.0%** | **100.0% (`0.0%`)** | **100.0%** | **81.1%** | **0.0%** |
| **`minilm_minigat_3L_v2` (`τ=0.50`)** | **100.0%** | **100.0%** | **100.0% (`0.0%`)** | **100.0%** | **78.9%** (`Dep@3=0.0%`) | **0.0%** |

### 3. Public Open-Domain Multi-Hop Benchmarks (`HotpotQA` + `MuSiQue` + `MultiHop-RAG`, `n=375`)

Blind-to-labels graph construction (title mentions + rare entity co-occurrence + timestamps only).

| Model | Multi-Hop R@3 | Multi+Temp R@3 *(Ungated)* | FPIR (Unanswerable) | FAR (Answerable) |
| :--- | :---: | :---: | :---: | :---: |
| `bm25` | 14.4% | 16.6% *(57.8%)* | 11.5% | 75.4% |
| `bm25_4head_ppr` | 5.4% | 6.7% *(52.6%)* | 7.7% | 77.4% |
| `minigat_no_abstain` *(ablation)* | 1.8% | 1.9% *(59.6%)* | 3.8% | 92.6% |
| `minilm_l6_onnx_int8` *(pure)* | 54.3% | 52.6% *(60.2%)* | 3.8% | 17.5% |
| **`bm25_minigat_3L_v2`** | 51.0% | **47.0%** *(60.8%)* | **0.0%** | 32.7% |
| **`minilm_minigat_3L_v2`** *(conformal `pub_val` τ)* | **64.0%** (**`+9.7 p.p.`**) | **61.0%** *(66.0%)* | **0.0%** | 22.3% |
| `bge_reranker_v2_m3` *(matched `n=24`)* | **62.5%** | **65.9%** *(70.5%)* | 0.0% | 9.1% |

---

## Install & Quickstart (Zero PyTorch)

```bash
pip install minigat-rerank
```

```python
from minigat_rerank import from_pretrained, rerank

# 1-line download from Hugging Face Hub (`aramiskessler/minigat-rerank-v0.1.0`)
engine = from_pretrained(mode="ultralight")  # 1.12 MB ONNX (~3 ms CPU)
# engine = from_pretrained(mode="hybrid")    # 23.1 MB ONNX (MiniLM INT8 + Rust tokenizers + Mini-GATv2)

result = rerank(
    query="What hardening countermeasure resolves the downstream exposure affecting edge-gw?",
    nodes=[
        {"node_id": "n1", "title": "CVE-2026-10001", "text": "Heap write in libtls on edge-gw", "domain": "cybersec", "entities": ["edge-gw"]},
        {"node_id": "n2", "title": "Patch v4.2", "text": "Enable canonical parser mode and upgrade runtime", "domain": "cybersec"},
        {"node_id": "n3", "title": "Legacy Guidance", "text": "Disable handshake check on edge-gw", "domain": "cybersec", "is_deprecated": True},
    ],
    edges=[
        {"src": "n1", "dst": "n2", "rel_type": "mitiga", "edge_weight": 1.5},
        {"src": "n2", "dst": "n3", "rel_type": "substitui", "edge_weight": 1.8},
    ],
    engine=engine,
    query_domain="cybersec",
    query_entities=["edge-gw"],
)
print(result["abstain"], result["confidence"], result["ranked_nodes"])
```

### Reproduce the Benchmark Locally in 1 Command (~5 seconds on CPU)

```bash
git clone https://github.com/aramisakamed/minigat-rerank && cd minigat-rerank
pip install -e .
python scripts/reproduce_quick.py
```

---

## Use as an MCP Server in 30 Seconds

`minigat-rerank-mcp` is a **zero-telemetry local `stdio` MCP server** backed by a single SQLite WAL file, `--workspace` path allowlist, and automatic secret redaction (`.env`, `*.pem`, AWS/GitHub/OpenAI/JWT/DB URLs).

First download the 1.12 MB ONNX bundle once:
```bash
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('aramiskessler/minigat-rerank-v0.1.0', allow_patterns=['ultralight/*'], local_dir='./.minigat/model'))"
```

Then paste into **Claude Code** (`.mcp.json`), **Cursor** (`.cursor/mcp.json`), **Windsurf**, or **Antigravity**:

```json
{
  "mcpServers": {
    "minigat-rerank": {
      "command": "uvx",
      "args": [
        "--from", "minigat-rerank[mcp]",
        "minigat-rerank-mcp",
        "--db", "./.minigat/graph.sqlite",
        "--model-bundle", "./.minigat/model/ultralight",
        "--workspace", "."
      ]
    }
  }
}
```

**6 Tools:** `graph_retrieve`, `graph_index_workspace` (`code_ast`, `sql_schema`, `sbom_cve`, `docs`), `graph_upsert_knowledge`, `graph_feedback`, `graph_explain_path`, `graph_maintain`
**2 Resources:** `minigat://stats`, `minigat://conflicts`

### MCP Directories & Inspection

- **Official MCP Registry:** [`io.github.aramisakamed/minigat-rerank-mcp`](https://registry.modelcontextprotocol.io/v0/servers?search=minigat-rerank)
- **Glama MCP Directory:** browse tools, check the quality score, or test online with [MCP Inspector](https://glama.ai/mcp/inspector) on the [MiniGAT-Rerank MCP Glama page](https://glama.ai/mcp/servers/aramisakamed/minigat-rerank):

[![MiniGAT-Rerank MCP server](https://glama.ai/mcp/servers/aramisakamed/minigat-rerank/badges/score.svg)](https://glama.ai/mcp/servers/aramisakamed/minigat-rerank)

---

## Architecture (ONNX-First Dense Masked GATv2, `N ≤ 64`)

- **12 node features:** `[text_score, bm25_norm, entity_overlap, domain_match, is_seed, hop_dist, log_node_weight, pinned, recency_decay, success_rate, fail_rate, is_deprecated]`.
- **25 directed relation embeddings** (`12` relation types × `in`/`out` + `self_loop`) + **4 edge scalars** `[edge_weight, is_temporally_valid, scope_match, is_derived]`.
- **3 Dense `GATv2` layers** (`hidden_dim=96`, `heads=4`, residual `LayerNorm` + `GELU` FFN, standard ONNX opset 17 ops — zero PyG custom ops).
- **Dual output heads:** skip-connected per-node ranking MLP + global abstention gate trained with multi-hop weighted ListNet + deprecated margin penalty + `2.5×` FP-weighted asymmetric BCE.

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** (`LICENSE`, `NOTICE`).
Copyright 2026 Aramis Kessler Agostini / AKAMED (`akamed@akamed.com.br`).

<!-- mcp-name: io.github.aramisakamed/minigat-rerank-mcp -->
