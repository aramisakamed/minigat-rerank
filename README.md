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

# MiniGAT-Rerank (`v0.1.0`)

**Ultralight graph-aware hybrid reranker (`Mini-GATv2` + Global Abstention Gate) for Multi-Hop RAG, Temporal/Contradiction Graphs, and Agent Memory on pure CPU — zero PyTorch and zero `transformers` required in runtime.**

- **GitHub:** https://github.com/aramisakamed/minigat-rerank
- **Hugging Face Models:** https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0
- **PyPI:** https://pypi.org/project/minigat-rerank/
- **License:** Apache-2.0

`MiniGAT-Rerank` fixes the structural blind spots of pure cross-encoders (`ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-v2-m3`) in graph-backed RAG:
1. **Multi-Hop Chains (2–3 hops):** ranks downstream mitigations/policies/patches with zero lexical overlap to the query.
2. **Temporal Superseding & Contradictions:** suppresses `deprecated`, superseded (`substitui`), and contradicted (`contradiz`) nodes even when text is near-identical (`Deprecated@3 = 0.0%` vs `100%` for MiniLM/BGE).
3. **Zero-Noise Global Abstention Gate:** pools subgraph-level attention/max representations + top-2 score margin to abstain cleanly on out-of-domain or unsupported queries (`FPIR = 0.0%`).
4. **Drop-In CPU-First Deployment:** `1.12 MB` ONNX FP32 (`0.37 MB` INT8), `3.39 ms` P50 in Ultra-Light mode (`74.7 MB` RSS), and **`23.11 MB` total** (`265.7 MB` RSS) in zero-PyTorch Hybrid mode (`MiniLM INT8 + Rust tokenizers + Mini-GATv2`).

---

## Architecture (ONNX-First Dense Masked GATv2, `N ≤ 64`)

- **Stage 1 (Interchangeable):**
  - **Ultra-Light (`ultralight/`):** magnitude-preserving Okapi BM25 + entity/domain signals (`1.12 MB` FP32 / `0.37 MB` INT8).
  - **Hybrid (`hybrid/` + `minilm_l6/`):** `cross-encoder/ms-marco-MiniLM-L-6-v2` INT8 ONNX (`21.99 MB`, Apache-2.0) + standalone Rust `tokenizers` (`tokenizer.json`) + `Mini-GATv2` (`1.12 MB`).
- **Stage 2 (`MiniGATv2Reranker`, `281,011` params):**
  - **12 node features:** `[text_score, bm25_norm, entity_overlap, domain_match, is_seed, hop_dist, log_node_weight, pinned, recency_decay, success_rate, fail_rate, is_deprecated]`.
  - **25 directed relation embeddings** (`12` relation types × `in`/`out` + `self_loop`) + **4 edge scalars** `[edge_weight, is_temporally_valid, scope_match, is_derived]`.
  - **3 Dense `GATv2` layers** (`hidden_dim=96`, `heads=4`, residual `LayerNorm` + `GELU` FFN, standard ONNX opset 17 ops — zero PyG custom ops).
  - **Dual heads:** skip-connected per-node ranking MLP + global abstention gate (attention pooling + max pooling + top-2 score gap + raw graph-evidence summary).

---

## Benchmarks (Holdout — Zero Leakage Verified)

### 1. ONNX Export Parity & Standalone Zero-PyTorch CPU Footprint

| Model | Params | Disk Size (FP32 / INT8) | Max Abs Err vs PyTorch (FP32) | CPU P50 / P95 (`ms/query`) | Standalone RSS (`MB`) | `torch` / `transformers` Imported |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mini-GATv2` module only (`N=24`)** | `281,011` | `1.12 / 0.37 MB` | `2.38e-06` | **`1.33 / 5.43 ms`** | `71.7 MB` | `False` / `False` |
| **Ultra-Light (`bm25_minigat_3L_v2`)** | `281,011` | **`1.12 / 0.37 MB`** | `3.22e-06` (nodes) / `2.38e-06` (abstain) | **`3.39 / 7.61 ms`** *(INT8: `2.27 ms`)* | **`74.7 MB`** | **`False` / `False`** |
| **Hybrid (`minilm_minigat_3L_v2`)** | `22M + 281k` | **`23.11 MB` total** | `2.86e-06` (nodes) / `1.91e-06` (abstain) | `279–834 ms`* | **`265.7 MB`** | **`False` / `False`** |
| `BAAI/bge-reranker-v2-m3` (`BF16`, 8t) | `568M` | `1.14 GB` (`2.27 GB` FP32) | n/a | **`16,344 / 22,088 ms`** | **`3,978.0 MB`** | `True` / `True` |

*\*Hybrid latency scales linearly with Stage-1 MiniLM candidate count (`24` passages ≈ `280–830 ms` depending on CPU load; `20–58×` faster than `BGE-v2-m3` on CPU).*

### 2. Structured Domain Suite (Cybersec / SQL Lineage / Code AST — Graph & Entity Disjoint)

| Split | Model | Single-Hop R@3 | Multi-Hop R@3 / NDCG@5 | Temporal/Contr. R@3 (`Dep@3`) | Multi+Temp R@3 | FPIR | FAR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full (`n=360`) | `bm25` | 100.0% | 5.3% / 8.1% | 100.0% (`100.0%`) | 35.3% | 0.0% | 27.4% |
| Full (`n=360`) | `bm25_4head_ppr` | 100.0% | 14.6% / 28.1% | 68.4% (`0.0%`) | 31.7% | 0.0% | 0.0% |
| Full (`n=360`) | `minilm_l6_onnx_int8` | 100.0% | 0.0% / 0.0% | 96.5% (`96.5%`) | 30.6% | 0.0% | 49.6% |
| Full (`n=360`) | **`bm25_minigat_3L_v2` (`τ=0.50`)** | **100.0%** | **100.0% / 100.0%** | **100.0% (`0.0%`)** | **100.0%** | **0.0%** | **0.0%** |
| Full (`n=360`) | **`minilm_minigat_3L_v2` (`τ=0.50`)** | **100.0%** | **100.0% / 100.0%** | **100.0% (`0.0%`)** | **100.0%** | **0.0%** | **0.0%** |
| Matched (`n=36`) | `bge_reranker_v2_m3` | 100.0% | 37.5% / 38.0% | 100.0% (`100.0%`) | 58.3% | 0.0% | 12.5% |
| Matched (`n=36`) | **`bm25_minigat_3L_v2` / `minilm_minigat_3L_v2`** | **100.0%** | **100.0% / 100.0%** | **100.0% (`0.0%`)** | **100.0%** | **0.0%** | **0.0%** |

### 3. Noisy Graph Stress Test (20% Edge Drop + 10% Noise Edges + Paraphrased Queries, `n=360`)

| Model | Single-Hop R@3 | Multi-Hop R@3 | Temporal/Contr. R@3 (`Dep@3`) | Multi+Temp R@3 | FPIR | FAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 66.7% | 0.0% | 68.4% (`68.4%`) | 21.7% | 0.0% | 60.7% |
| `bm25_4head_ppr` | 100.0% | 0.0% | 63.2% (`0.0%`) | 20.0% | 0.0% | 0.0% |
| `minilm_l6_onnx_int8` | 9.7% | 0.0% | 8.8% (`8.8%`) | 2.8% | 0.0% | 95.2% |
| **`bm25_minigat_3L_v2` (`τ=0.50`)** | **100.0%** | **73.2%** | **98.2% (`7.0%`)** | **81.1%** | **0.0%** | **8.7%** |
| **`minilm_minigat_3L_v2` (`τ=0.50`)** | **100.0%** | **78.9%** | **78.9% (`0.0%`)** | **78.9%** | **0.0%** | **9.9%** |

### 4. Public Open-Domain Multi-Hop Benchmarks (`HotpotQA` + `MuSiQue` + `MultiHop-RAG`)

Blind-to-labels graph construction (title mentions + rare entity co-occurrence + timestamps only).

| Split | Model | Multi-Hop R@3 / NDCG@5 | Multi+Temp R@3 *(Ungated)* | FPIR | FAR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Public Full (`n=375`) | `bm25` | 14.4% / 16.1% | 16.6% *(57.8%)* | 11.5% | 75.4% |
| Public Full (`n=375`) | `bm25_4head_ppr` | 5.4% / 6.1% | 6.7% *(52.6%)* | 7.7% | 77.4% |
| Public Full (`n=375`) | `minilm_l6_onnx_int8` | 54.3% / 60.0% | 52.6% *(60.2%)* | 3.8% | 17.5% |
| Public Full (`n=375`) | **`bm25_minigat_3L_v2`** | 51.0% / 53.0% | **47.0%** *(60.8%)* | **0.0%** | 32.7% |
| Public Full (`n=375`) | **`minilm_minigat_3L_v2` (conformal `pub_val` τ)** | **64.0% / 65.8%** | **61.0%** *(66.0%)* | **0.0%** | 22.3% |
| Public Matched (`n=24`) | `bge_reranker_v2_m3` *(frontier reference)* | **62.5% / 65.9%** | **65.9%** *(70.5%)* | 0.0% | 9.1% |

> **Transparency note:** On open-domain free-text news/Wikipedia benchmarks without curated relation graphs, 568M `BGE-v2-m3` still leads on free-text semantic reasoning (`65.9%` vs `54.5%` matched / `61.0%` full), while `MiniLM + Mini-GATv2` outperforms pure `MiniLM` by **`+9.7 p.p.` Multi-Hop R@3** (`64.0%` vs `54.3%`) at **`0.0%` FPIR** and **`20–58×` lower CPU latency** than `BGE-v2-m3`.

### 5. Zero-Shot Production Bi-Temporal Graph Smoke Test

Evaluated zero-shot against a live multi-domain bi-temporal SQLite knowledge DAG (`305` nodes, `89` deprecated, `539` typed edges across 17 domains):
- **`hybrid_v2` (`τ=0.50`):** **7/7 accuracy** (`100%` in-domain retrieval `3/3`, **`0.0%` OOD FPIR `4/4` abstained**, `0` deprecated leaks in Top-3).
- **`ultralight_v2` (`τ=0.50`):** **`12.3 ms` P50 latency**, **`0.0%` OOD FPIR (`4/4` abstained)**, `0` deprecated leaks.

---

## Installation

```bash
# Core zero-PyTorch CPU runtime (~35 MB dependencies)
pip install minigat-rerank

# With zero-telemetry MCP server (`minigat-rerank-mcp`)
pip install "minigat-rerank[mcp]"
```

---

## Quickstart

### 1. Load directly from Hugging Face Hub (`from_pretrained`)

```python
from minigat_rerank import from_pretrained, rerank

# Ultra-Light mode (1.12 MB ONNX, ~3 ms CPU, zero PyTorch)
engine = from_pretrained("aramiskessler/minigat-rerank-v0.1.0", mode="ultralight")

# Or Hybrid mode (23 MB total: MiniLM INT8 + Rust tokenizers + Mini-GATv2, zero PyTorch)
# engine = from_pretrained("aramiskessler/minigat-rerank-v0.1.0", mode="hybrid")

result = rerank(
    query="How to mitigate CVE-2026-10001 affecting edge-gw?",
    nodes=[
        {"node_id": "n1", "title": "CVE-2026-10001", "text": "Heap write in libtls on edge-gw", "domain": "cybersec"},
        {"node_id": "n2", "title": "Patch v4.2", "text": "Enable canonical parser mode and upgrade runtime", "domain": "cybersec"},
        {"node_id": "n3", "title": "Legacy Guidance", "text": "Disable handshake check on libtls", "domain": "cybersec", "is_deprecated": True},
    ],
    edges=[
        {"src": "n1", "dst": "n2", "rel_type": "mitiga", "edge_weight": 1.5},
        {"src": "n2", "dst": "n3", "rel_type": "substitui", "edge_weight": 1.8},
    ],
    engine=engine,
    query_domain="cybersec",
)
print(result["abstain"], result["confidence"], result["ranked_nodes"])
```

### 2. Drop-In SQLite Adapter (`CRAGMemoryStore`)

```python
from minigat_rerank import from_pretrained
from minigat_rerank.adapters import CRAGMemoryRerankAdapter

engine = from_pretrained("aramiskessler/minigat-rerank-v0.1.0", mode="hybrid")
adapter = CRAGMemoryRerankAdapter("./.minigat/graph.sqlite", engine=engine, read_only=True)
res = adapter.retrieve_and_rerank(
    "How to enforce PostgreSQL row-level security without bypassing tenant isolation?",
    top_k=3,
    query_domain="postgres_rls",
)
```

### 3. Zero-Telemetry MCP Server (`minigat-rerank-mcp`)

Runs over `stdio` (logs strictly to `stderr`), single SQLite WAL file, `--workspace` path allowlist, and automatic secret redaction (`.env`, `*.pem`, AWS/GitHub/OpenAI/JWT/DB URLs).

```bash
minigat-rerank-mcp \
  --db ./.minigat/graph.sqlite \
  --model-bundle ./minigat_bundle/ultralight \
  --workspace /path/to/your/repo
```

**Exposed Tools (6):**
- `graph_retrieve` — 2-hop FTS5 + `memory_edges` extraction and ONNX Mini-GATv2 reranking with abstention gate.
- `graph_index_workspace` — deterministic indexing of `code_ast`, `sql_schema`, `sbom_cve`, and `docs` inside allowlisted workspaces.
- `graph_upsert_knowledge` — bi-temporal upsert with automatic `substitui` / `contradiz` links and deprecation.
- `graph_feedback` — records `helpful` / `harmful` / `deprecated` outcomes for continual graph hygiene.
- `graph_explain_path` — shortest typed path explanation between two slugs.
- `graph_maintain` — `stats`, `rebuild_fts`, `prune_expired_edges`, `vacuum`, and `check_integrity`.

**Exposed Resources (2):**
- `minigat://stats` — live graph counts, WAL status, domain/relation distribution, and runtime config.
- `minigat://conflicts` — active `contradiz`/`substitui` links and high-failure active nodes.

---

## License & Attribution

Licensed under the **Apache License, Version 2.0** (`LICENSE`, `NOTICE`).
Copyright 2026 Aramis Kessler Agostini / AKAMED (`akamed@akamed.com.br`).
