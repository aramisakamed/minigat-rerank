# Launch Posts & Traction Kit — `MiniGAT-Rerank` (`v0.1.2`)

> **Human-review drafts only.** Review, adjust tone if desired, and post manually from your accounts.

---

## 1. Hacker News — Show HN (English)

**Title:**
```text
Show HN: MiniGAT-Rerank – 1.1MB ONNX graph-aware reranker with abstention gate (<3ms CPU)
```

**URL:**
```text
https://github.com/aramisakamed/minigat-rerank
```

**First Comment (post immediately after submitting):**
```text
Hi HN! I built MiniGAT-Rerank to fix three failure modes I kept hitting with standard cross-encoders (MiniLM, BGE-reranker-v2-m3) in agent memory and technical RAG (CVE supply-chain graphs, SQL/RLS lineage, and code call-graphs):

1. Multi-hop blind spots: When the answer node (e.g., a patch or RLS policy 2–3 hops downstream) doesn't share lexical terms with the query, pure text cross-encoders rank hop-0 distractors above the actual fix.
2. Temporal/contradiction blindness: When `v2` supersedes or contradicts `v1` with nearly identical wording, pure cross-encoders leaked deprecated/contradicted nodes into Top-3 96–100% of the time in our tests.
3. No real abstention: Trying to enforce <5% False Positive Injection Rate (FPIR) on out-of-domain queries with a scalar `max(score)` threshold collapses recall on valid multi-hop queries.

How it works:
- Candidate subgraphs are tiny (`N <= 64` nodes from FTS5/BM25 + 2-hop expansion), so instead of pulling in PyTorch Geometric custom ops, I implemented 3-layer Brody GATv2 using dense masked `N x N` attention in standard ops.
- It exports cleanly to ONNX opset 17 (`281k` params, `1.12 MB` FP32 / `0.37 MB` INT8, max abs error `~3e-6` vs PyTorch) and runs on pure CPU with zero PyTorch and zero `transformers` installed (`74.7 MB` RSS, `~2.6–3.4 ms` P50 in Ultra-Light mode; `23.1 MB` total / `265.7 MB` RSS in Hybrid mode using `ms-marco-MiniLM-L-6-v2` INT8 + Rust `tokenizers`).
- A second global head pools subgraph attention + max representations + top-2 score margin to decide when to abstain (`skip`) instead of polluting small LLM context windows.

Honest numbers & limitations (zero leakage splits):
- Structured multi-hop + temporal holdout (Cybersec / SQL / Code, n=360): 100% Multi+Temp R@3, 0% Deprecated@3, 0% FPIR. Under a Noisy Graph Stress Test (20% random edge drop + 10% noise edges + paraphrased queries), Ultra-Light holds 81.1% and Hybrid 78.9% vs 20.0% for 4-Head PPR and 2.8% for MiniLM.
- Public open-domain multi-hop (HotpotQA + MuSiQue + MultiHop-RAG, blind entity/title graphs, n=375): Hybrid hits 64.0% Multi-Hop R@3 (+9.7 pp over pure MiniLM's 54.3%) at 0.0% FPIR.
- Where it does NOT win: On unstructured free-text retrieval with no curated graph edges, 568M `BGE-reranker-v2-m3` still leads on text semantics (65.9% vs 54.5% on our matched public slice — at 16,344 ms CPU P50 and 4 GB RAM). Use MiniGAT-Rerank when you actually have edges, versions, or strict CPU latency/RAM budgets.

Live in-browser WASM ONNX demo (runs the real 1.12 MB model in your browser, no backend):
https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo

PyPI (`pip install minigat-rerank`), Apache-2.0, plus an optional zero-telemetry stdio MCP server (`minigat-rerank-mcp`, listed on the official MCP Registry and Glama). Would love critical feedback on failure cases and edge schemas!
```

---

## 2. Reddit — `r/LocalLLaMA` & `r/RAG` (English)

**Title:**
```text
I built a 1.12 MB ONNX graph-aware reranker (Mini-GATv2 + Abstention Gate) that runs in ~3 ms on CPU with zero PyTorch — benchmarks vs BM25, 4-Head PPR, MiniLM, and BGE-reranker-v2-m3
```

**Body:**
```markdown
If you run local RAG or agent memory with small LLMs (3B–8B), two things ruin output quality fast:
1. Injecting irrelevant or `deprecated`/superseded chunks into a small context window.
2. Multi-hop chains where the actual fix/policy is 2–3 edges away and doesn't repeat the query's words.

I just open-sourced **MiniGAT-Rerank** (`v0.1.2`, Apache-2.0) — a tiny `281k`-parameter dense masked **GATv2 + Global Abstention Gate** exported to ONNX so you don't need PyTorch or `transformers` in production:

- **Live in-browser WASM demo (runs the real 1.12 MB ONNX file locally in your tab):** https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo
- **GitHub:** https://github.com/aramisakamed/minigat-rerank
- **Hugging Face Weights:** https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0
- **PyPI:** `pip install minigat-rerank` (only `numpy`, `onnxruntime`, `tokenizers`, `huggingface-hub`, `pyyaml`)

### Benchmark Summary (all splits strictly graph-disjoint)

| Model | Disk / RSS | CPU P50 | Structured Multi+Temp R@3 (`Dep@3`) | Noisy Stress (20% Edge Drop) | Public Multi-Hop R@3 (`n=375`) | Public FPIR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25 + 4-Head PPR` | 0 MB / 37 MB | 1.3 ms | 31.7% (`0.0%`) | 20.0% | 5.4% | 7.7% |
| `MiniLM-L-6-v2 INT8` | 22 MB / 500 MB | 736 ms | 30.6% (`96.5%`) | 2.8% | 54.3% | 3.8% |
| `BGE-v2-m3` (568M BF16) | 1.14 GB / 3.98 GB | 16,344 ms | 58.3%* (`100%`) | — | 62.5%* | 0.0% |
| **`MiniGAT Ultra-Light`** | **1.12 MB / 75 MB** | **2.6–3.4 ms** | **100.0% (`0.0%`)** | **81.1%** | 51.0% | **0.0%** |
| **`MiniGAT Hybrid`** | **23.1 MB / 266 MB** | **70–279 ms** | **100.0% (`0.0%`)** | **78.9%** | **64.0%** | **0.0%** |

*\*Evaluated on matched frontier holdout slices (`n=36` structured / `n=24` public) due to BGE's 16s/query CPU latency.*

### Full Transparency: When NOT to use it
If you only have flat unstructured text chunks with no edges or versions, stick with `BGE-reranker-v2-m3` (on GPU) or `MiniLM`. MiniGAT-Rerank shines when you have a graph (code AST/callers, SQL tables/views/RLS, CVE/SBOM supply chain, or bi-temporal agent memory) and want **zero stale leaks, zero OOD noise, and CPU-only speed**.

### Bonus: Local MCP Server in 30 seconds
It also ships with a zero-telemetry stdio MCP server (`minigat-rerank-mcp`, single SQLite WAL file, `--workspace` allowlist, automatic `.env`/secret redaction) that indexes Python AST, SQL DDL/RLS, SBOMs, and Markdown directly into a local knowledge graph for Claude Code / Cursor / Windsurf / Antigravity:

```bash
uvx --from "minigat-rerank[mcp]" minigat-rerank-mcp --help
```

Happy to answer questions about the dense `N <= 64` ONNX trick, the asymmetric abstention loss (`2.5x` FP penalty), or the ablation results!
```

---

## 3. LinkedIn & X/Twitter (PT-BR & EN)

### LinkedIn (PT-BR)
**Anexo recomendado:** `docs/assets/latency_vs_recall.png` (slide 1) + `docs/assets/safety_ablation.png` (slide 2).

```text
Cross-encoders grandes (como BGE-reranker-v2-m3, 568M) são ótimos em texto solto — mas têm 3 pontos cegos sérios em RAG técnico e memória de agentes:

1️⃣ Multi-Hop (2–3 saltos): quando o patch ou política RLS certa não repete palavras da pergunta, o cross-encoder prefere distratores lexicais no hop 0.
2️⃣ Temporalidade e Contradição: quando uma regra v2 substitui ou contradiz uma v1 quase idêntica no texto, até modelos de 568M vazam o nó obsoleto no Top-3 ~100% das vezes.
3️⃣ Abstenção real (Zero Noise): forçar <5% de falsos positivos fora de domínio só com threshold escalar derruba o recall em queries válidas.

Acabei de abrir em Apache-2.0 o MiniGAT-Rerank (v0.1.2) — um reranker híbrido graph-aware ultraleve em ONNX puro para CPU (ZERO PyTorch e ZERO transformers em runtime):

⚡ Módulo Mini-GATv2: 1.12 MB em FP32 (0.37 MB INT8), 281k parâmetros
⚡ Latência CPU: ~3 ms no modo Ultra-Leve (74.7 MB RAM) — mais de 4.000× mais rápido que BGE-v2-m3 em CPU
🛡️ Segurança: 0.0% de vazamento de nós deprecated no Top-3 e 0.0% de FPIR fora de domínio
📈 Generalização aberta (HotpotQA + MuSiQue + MultiHop-RAG): +9.7 p.p. em Multi-Hop R@3 sobre MiniLM puro (64.0% vs 54.3%)
🧪 Teste de estresse ruidoso (20% arestas dropadas + queries parafraseadas): 81.1% R@3 vs 20.0% do PPR determinístico e 2.8% do MiniLM
🔌 Vem com MCP Server local zero-telemetria (`minigat-rerank-mcp`) sobre SQLite WAL para plugar no Claude Code, Cursor, Windsurf ou Antigravity.

E com total transparência científica: se você só busca em texto plano sem grafo, um cross-encoder grande ainda vence. O MiniGAT-Rerank foi feito para grafos de código (AST), linhagem SQL/RLS, Cybersec (CVE/SBOM) e memória bi-temporal de agentes em CPU.

Teste AGORA no navegador (o ONNX de 1.12 MB roda direto em WebAssembly no seu browser, sem servidor):
👉 https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo

Código, pesos e pacote:
• GitHub: https://github.com/aramisakamed/minigat-rerank
• Hugging Face: https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0
• PyPI: pip install minigat-rerank

#RAG #AI #GraphNeuralNetworks #ONNX #MCP #OpenSource #MachineLearning
```

### X / Twitter Thread (EN — 4 posts)
**Post 1 (attach `docs/assets/latency_vs_recall.png`):**
```text
Cross-encoders like BGE-v2-m3 (568M) have a huge blind spot in graph RAG & agent memory:
- 2–3 hop fixes with zero lexical overlap
- deprecated/superseded nodes (100% leak into Top-3)
- 16 seconds/query on CPU

I open-sourced MiniGAT-Rerank (Apache-2.0): a 1.12 MB ONNX GATv2 + Abstention Gate running in ~3ms on pure CPU (zero PyTorch). 🧵👇
```

**Post 2 (attach `docs/assets/safety_ablation.png`):**
```text
Key trick: candidate subgraphs are tiny (N ≤ 64), so dense masked N×N GATv2 exports to ONNX opset 17 with ZERO PyG custom ops (`3e-6` parity vs PyTorch).

Result:
• 0.0% deprecated leaks (vs 100% BGE / 96.5% MiniLM)
• 0.0% OOD FPIR via global abstention head
• +9.7 pp over MiniLM on HotpotQA/MuSiQue/MultiHop-RAG (64.0% vs 54.3%)
• 81.1% R@3 under 20% edge-drop stress test
```

**Post 3:**
```text
Honest caveat: on flat unstructured text with no graph edges, 568M BGE-v2-m3 still wins on text semantics.

MiniGAT-Rerank is purpose-built for structured/agent RAG on CPU:
- CVE / SBOM supply chain
- SQL / RLS lineage
- Code AST / call-graphs
- Bi-temporal SQLite agent memory (+ ships a zero-telemetry stdio MCP server!)
```

**Post 4:**
```text
Try the real 1.12 MB ONNX model live in your browser (WASM, no server, no login):
⚡ https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo

Install in 5 seconds (zero PyTorch):
`pip install minigat-rerank`

GitHub: https://github.com/aramisakamed/minigat-rerank
HF Hub: https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0
```

---

## 4. Post-Launch Tracking & `v0.2.0` Roadmap Checklist

- **Metrics dashboards to bookmark:**
  - PyPI Downloads: https://pepy.tech/projects/minigat-rerank
  - GitHub Traffic & Stars: https://github.com/aramisakamed/minigat-rerank/graphs/traffic
  - Hugging Face Model Downloads: https://huggingface.co/aramiskessler/minigat-rerank-v0.1.0
  - Live Space Usage: https://huggingface.co/spaces/aramiskessler/minigat-rerank-demo
- **First 72 hours after HN / Reddit:**
  1. Pin a GitHub Discussion / Issue titled **"Share your graph schema & edge types for v0.2.0"**;
  2. Respond promptly to questions about `N > 64` chunking, bi-encoder Stage-1 options (`bge-small` / `e5-small`), and custom relation types;
  3. Enable PyPI **Trusted Publisher (OIDC)** (`PYPI_OIDC_ENABLED=true`) before cutting `v0.2.0`;
  4. Candidates for **`v0.2.0`** based on expected community requests:
     - Optional `bge-small-en-v1.5` / `multilingual-e5-small` ONNX bi-encoder Stage-1 (`< 15 ms` Hybrid CPU mode!);
     - Native `tokenizers 1.0+` dual-API support in `PureOnnxMiniLMScorer`;
     - TypeScript / JS + Rust (`ort`) bindings sharing the exact `1.12 MB` ONNX model;
     - Counterfactual flywheel fine-tuning CLI (`minigat-rerank finetune --episodes episodes.jsonl`).
