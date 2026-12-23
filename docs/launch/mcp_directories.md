# MCP Directory Submission Guide — `minigat-rerank-mcp`

Ready-to-submit snippets for listing `minigat-rerank-mcp` across the major MCP directories after human review.

---

## 1. Official MCP Registry (`modelcontextprotocol/registry` & `modelcontextprotocol/servers`)

- **Schema file already included in repo root:** `server.json` (`io.github.aramisakamed/minigat-rerank-mcp`)
- **Official Registry CLI submission:**
  ```bash
  # Authenticate with GitHub namespace `io.github.aramisakamed`
  mcp-publisher login github
  mcp-publisher publish
  ```
- **Entry for `modelcontextprotocol/servers` (Community Servers PR):**
  ```markdown
  - **[MiniGAT-Rerank](https://github.com/aramisakamed/minigat-rerank)** - Zero-telemetry local graph RAG & agent-memory MCP server powered by a 1.12 MB ONNX Mini-GATv2 reranker with global abstention gate (pure CPU, zero PyTorch). Supports AST/SQL/SBOM/docs indexing, bi-temporal superseding (`substitui`/`contradiz`), path explanations, and SQLite WAL storage.
  ```

---

## 2. `punkpeye/awesome-mcp-servers`

- **Target repository:** https://github.com/punkpeye/awesome-mcp-servers
- **Recommended section:** `Knowledge & Memory` (or `Search & Data Extraction`)
- **Line to add in PR:**
  ```markdown
  - [aramisakamed/minigat-rerank](https://github.com/aramisakamed/minigat-rerank) 🐍 🏠 - Ultralight (1.12 MB ONNX, <3 ms CPU, zero PyTorch) graph-aware reranker and bi-temporal SQLite memory MCP server with global abstention gate (`FPIR = 0%`) and AST/SQL/SBOM/docs workspace indexing.
  ```

---

## 3. Smithery (`https://smithery.ai`)

- **Config file already included in repo root:** `smithery.yaml`
- **Submit URL:** https://smithery.ai/new → connect `https://github.com/aramisakamed/minigat-rerank`
- **Short description:**
  > Pure-CPU ONNX (1.12 MB, zero PyTorch) graph-aware reranker & bi-temporal SQLite memory MCP server with global abstention gate and safe workspace indexing.
- **Tags:** `rag`, `memory`, `knowledge-graph`, `reranker`, `onnx`, `sqlite`, `local-first`

---

## 4. Glama (`https://glama.ai/mcp/servers`)

- **Submit URL:** https://glama.ai/mcp/servers/submit
- **GitHub URL:** `https://github.com/aramisakamed/minigat-rerank`
- **Category:** `Memory` / `Developer Tools`
- **Security highlights to note in form:**
  - 100% local stdio transport, zero telemetry, logs strictly to `stderr`;
  - Single-file SQLite WAL storage + strict `--read-only` URI mode;
  - Mandatory `--workspace` path allowlist preventing traversal/symlink escapes;
  - Automatic file blocklist (`.env`, `*.pem`, `*.key`, SSH keys) + secret redaction (AWS, GitHub, OpenAI, Google, JWT, DB passwords).
