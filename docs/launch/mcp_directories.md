# MCP Directory Submission Guide — `minigat-rerank-mcp`

Verified submission steps for listing `minigat-rerank-mcp` across the major MCP directories (updated against current registry/PR policies).

---

## 1. Glama (`https://glama.ai/mcp/servers`) — Do This First!
> Submitting to Glama first unlocks the listing badge required by `punkpeye/awesome-mcp-servers`.

- **Submit URL:** https://glama.ai/mcp/servers → click the **"Add Server"** button on the page (modal)
- **GitHub URL:** `https://github.com/aramisakamed/minigat-rerank`
- **Category:** `Memory` / `Developer Tools`
- **Security highlights to note in form:**
  - 100% local stdio transport, zero telemetry, logs strictly to `stderr`;
  - Single-file SQLite WAL storage + strict `--read-only` URI mode;
  - Mandatory `--workspace` path allowlist preventing traversal/symlink escapes;
  - Automatic file blocklist (`.env`, `*.pem`, `*.key`, SSH keys) + secret redaction (AWS, GitHub, OpenAI, Google, JWT, DB passwords).

---

## 2. `punkpeye/awesome-mcp-servers` (After Glama Listing Is Live)
> `CONTRIBUTING.md` requires a backlink/badge to your Glama listing in `README.md` before PRs are merged.

- **Target repository:** https://github.com/punkpeye/awesome-mcp-servers
- **Recommended section:** `Knowledge & Memory` (alphabetical order)
- **Line to add in PR:**
  ```markdown
  - [aramisakamed/minigat-rerank](https://github.com/aramisakamed/minigat-rerank) 🐍 🏠 🍎 🪟 🐧 - Ultralight (1.12 MB ONNX, <3 ms CPU, zero PyTorch) graph-aware reranker and bi-temporal SQLite memory MCP server with global abstention gate (`FPIR = 0%`) and AST/SQL/SBOM/docs workspace indexing.
  ```

---

## 3. Official MCP Registry (`https://registry.modelcontextprotocol.io`)
> `modelcontextprotocol/servers` no longer accepts Community Server PRs in its README; all community servers publish to the official MCP Registry instead.

- **Schema file already included in repo root (schema `2025-12-11`):** `server.json` (`io.github.aramisakamed/minigat-rerank-mcp`)
- **PyPI ownership token:** `<!-- mcp-name: io.github.aramisakamed/minigat-rerank-mcp -->` is now embedded in `README.md` (included automatically in PyPI metadata starting with the next PyPI upload, e.g. `v0.1.2` / `v0.2.0`).
- **Official Registry CLI submission (requires GitHub Device OAuth as an org Owner of `aramisakamed`):**
  ```bash
  # Authenticate via GitHub device flow (opens https://github.com/login/device)
  mcp-publisher login github
  mcp-publisher publish
  ```

---

## 4. Smithery (`https://smithery.ai`)

- **Config file already included in repo root:** `smithery.yaml`
- **Submit URL:** https://smithery.ai/new → connect `https://github.com/aramisakamed/minigat-rerank`
- **Short description:**
  > Pure-CPU ONNX (1.12 MB, zero PyTorch) graph-aware reranker & bi-temporal SQLite memory MCP server with global abstention gate and safe workspace indexing.
- **Tags:** `rag`, `memory`, `knowledge-graph`, `reranker`, `onnx`, `sqlite`, `local-first`
