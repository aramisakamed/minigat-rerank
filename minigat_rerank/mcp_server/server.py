"""Zero-telemetry `minigat-rerank-mcp` stdio server (6 tools + 2 resources + WAL SQLite + workspace allowlist).

All logs go strictly to stderr so stdout remains 100% clean for JSON-RPC MCP frames.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from minigat_rerank.adapters.crag_memory import (
    CRAGMemoryRerankAdapter,
    compute_content_hash,
    init_crag_sqlite_schema,
)
from minigat_rerank.mcp_server.indexers import (
    IndexBatch,
    index_code_ast,
    index_docs,
    index_sbom_cve,
    index_sql_schema,
)
from minigat_rerank.mcp_server.security import WorkspaceGuard, redact_secrets
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker
from minigat_rerank.schema import RELATION_TYPES

# Strictly log to stderr — NEVER stdout!
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="[minigat-rerank-mcp] %(levelname)s %(message)s",
)
logger = logging.getLogger("minigat_rerank_mcp")


class MiniGATGraphService:
    """Core stateful service backing the 6 MCP tools and 2 MCP resources (single SQLite WAL)."""

    def __init__(
        self,
        db_path: Path,
        engine: OnnxMiniGATReranker,
        allowed_workspaces: list[Path | str] | None = None,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.engine = engine
        self.read_only = read_only
        self.guard = WorkspaceGuard(list(allowed_workspaces or []))

        if read_only:
            self.conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            init_crag_sqlite_schema(self.conn, vps_mega_dag_style=True)
        self.conn.row_factory = sqlite3.Row
        self.adapter = CRAGMemoryRerankAdapter(self.conn, engine=engine, read_only=read_only)

    def close(self) -> None:
        self.conn.close()

    def _require_writable(self) -> None:
        if self.read_only:
            raise PermissionError("Database opened in read-only mode; write operations are disabled.")

    # Tool 1: graph_retrieve
    def graph_retrieve(
        self,
        query: str,
        top_k: int = 5,
        domain: str = "general",
        query_entities: list[str] | None = None,
        as_of_ts: float | None = None,
    ) -> dict[str, Any]:
        return self.adapter.retrieve_and_rerank(
            query=query,
            top_k=max(1, min(top_k, 32)),
            query_domain=domain,
            query_entities=query_entities,
            as_of_ts=as_of_ts,
        )

    # Tool 2: graph_index_workspace
    def graph_index_workspace(
        self,
        workspace_path: str,
        kinds: list[str] | None = None,
        max_files: int = 120,
    ) -> dict[str, Any]:
        self._require_writable()
        root = self.guard.validate_path(workspace_path)
        selected_kinds = kinds or ["code_ast", "sql_schema", "sbom_cve", "docs"]
        dispatch = {
            "code_ast": index_code_ast,
            "sql_schema": index_sql_schema,
            "sbom_cve": index_sbom_cve,
            "docs": index_docs,
        }

        total_entries = 0
        total_edges = 0
        total_files = 0
        total_redacted = 0

        for kind in selected_kinds:
            fn = dispatch.get(kind)
            if fn is None:
                continue
            batch: IndexBatch = fn(root, self.guard, max_files=max_files)
            total_files += batch.files_scanned
            total_redacted += batch.secrets_redacted
            for e in batch.entries:
                self._upsert_entry_row(
                    slug=e.slug,
                    title=e.title,
                    content=e.content,
                    domain=e.domain,
                    source=e.source,
                    aliases=e.aliases,
                    tags=e.tags,
                    error_signatures=e.error_signatures,
                )
                total_entries += 1
            for ed in batch.edges:
                self._upsert_edge_row(ed.src_slug, ed.dst_slug, ed.rel, weight=ed.weight, scope=ed.scope)
                total_edges += 1
        self.conn.commit()
        return {
            "workspace": str(root),
            "kinds": selected_kinds,
            "files_scanned": total_files,
            "entries_upserted": total_entries,
            "edges_upserted": total_edges,
            "secrets_redacted": total_redacted,
        }

    def _upsert_entry_row(
        self,
        slug: str,
        title: str,
        content: str,
        domain: str = "general",
        source: str = "mcp",
        aliases: str = "",
        tags: str = "",
        error_signatures: str = "",
        status: str = "active",
        weight: float = 1.0,
        pinned: bool = False,
    ) -> int:
        safe_title, r1 = redact_secrets(title)
        safe_content, r2 = redact_secrets(content)
        now = time.time()
        chash = compute_content_hash(slug, safe_content)
        self.conn.execute(
            """
            INSERT INTO memory_entries(
                slug, content_hash, title, aliases, error_signatures, source, domain,
                content, tags, status, weight, pinned, last_verified_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                content_hash=excluded.content_hash,
                title=excluded.title,
                aliases=excluded.aliases,
                error_signatures=excluded.error_signatures,
                domain=excluded.domain,
                content=excluded.content,
                tags=excluded.tags,
                status=excluded.status,
                weight=excluded.weight,
                pinned=excluded.pinned,
                last_verified_at=excluded.last_verified_at
            """,
            (
                slug,
                chash,
                safe_title,
                aliases,
                error_signatures,
                source,
                domain,
                safe_content,
                tags,
                status,
                float(weight),
                1 if pinned else 0,
                now,
                now,
            ),
        )
        return r1 + r2

    def _upsert_edge_row(
        self,
        src_slug: str,
        dst_slug: str,
        rel: str,
        weight: float = 1.0,
        scope: str = "global",
        status: str = "active",
        valid_from: float = 0.0,
        valid_to: float | None = None,
        derived: bool = False,
    ) -> None:
        safe_rel = rel if rel in RELATION_TYPES else "co_ocorre"
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO memory_edges(
                src_slug, rel, dst_slug, weight, status, scope, valid_from, valid_to, observed_at, derived
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(src_slug, rel, dst_slug, scope, valid_from) DO UPDATE SET
                weight=excluded.weight,
                status=excluded.status,
                valid_to=excluded.valid_to,
                observed_at=excluded.observed_at
            """,
            (src_slug, safe_rel, dst_slug, float(weight), status, scope, float(valid_from), valid_to, now, 1 if derived else 0),
        )

    # Tool 3: graph_upsert_knowledge
    def graph_upsert_knowledge(
        self,
        slug: str,
        title: str,
        content: str,
        domain: str = "general",
        edges: list[dict[str, Any]] | None = None,
        aliases: str = "",
        tags: str = "",
        status: str = "active",
        weight: float = 1.0,
        pinned: bool = False,
        supersedes_slug: str | None = None,
        contradicts_slug: str | None = None,
    ) -> dict[str, Any]:
        self._require_writable()
        redactions = self._upsert_entry_row(
            slug=slug,
            title=title,
            content=content,
            domain=domain,
            aliases=aliases,
            tags=tags,
            status=status,
            weight=weight,
            pinned=pinned,
        )
        edges_added = 0
        for e in edges or []:
            self._upsert_edge_row(
                src_slug=str(e.get("src_slug", slug)),
                dst_slug=str(e["dst_slug"]),
                rel=str(e.get("rel", "co_ocorre")),
                weight=float(e.get("weight", 1.0)),
                scope=str(e.get("scope", domain)),
            )
            edges_added += 1

        now = time.time()
        if supersedes_slug:
            self._upsert_edge_row(slug, supersedes_slug, "substitui", weight=1.8, scope=domain)
            self.conn.execute(
                "UPDATE memory_entries SET status='deprecated', merged_into=? WHERE slug=?",
                (slug, supersedes_slug),
            )
            self.conn.execute(
                "UPDATE memory_edges SET valid_to=?, status='deprecated' WHERE dst_slug=? AND rel IN ('mitiga','corrige','requer') AND valid_to IS NULL",
                (now, supersedes_slug),
            )
            edges_added += 1

        if contradicts_slug:
            self._upsert_edge_row(slug, contradicts_slug, "contradiz", weight=1.6, scope=domain)
            edges_added += 1

        self.conn.commit()
        return {
            "slug": slug,
            "status": status,
            "edges_upserted": edges_added,
            "secrets_redacted": redactions,
            "superseded": supersedes_slug,
            "contradicted": contradicts_slug,
        }

    # Tool 4: graph_feedback
    def graph_feedback(
        self,
        slug: str,
        outcome: str,
        edge_id: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        self._require_writable()
        now = time.time()
        norm = outcome.strip().lower()
        if norm in ("helpful", "success", "positive", "ok"):
            self.conn.execute(
                "UPDATE memory_entries SET success_count = success_count + 1, last_verified_at = ? WHERE slug = ?",
                (now, slug),
            )
            if edge_id is not None:
                self.conn.execute("UPDATE memory_edges SET success_count = success_count + 1 WHERE id = ?", (edge_id,))
        elif norm in ("harmful", "fail", "negative", "wrong"):
            self.conn.execute(
                "UPDATE memory_entries SET fail_count = fail_count + 1 WHERE slug = ?",
                (slug,),
            )
            if edge_id is not None:
                self.conn.execute("UPDATE memory_edges SET fail_count = fail_count + 1 WHERE id = ?", (edge_id,))
        elif norm in ("deprecated", "obsolete", "invalidate"):
            self.conn.execute("UPDATE memory_entries SET status = 'deprecated' WHERE slug = ?", (slug,))
        else:
            raise ValueError(f"Unsupported outcome '{outcome}'. Use helpful|harmful|deprecated.")

        self.conn.commit()
        row = self.conn.execute(
            "SELECT slug, status, success_count, fail_count FROM memory_entries WHERE slug = ?",
            (slug,),
        ).fetchone()
        return {
            "slug": slug,
            "outcome": norm,
            "note": redact_secrets(note)[0] if note else "",
            "updated": dict(row) if row else None,
        }

    # Tool 5: graph_explain_path
    def graph_explain_path(self, src_slug: str, dst_slug: str, max_hops: int = 4) -> dict[str, Any]:
        max_hops = max(1, min(max_hops, 6))
        queue: deque[tuple[str, list[dict[str, Any]]]] = deque([(src_slug, [])])
        visited: set[str] = {src_slug}
        found_path: list[dict[str, Any]] | None = None

        while queue:
            curr, path = queue.popleft()
            if curr == dst_slug:
                found_path = path
                break
            if len(path) >= max_hops:
                continue
            rows = self.conn.execute(
                "SELECT src_slug, dst_slug, rel, weight, status, valid_from, valid_to FROM memory_edges WHERE src_slug = ? OR dst_slug = ?",
                (curr, curr),
            ).fetchall()
            for r in rows:
                if r["src_slug"] == curr:
                    nxt, direction = str(r["dst_slug"]), "out"
                else:
                    nxt, direction = str(r["src_slug"]), "in"
                if nxt in visited:
                    continue
                visited.add(nxt)
                step = {
                    "from": curr,
                    "to": nxt,
                    "rel": str(r["rel"]),
                    "direction": direction,
                    "weight": float(r["weight"]),
                    "status": str(r["status"]),
                }
                queue.append((nxt, path + [step]))

        return {
            "src_slug": src_slug,
            "dst_slug": dst_slug,
            "found": found_path is not None,
            "hops": len(found_path) if found_path is not None else -1,
            "path": found_path or [],
        }

    # Tool 6: graph_maintain
    def graph_maintain(
        self,
        action: str = "stats",
        prune_deprecated_older_than_days: int | None = None,
        rebuild_fts: bool = False,
    ) -> dict[str, Any]:
        if action == "stats" and not rebuild_fts and prune_deprecated_older_than_days is None:
            return self.get_stats()

        self._require_writable()
        summary: dict[str, Any] = {"action": action}
        if rebuild_fts or action == "rebuild_fts":
            self.conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('rebuild')")
            summary["fts_rebuilt"] = True
        if prune_deprecated_older_than_days is not None or action == "prune_expired_edges":
            cutoff = time.time() - (prune_deprecated_older_than_days or 90) * 86_400.0
            cur = self.conn.execute(
                "DELETE FROM memory_edges WHERE status = 'deprecated' AND observed_at > 0 AND observed_at < ?",
                (cutoff,),
            )
            summary["pruned_edges"] = cur.rowcount
        if action == "vacuum":
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            summary["wal_checkpointed"] = True
        if action == "check_integrity":
            res = self.conn.execute("PRAGMA integrity_check;").fetchone()[0]
            summary["integrity"] = res
        self.conn.commit()
        summary["stats"] = self.get_stats()
        return summary

    # Resource 1: minigat://stats
    def get_stats(self) -> dict[str, Any]:
        node_status = dict(self.conn.execute("SELECT status, COUNT(*) FROM memory_entries GROUP BY status").fetchall())
        edge_status = dict(self.conn.execute("SELECT status, COUNT(*) FROM memory_edges GROUP BY status").fetchall())
        domains = dict(self.conn.execute("SELECT domain, COUNT(*) FROM memory_entries GROUP BY domain ORDER BY 2 DESC").fetchall())
        rels = dict(self.conn.execute("SELECT rel, COUNT(*) FROM memory_edges GROUP BY rel ORDER BY 2 DESC").fetchall())
        journal = self.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "read_only": self.read_only,
            "journal_mode": journal,
            "model_onnx": str(self.engine.onnx_path),
            "abstain_threshold": self.engine.abstain_threshold,
            "nodes_total": sum(node_status.values()),
            "nodes_by_status": node_status,
            "edges_total": sum(edge_status.values()),
            "edges_by_status": edge_status,
            "domains": domains,
            "relations": rels,
        }

    # Resource 2: minigat://conflicts
    def get_conflicts(self, limit: int = 50) -> dict[str, Any]:
        conflict_edges = [
            dict(r)
            for r in self.conn.execute(
                """
                SELECT id, src_slug, rel, dst_slug, weight, status, scope
                FROM memory_edges
                WHERE rel IN ('contradiz', 'substitui')
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        ]
        high_fail_nodes = [
            dict(r)
            for r in self.conn.execute(
                """
                SELECT slug, title, domain, status, success_count, fail_count
                FROM memory_entries
                WHERE fail_count > success_count AND status = 'active'
                ORDER BY fail_count DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        ]
        return {
            "conflict_edges_count": len(conflict_edges),
            "conflict_edges": conflict_edges,
            "high_failure_active_nodes": high_fail_nodes,
        }


def build_fastmcp_server(service: MiniGATGraphService) -> Any:
    """Create the official MCP server (compatible with both mcp 2.x MCPServer and mcp 1.x FastMCP)."""
    try:
        from mcp.server.mcpserver import MCPServer as _ServerCls
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _ServerCls

    mcp = _ServerCls("minigat-rerank-mcp")

    @mcp.tool()
    def graph_retrieve(
        query: str,
        top_k: int = 5,
        domain: str = "general",
        query_entities: list[str] | None = None,
        as_of_ts: float | None = None,
    ) -> str:
        """Retrieve a 2-hop candidate subgraph and rerank with ONNX Mini-GATv2 + abstention gate."""
        return json.dumps(
            service.graph_retrieve(query, top_k=top_k, domain=domain, query_entities=query_entities, as_of_ts=as_of_ts),
            ensure_ascii=False,
        )

    @mcp.tool()
    def graph_index_workspace(
        workspace_path: str,
        kinds: list[str] | None = None,
        max_files: int = 120,
    ) -> str:
        """Index allowlisted workspace files (`code_ast`, `sql_schema`, `sbom_cve`, `docs`) with secret redaction."""
        return json.dumps(
            service.graph_index_workspace(workspace_path, kinds=kinds, max_files=max_files),
            ensure_ascii=False,
        )

    @mcp.tool()
    def graph_upsert_knowledge(
        slug: str,
        title: str,
        content: str,
        domain: str = "general",
        edges: list[dict[str, Any]] | None = None,
        aliases: str = "",
        tags: str = "",
        status: str = "active",
        weight: float = 1.0,
        pinned: bool = False,
        supersedes_slug: str | None = None,
        contradicts_slug: str | None = None,
    ) -> str:
        """Upsert bi-temporal knowledge entry and typed edges (supports `supersedes_slug` and `contradicts_slug`)."""
        return json.dumps(
            service.graph_upsert_knowledge(
                slug=slug,
                title=title,
                content=content,
                domain=domain,
                edges=edges,
                aliases=aliases,
                tags=tags,
                status=status,
                weight=weight,
                pinned=pinned,
                supersedes_slug=supersedes_slug,
                contradicts_slug=contradicts_slug,
            ),
            ensure_ascii=False,
        )

    @mcp.tool()
    def graph_feedback(slug: str, outcome: str, edge_id: int | None = None, note: str = "") -> str:
        """Record retrieval outcome feedback (`helpful`, `harmful`, or `deprecated`) for continual graph hygiene."""
        return json.dumps(
            service.graph_feedback(slug=slug, outcome=outcome, edge_id=edge_id, note=note),
            ensure_ascii=False,
        )

    @mcp.tool()
    def graph_explain_path(src_slug: str, dst_slug: str, max_hops: int = 4) -> str:
        """Explain shortest typed relation path between two graph nodes."""
        return json.dumps(
            service.graph_explain_path(src_slug=src_slug, dst_slug=dst_slug, max_hops=max_hops),
            ensure_ascii=False,
        )

    @mcp.tool()
    def graph_maintain(
        action: str = "stats",
        prune_deprecated_older_than_days: int | None = None,
        rebuild_fts: bool = False,
    ) -> str:
        """Run graph maintenance (`stats`, `rebuild_fts`, `prune_expired_edges`, `vacuum`, `check_integrity`)."""
        return json.dumps(
            service.graph_maintain(
                action=action,
                prune_deprecated_older_than_days=prune_deprecated_older_than_days,
                rebuild_fts=rebuild_fts,
            ),
            ensure_ascii=False,
        )

    @mcp.resource("minigat://stats")
    def resource_stats() -> str:
        """Live graph statistics, domains, relations, and ONNX runtime configuration."""
        return json.dumps(service.get_stats(), indent=2, ensure_ascii=False)

    @mcp.resource("minigat://conflicts")
    def resource_conflicts() -> str:
        """Active contradictions, superseding links, and high-failure active entries."""
        return json.dumps(service.get_conflicts(), indent=2, ensure_ascii=False)

    return mcp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MiniGAT-Rerank zero-telemetry stdio MCP server.")
    parser.add_argument("--db", type=Path, required=True, help="Path to SQLite WAL graph database.")
    parser.add_argument("--model-bundle", type=Path, required=True, help="Directory with model_fp32.onnx + runtime_config.json.")
    parser.add_argument("--minilm-dir", type=Path, default=None, help="Optional MiniLM ONNX INT8 + tokenizer.json directory for Hybrid mode.")
    parser.add_argument("--use-int8", action="store_true", help="Use INT8 quantized Mini-GATv2 ONNX weights.")
    parser.add_argument("--workspace", action="append", default=[], help="Allowlisted workspace path (repeatable).")
    parser.add_argument("--read-only", action="store_true", help="Open SQLite in strict read-only URI mode.")
    args = parser.parse_args(argv)

    stage1 = None
    if args.minilm_dir is not None:
        from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer

        stage1 = PureOnnxMiniLMScorer(
            onnx_path=args.minilm_dir / "model_int8.onnx",
            tokenizer_json_path=args.minilm_dir / "tokenizer.json",
        )

    engine = OnnxMiniGATReranker.from_bundle(
        args.model_bundle,
        use_int8=args.use_int8,
        stage1_scorer=stage1,
    )
    service = MiniGATGraphService(
        db_path=args.db,
        engine=engine,
        allowed_workspaces=args.workspace,
        read_only=args.read_only,
    )
    logger.info("Started stdio server db=%s read_only=%s workspaces=%d", args.db, args.read_only, len(args.workspace))
    mcp = build_fastmcp_server(service)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
