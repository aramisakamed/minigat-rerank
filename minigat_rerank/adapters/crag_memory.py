"""Drop-in SQLite adapter for CRAGMemoryStore (`memory_entries` + bi-temporal `memory_edges`).

Auto-detects and supports BOTH:
  1. Production VPS Mega-DAG schema (`slug`, `src_slug`/`dst_slug`, `rel`, `status`, `memory_fts` external-content FTS5).
  2. Canonical standalone schema (`id`, `src_id`/`dst_id`, `rel_type`, `is_deprecated`, `memory_entries_fts`).

Supports strict read-only URI mode (`read_only=True` -> `file:...?mode=ro`) for safe live inspection
of production SQLite stores, as well as single-file WAL write helpers for the MCP server.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from collections import deque
from pathlib import Path
from typing import Any

from minigat_rerank.features import tokenize
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker, rerank
from minigat_rerank.schema import EdgeRecord, NodeRecord


def init_crag_sqlite_schema(conn: sqlite3.Connection, vps_mega_dag_style: bool = True) -> None:
    """Initialize SQLite WAL bi-temporal schema (defaults to production VPS Mega-DAG schema)."""
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")

    if vps_mega_dag_style:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                slug TEXT UNIQUE NOT NULL,
                content_hash TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                aliases TEXT NOT NULL DEFAULT '',
                error_signatures TEXT NOT NULL DEFAULT '',
                example_queries TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'manual',
                domain TEXT NOT NULL DEFAULT 'general',
                content TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                tier TEXT NOT NULL DEFAULT 'semantic',
                weight REAL NOT NULL DEFAULT 1.0,
                pinned INTEGER NOT NULL DEFAULT 0,
                success_count INTEGER NOT NULL DEFAULT 0,
                fail_count INTEGER NOT NULL DEFAULT 0,
                last_verified_at REAL,
                is_hub INTEGER NOT NULL DEFAULT 0,
                verified INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                merged_into TEXT
            );

            CREATE TABLE IF NOT EXISTS memory_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_slug TEXT NOT NULL,
                rel TEXT NOT NULL,
                edge_family TEXT NOT NULL DEFAULT 'causal',
                dst_slug TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                status TEXT NOT NULL DEFAULT 'active',
                scope TEXT NOT NULL DEFAULT 'global',
                condition TEXT NOT NULL DEFAULT '',
                pinned INTEGER NOT NULL DEFAULT 0,
                success_count INTEGER NOT NULL DEFAULT 0,
                fail_count INTEGER NOT NULL DEFAULT 0,
                valid_from REAL NOT NULL DEFAULT 0.0,
                valid_to REAL,
                observed_at REAL NOT NULL DEFAULT 0.0,
                derived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(src_slug, rel, dst_slug, scope, valid_from)
            );

            CREATE INDEX IF NOT EXISTS idx_mega_edges_src ON memory_edges(src_slug);
            CREATE INDEX IF NOT EXISTS idx_mega_edges_dst ON memory_edges(dst_slug);
            CREATE INDEX IF NOT EXISTS idx_mega_entries_domain ON memory_entries(domain);

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                title,
                aliases,
                error_signatures,
                example_queries,
                content,
                source,
                tags,
                content='memory_entries',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS memory_entries_ai AFTER INSERT ON memory_entries BEGIN
                INSERT INTO memory_fts(rowid, title, aliases, error_signatures, example_queries, content, source, tags)
                VALUES (new.id, new.title, new.aliases, new.error_signatures, new.example_queries, new.content, new.source, new.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS memory_entries_ad AFTER DELETE ON memory_entries BEGIN
                INSERT INTO memory_fts(memory_fts, rowid, title, aliases, error_signatures, example_queries, content, source, tags)
                VALUES ('delete', old.id, old.title, old.aliases, old.error_signatures, old.example_queries, old.content, old.source, old.tags);
            END;

            CREATE TRIGGER IF NOT EXISTS memory_entries_au AFTER UPDATE ON memory_entries BEGIN
                INSERT INTO memory_fts(memory_fts, rowid, title, aliases, error_signatures, example_queries, content, source, tags)
                VALUES ('delete', old.id, old.title, old.aliases, old.error_signatures, old.example_queries, old.content, old.source, old.tags);
                INSERT INTO memory_fts(rowid, title, aliases, error_signatures, example_queries, content, source, tags)
                VALUES (new.id, new.title, new.aliases, new.error_signatures, new.example_queries, new.content, new.source, new.tags);
            END;
            """
        )
    else:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_entries (
                id TEXT PRIMARY KEY,
                title TEXT DEFAULT '',
                content TEXT NOT NULL,
                domain TEXT DEFAULT 'general',
                entities_json TEXT DEFAULT '[]',
                weight REAL DEFAULT 1.0,
                pinned INTEGER DEFAULT 0,
                created_at REAL DEFAULT 0.0,
                updated_at REAL DEFAULT 0.0,
                success_count INTEGER DEFAULT 0,
                fail_count INTEGER DEFAULT 0,
                is_deprecated INTEGER DEFAULT 0,
                invalidated_at REAL DEFAULT NULL,
                metadata_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS memory_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_id TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                rel_type TEXT NOT NULL,
                weight REAL DEFAULT 1.0,
                valid_from REAL DEFAULT NULL,
                valid_to REAL DEFAULT NULL,
                recorded_at REAL DEFAULT 0.0,
                invalidated_at REAL DEFAULT NULL,
                scope_domain TEXT DEFAULT 'general',
                is_derived INTEGER DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_memory_edges_src ON memory_edges(src_id);
            CREATE INDEX IF NOT EXISTS idx_memory_edges_dst ON memory_edges(dst_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS memory_entries_fts USING fts5(
                id UNINDEXED,
                title,
                content,
                tokenize='porter unicode61'
            );
            """
        )
    conn.commit()


def _detect_schema_variant(conn: sqlite3.Connection) -> str:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(memory_entries)").fetchall()}
    if "slug" in cols:
        return "vps_mega_dag"
    return "canonical"


def _parse_entities_mega(row: sqlite3.Row) -> list[str]:
    ents: list[str] = []
    seen: set[str] = set()
    for col in ("slug", "aliases", "tags", "error_signatures"):
        val = str(row[col] or "").strip() if col in row.keys() else ""
        if not val:
            continue
        for part in val.replace(";", ",").replace("|", ",").split(","):
            tok = part.strip()
            if len(tok) >= 2 and tok.lower() not in seen:
                seen.add(tok.lower())
                ents.append(tok)
    return ents[:20]


class CRAGMemoryRerankAdapter:
    """Drop-in retrieval + MiniGAT-Rerank adapter over SQLite CRAGMemoryStore / VPS Mega-DAG."""

    def __init__(
        self,
        db_path_or_conn: Path | str | sqlite3.Connection,
        engine: OnnxMiniGATReranker,
        seed_limit: int = 12,
        expand_hops: int = 2,
        max_subgraph_nodes: int = 32,
        recency_half_life_days: float = 120.0,
        read_only: bool = False,
    ) -> None:
        self.read_only = read_only
        if isinstance(db_path_or_conn, sqlite3.Connection):
            self.conn = db_path_or_conn
            self._owns_conn = False
        else:
            p = Path(db_path_or_conn)
            if read_only:
                self.conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                self.conn = sqlite3.connect(str(p))
                self.conn.execute("PRAGMA journal_mode=WAL;")
                self.conn.execute("PRAGMA busy_timeout=5000;")
            self._owns_conn = True

        self.conn.row_factory = sqlite3.Row
        self.engine = engine
        self.seed_limit = seed_limit
        self.expand_hops = expand_hops
        self.max_subgraph_nodes = max_subgraph_nodes
        self.recency_half_life_days = recency_half_life_days
        self.schema_variant = _detect_schema_variant(self.conn)

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()

    def _fetch_seed_ids(self, query: str) -> list[str]:
        tokens = tokenize(query)[:14]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens)

        if self.schema_variant == "vps_mega_dag":
            try:
                rows = self.conn.execute(
                    """
                    SELECT m.slug AS node_key
                    FROM memory_fts f
                    JOIN memory_entries m ON m.id = f.rowid
                    WHERE memory_fts MATCH ?
                    ORDER BY bm25(memory_fts)
                    LIMIT ?
                    """,
                    (fts_query, self.seed_limit),
                ).fetchall()
                return [str(r["node_key"]) for r in rows]
            except sqlite3.OperationalError:
                like_pat = f"%{tokens[0]}%"
                rows = self.conn.execute(
                    "SELECT slug AS node_key FROM memory_entries WHERE content LIKE ? OR title LIKE ? OR slug LIKE ? LIMIT ?",
                    (like_pat, like_pat, like_pat, self.seed_limit),
                ).fetchall()
                return [str(r["node_key"]) for r in rows]

        try:
            rows = self.conn.execute(
                "SELECT id AS node_key FROM memory_entries_fts WHERE memory_entries_fts MATCH ? ORDER BY bm25(memory_entries_fts) LIMIT ?",
                (fts_query, self.seed_limit),
            ).fetchall()
            return [str(r["node_key"]) for r in rows]
        except sqlite3.OperationalError:
            like_pat = f"%{tokens[0]}%"
            rows = self.conn.execute(
                "SELECT id AS node_key FROM memory_entries WHERE content LIKE ? OR title LIKE ? LIMIT ?",
                (like_pat, like_pat, self.seed_limit),
            ).fetchall()
            return [str(r["node_key"]) for r in rows]

    def _expand_neighbors(self, seed_ids: list[str]) -> list[str]:
        src_col, dst_col = (
            ("src_slug", "dst_slug") if self.schema_variant == "vps_mega_dag" else ("src_id", "dst_id")
        )
        selected_ids: list[str] = []
        seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque()

        for sid in seed_ids:
            if sid not in seen:
                seen.add(sid)
                selected_ids.append(sid)
                queue.append((sid, 0))

        while queue and len(selected_ids) < self.max_subgraph_nodes:
            curr_id, depth = queue.popleft()
            if depth >= self.expand_hops:
                continue
            nb_rows = self.conn.execute(
                f"SELECT {src_col} AS s, {dst_col} AS d FROM memory_edges WHERE {src_col} = ? OR {dst_col} = ?",
                (curr_id, curr_id),
            ).fetchall()
            for r in nb_rows:
                for cand in (str(r["s"]), str(r["d"])):
                    if cand not in seen:
                        seen.add(cand)
                        selected_ids.append(cand)
                        queue.append((cand, depth + 1))
                        if len(selected_ids) >= self.max_subgraph_nodes:
                            break
                if len(selected_ids) >= self.max_subgraph_nodes:
                    break
        return selected_ids

    def _load_subgraph_records(
        self,
        selected_ids: list[str],
        query_domain: str,
        now_ts: float,
    ) -> tuple[list[NodeRecord], list[EdgeRecord]]:
        placeholders = ",".join("?" for _ in selected_ids)
        q_dom_low = query_domain.strip().lower()

        if self.schema_variant == "vps_mega_dag":
            entry_rows = self.conn.execute(
                f"SELECT * FROM memory_entries WHERE slug IN ({placeholders})",
                selected_ids,
            ).fetchall()
            nodes: list[NodeRecord] = []
            valid_slugs: set[str] = set()
            for row in entry_rows:
                slug = str(row["slug"])
                valid_slugs.add(slug)
                succ = int(row["success_count"] or 0)
                fail = int(row["fail_count"] or 0)
                total = succ + fail
                succ_rate = (succ + 1.0) / (total + 2.0)
                fail_rate = fail / max(1, total)

                ts = float(row["last_verified_at"] or row["created_at"] or 0.0)
                recency = 1.0
                if ts > 0.0 and now_ts > ts:
                    age_days = (now_ts - ts) / 86_400.0
                    recency = float(math.exp(-age_days / self.recency_half_life_days))

                status = str(row["status"] or "active").lower()
                is_dep = (status != "active") or (row["merged_into"] is not None)
                extra_text = " ".join(
                    str(row[c] or "").strip()
                    for c in ("aliases", "error_signatures", "tags")
                    if c in row.keys() and str(row[c] or "").strip()
                )
                content = str(row["content"])
                full_text = f"{content}\n{extra_text}".strip() if extra_text else content

                nodes.append(
                    NodeRecord(
                        node_id=slug,
                        title=str(row["title"] or slug),
                        text=full_text,
                        domain=str(row["domain"] or "general"),
                        entities=_parse_entities_mega(row),
                        node_weight=float(row["weight"] or 1.0),
                        pinned=bool(row["pinned"]),
                        timestamp=ts,
                        recency_decay=recency,
                        success_rate=succ_rate,
                        fail_rate=fail_rate,
                        is_deprecated=is_dep,
                        metadata={"status": status, "source": str(row["source"] or ""), "tier": str(row["tier"] or "")},
                    )
                )

            edge_rows = self.conn.execute(
                f"SELECT * FROM memory_edges WHERE src_slug IN ({placeholders}) AND dst_slug IN ({placeholders})",
                selected_ids + selected_ids,
            ).fetchall()
            edges: list[EdgeRecord] = []
            for row in edge_rows:
                src = str(row["src_slug"])
                dst = str(row["dst_slug"])
                if src not in valid_slugs or dst not in valid_slugs:
                    continue
                v_from = row["valid_from"]
                v_to = row["valid_to"]
                e_status = str(row["status"] or "active").lower()
                is_valid = e_status == "active"
                if v_from is not None and float(v_from) > 0.0 and now_ts < float(v_from):
                    is_valid = False
                if v_to is not None and now_ts > float(v_to):
                    is_valid = False

                scope = str(row["scope"] or "global").strip().lower()
                scope_ok = q_dom_low in ("", "general") or scope in ("", "global", "general") or scope == q_dom_low
                edges.append(
                    EdgeRecord(
                        src=src,
                        dst=dst,
                        rel_type=str(row["rel"]),
                        edge_weight=float(row["weight"] or 1.0),
                        is_temporally_valid=is_valid,
                        scope_match=scope_ok,
                        is_derived=bool(row["derived"]),
                        valid_from=float(v_from) if v_from is not None else None,
                        valid_to=float(v_to) if v_to is not None else None,
                    )
                )
            return nodes, edges

        # Canonical schema path
        entry_rows = self.conn.execute(
            f"SELECT * FROM memory_entries WHERE id IN ({placeholders})",
            selected_ids,
        ).fetchall()
        nodes = []
        for row in entry_rows:
            succ = int(row["success_count"] or 0)
            fail = int(row["fail_count"] or 0)
            total = succ + fail
            succ_rate = (succ + 1.0) / (total + 2.0)
            fail_rate = fail / max(1, total)

            ts = float(row["updated_at"] or row["created_at"] or 0.0)
            recency = 1.0
            if ts > 0.0 and now_ts > ts:
                age_days = (now_ts - ts) / 86_400.0
                recency = float(math.exp(-age_days / self.recency_half_life_days))

            invalidated_at = row["invalidated_at"]
            is_dep = bool(row["is_deprecated"]) or (
                invalidated_at is not None and float(invalidated_at) <= now_ts
            )
            try:
                ents = json.loads(row["entities_json"] or "[]")
            except json.JSONDecodeError:
                ents = []

            nodes.append(
                NodeRecord(
                    node_id=str(row["id"]),
                    title=str(row["title"] or ""),
                    text=str(row["content"]),
                    domain=str(row["domain"] or "general"),
                    entities=list(ents),
                    node_weight=float(row["weight"] or 1.0),
                    pinned=bool(row["pinned"]),
                    timestamp=ts,
                    recency_decay=recency,
                    success_rate=succ_rate,
                    fail_rate=fail_rate,
                    is_deprecated=is_dep,
                )
            )

        edge_rows = self.conn.execute(
            f"SELECT * FROM memory_edges WHERE src_id IN ({placeholders}) AND dst_id IN ({placeholders})",
            selected_ids + selected_ids,
        ).fetchall()
        edges = []
        for row in edge_rows:
            v_from = row["valid_from"]
            v_to = row["valid_to"]
            inv_at = row["invalidated_at"]
            is_valid = True
            if v_from is not None and now_ts < float(v_from):
                is_valid = False
            if v_to is not None and now_ts > float(v_to):
                is_valid = False
            if inv_at is not None and float(inv_at) <= now_ts:
                is_valid = False
            scope_dom = str(row["scope_domain"] or "general").strip().lower()
            scope_ok = q_dom_low in ("", "general") or scope_dom in ("", "general") or scope_dom == q_dom_low
            edges.append(
                EdgeRecord(
                    src=str(row["src_id"]),
                    dst=str(row["dst_id"]),
                    rel_type=str(row["rel_type"]),
                    edge_weight=float(row["weight"] or 1.0),
                    is_temporally_valid=is_valid,
                    scope_match=scope_ok,
                    is_derived=bool(row["is_derived"]),
                    valid_from=float(v_from) if v_from is not None else None,
                    valid_to=float(v_to) if v_to is not None else None,
                )
            )
        return nodes, edges

    def retrieve_and_rerank(
        self,
        query: str,
        top_k: int = 5,
        query_domain: str = "general",
        query_entities: list[str] | None = None,
        as_of_ts: float | None = None,
    ) -> dict[str, Any]:
        """Extract 2-hop candidate subgraph from SQLite and rerank via pure-CPU ONNX Mini-GATv2."""
        t0 = time.perf_counter()
        now_ts = float(as_of_ts if as_of_ts is not None else time.time())
        seed_ids = self._fetch_seed_ids(query)
        if not seed_ids:
            return {
                "ranked_nodes": [],
                "abstain": True,
                "abstain_prob": 1.0,
                "confidence": 0.0,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "subgraph_stats": {"seeds": 0, "nodes": 0, "edges": 0},
            }

        selected_ids = self._expand_neighbors(seed_ids)
        nodes, edges = self._load_subgraph_records(selected_ids, query_domain=query_domain, now_ts=now_ts)
        if not nodes:
            return {
                "ranked_nodes": [],
                "abstain": True,
                "abstain_prob": 1.0,
                "confidence": 0.0,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "subgraph_stats": {"seeds": len(seed_ids), "nodes": 0, "edges": 0},
            }

        out = rerank(
            query=query,
            nodes=nodes,
            edges=edges,
            engine=self.engine,
            top_k=top_k,
            query_domain=query_domain,
            query_entities=query_entities,
            query_timestamp=now_ts,
        )
        out["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        out["subgraph_stats"] = {"seeds": len(seed_ids), "nodes": len(nodes), "edges": len(edges)}
        return out


def compute_content_hash(slug: str, content: str) -> str:
    return hashlib.sha256(f"{slug}\n{content}".encode("utf-8")).hexdigest()[:32]
