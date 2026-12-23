"""Base reranker contract, BM25 baseline, and SQLite FTS5 subgraph retriever."""

from __future__ import annotations

import math
import sqlite3
import time
from abc import ABC, abstractmethod
from collections import deque

import numpy as np

from minigat_rerank.features import build_subgraph_tensors, tokenize
from minigat_rerank.schema import EdgeRecord, NodeRecord, RankedNode, RerankResult, SubgraphSample


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BaseReranker(ABC):
    """Unified interface for all baselines and Mini-GATv2 models."""

    name: str = "base"

    def __init__(self, abstain_threshold: float = 0.5) -> None:
        self.abstain_threshold = abstain_threshold

    @abstractmethod
    def score_nodes(self, sample: SubgraphSample) -> tuple[dict[str, float], float]:
        """Return (node_id -> score, abstain_prob in [0, 1])."""

    def rerank(self, sample: SubgraphSample) -> RerankResult:
        t0 = time.perf_counter()
        raw_scores, abstain_prob = self.score_nodes(sample)
        ranked = sorted(raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ranked_nodes = [
            RankedNode(node_id=nid, score=float(score), rank=idx + 1)
            for idx, (nid, score) in enumerate(ranked)
        ]
        abstain = bool(abstain_prob > self.abstain_threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RerankResult(
            sample_id=sample.sample_id,
            ranked_nodes=[] if abstain else ranked_nodes,
            abstain=abstain,
            abstain_prob=float(abstain_prob),
            confidence=float(1.0 - abstain_prob),
            latency_ms=latency_ms,
            raw_scores=raw_scores,
        )

    def calibrate_abstain_threshold(
        self,
        val_samples: list[SubgraphSample],
        target_fpir: float = 0.05,
    ) -> float:
        """Calibrate `abstain_threshold` strictly on validation split.

        Picks the threshold that maximizes answerable recall (1 - false abstain rate)
        subject to validation FPIR <= target_fpir (or minimizes FPIR if unachievable).
        """
        unans_probs: list[float] = []
        ans_probs: list[float] = []
        for sample in val_samples:
            _, p_abs = self.score_nodes(sample)
            if sample.is_answerable:
                ans_probs.append(float(p_abs))
            else:
                unans_probs.append(float(p_abs))

        if not unans_probs or not ans_probs:
            return self.abstain_threshold

        candidates = sorted(set(unans_probs + ans_probs + [0.0, 0.5, 1.0]))
        best_thr = self.abstain_threshold
        best_key = (-1.0, -1.0)  # (meets_fpir, ans_kept_rate - 2.5 * fpir)

        for thr in candidates:
            # Abstains when prob > thr; false positive injection when prob <= thr on unanswerable
            fpir = sum(1 for p in unans_probs if p <= thr) / len(unans_probs)
            ans_kept = sum(1 for p in ans_probs if p <= thr) / len(ans_probs)
            meets = 1.0 if fpir <= target_fpir else 0.0
            utility = ans_kept - 2.5 * fpir
            key = (meets, utility)
            if key > best_key:
                best_key = key
                best_thr = thr

        self.abstain_threshold = float(best_thr)
        return self.abstain_threshold


class BM25Baseline(BaseReranker):
    """Baseline 1: pure lexical BM25 over subgraph nodes."""

    name = "bm25"

    def __init__(self, abstain_threshold: float = 0.55) -> None:
        super().__init__(abstain_threshold=abstain_threshold)

    def score_nodes(self, sample: SubgraphSample) -> tuple[dict[str, float], float]:
        tensors = build_subgraph_tensors(sample, text_scores=None, pad_to_max=False)
        scores: dict[str, float] = {}
        max_bm25 = 0.0
        for i, nid in enumerate(tensors.node_ids):
            bm25_n = float(tensors.bm25_norm[i])
            ent_ov = float(tensors.node_features[i, 2])
            s = bm25_n + 0.05 * ent_ov
            scores[nid] = s
            if s > max_bm25:
                max_bm25 = s
        # Higher top lexical score -> lower abstain probability
        abstain_prob = float(np.clip(1.0 - max_bm25, 0.0, 1.0))
        return scores, abstain_prob


class FTS5SubgraphStore:
    """In-memory or file-backed SQLite FTS5 store for candidate subgraph extraction."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
                node_id UNINDEXED,
                title,
                text,
                tokenize='porter unicode61'
            )
            """
        )
        self.nodes: dict[str, NodeRecord] = {}
        self.edges: list[EdgeRecord] = []
        self.adj: dict[str, list[str]] = {}

    def ingest(self, nodes: list[NodeRecord], edges: list[EdgeRecord]) -> None:
        cur = self.conn.cursor()
        for node in nodes:
            self.nodes[node.node_id] = node
            cur.execute(
                "INSERT INTO nodes_fts(node_id, title, text) VALUES (?, ?, ?)",
                (node.node_id, node.title, node.text),
            )
        self.edges.extend(edges)
        for edge in edges:
            self.adj.setdefault(edge.src, []).append(edge.dst)
            self.adj.setdefault(edge.dst, []).append(edge.src)
        self.conn.commit()

    def retrieve_subgraph(
        self,
        query: str,
        top_k_seeds: int = 8,
        hops: int = 2,
        max_nodes: int = 32,
    ) -> tuple[list[NodeRecord], list[EdgeRecord]]:
        tokens = tokenize(query)[:12]
        seed_ids: list[str] = []
        if tokens:
            fts_query = " OR ".join(f'"{t.replace(chr(34), "")}"' for t in tokens)
            try:
                rows = self.conn.execute(
                    "SELECT node_id FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY bm25(nodes_fts) LIMIT ?",
                    (fts_query, top_k_seeds),
                ).fetchall()
                seed_ids = [r[0] for r in rows]
            except sqlite3.OperationalError:
                seed_ids = []

        selected: list[str] = []
        seen: set[str] = set()
        queue: deque[tuple[str, int]] = deque()
        for sid in seed_ids:
            if sid in self.nodes and sid not in seen:
                seen.add(sid)
                selected.append(sid)
                queue.append((sid, 0))

        while queue and len(selected) < max_nodes:
            curr, depth = queue.popleft()
            if depth >= hops:
                continue
            for nb in self.adj.get(curr, []):
                if nb in self.nodes and nb not in seen:
                    seen.add(nb)
                    selected.append(nb)
                    queue.append((nb, depth + 1))
                    if len(selected) >= max_nodes:
                        break

        sub_nodes = [self.nodes[nid] for nid in selected]
        sub_edges = [e for e in self.edges if e.src in seen and e.dst in seen]
        return sub_nodes, sub_edges

    def close(self) -> None:
        self.conn.close()
