"""Deterministic NumPy feature extractor for MiniGAT-Rerank (zero PyTorch dependency).

Guarantees exact feature parity between PyTorch training and pure ONNX CPU runtime.
"""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from minigat_rerank.schema import (
    EDGE_PRIORITY,
    EDGE_SCALAR_NAMES,
    NODE_FEATURE_NAMES,
    SELF_LOOP_REL_ID,
    SubgraphSample,
    directed_relation_id,
)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*", re.IGNORECASE)
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "com",
        "da",
        "das",
        "de",
        "do",
        "dos",
        "e",
        "em",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "na",
        "nas",
        "no",
        "nos",
        "o",
        "of",
        "on",
        "or",
        "os",
        "para",
        "por",
        "qual",
        "que",
        "se",
        "that",
        "the",
        "this",
        "to",
        "um",
        "uma",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Deterministic alphanumeric tokenizer with minimal stopword filtering."""
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    filtered = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return filtered if filtered else tokens


def compute_bm25_scores(
    query: str,
    documents: list[str],
    k1: float = 1.5,
    b: float = 0.75,
    norm_scale: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Okapi BM25 raw scores and magnitude-preserving normalized scores in [0, 1).

    Uses smooth saturation bm25 / (bm25 + norm_scale) instead of max-division so
    unanswerable queries with weak incidental overlap do not inflate to 1.0.
    """
    n_docs = len(documents)
    if n_docs == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty

    q_tokens = tokenize(query)
    if not q_tokens:
        zeros = np.zeros((n_docs,), dtype=np.float32)
        return zeros, zeros

    doc_tokens = [tokenize(doc) for doc in documents]
    doc_lens = np.array([max(1, len(toks)) for toks in doc_tokens], dtype=np.float64)
    avgdl = float(np.mean(doc_lens))

    df: Counter[str] = Counter()
    tfs: list[Counter[str]] = []
    for toks in doc_tokens:
        counts = Counter(toks)
        tfs.append(counts)
        for term in counts:
            df[term] += 1

    q_counts = Counter(q_tokens)
    raw = np.zeros((n_docs,), dtype=np.float64)
    for term, q_freq in q_counts.items():
        term_df = df.get(term, 0)
        if term_df == 0:
            continue
        # Robertson-Sparck Jones IDF with +1 floor so small subgraphs remain positive
        idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
        q_weight = 1.0 + 0.2 * max(0, q_freq - 1)
        for i, counts in enumerate(tfs):
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            raw[i] += q_weight * idf * (tf * (k1 + 1.0)) / denom

    raw_f32 = raw.astype(np.float32)
    norm_f32 = (raw / (raw + norm_scale)).astype(np.float32)
    return raw_f32, norm_f32


def compute_entity_overlap(query: str, query_entities: list[str], node_entities: list[str], node_text: str) -> float:
    """Compute bounded entity overlap in [0, 1] using observable entities and text only."""
    q_ents = {e.strip().lower() for e in query_entities if e.strip()}
    n_ents = {e.strip().lower() for e in node_entities if e.strip()}
    if q_ents and n_ents:
        inter = len(q_ents & n_ents)
        if inter > 0:
            return float(min(1.0, inter / max(1, min(len(q_ents), len(n_ents)))))

    q_lower = query.lower()
    if n_ents:
        hits = sum(1 for e in n_ents if len(e) >= 3 and e in q_lower)
        if hits > 0:
            return float(min(1.0, hits / len(n_ents)))

    n_lower = node_text.lower()
    if q_ents:
        hits = sum(1 for e in q_ents if len(e) >= 3 and e in n_lower)
        if hits > 0:
            return float(min(1.0, hits / len(q_ents)))
    return 0.0


def compute_hop_distances(
    num_nodes: int,
    seed_indices: list[int],
    undirected_adj: list[list[int]],
    max_hop: int = 4,
) -> np.ndarray:
    """Shortest-path hop distance from lexical/entity seeds (100% blind to gold labels)."""
    dists = np.full((num_nodes,), float(max_hop), dtype=np.float32)
    if not seed_indices:
        return dists / float(max_hop)

    queue: deque[int] = deque()
    for idx in seed_indices:
        dists[idx] = 0.0
        queue.append(idx)

    while queue:
        u = queue.popleft()
        next_d = dists[u] + 1.0
        if next_d >= max_hop:
            continue
        for v in undirected_adj[u]:
            if next_d < dists[v]:
                dists[v] = next_d
                queue.append(v)

    return (dists / float(max_hop)).astype(np.float32)


@dataclass
class SubgraphTensors:
    """Dense padded tensors ready for both PyTorch Mini-GATv2 and ONNX Runtime."""

    node_features: np.ndarray  # [M, 12] float32
    node_mask: np.ndarray  # [M] float32 (1.0 real node, 0.0 pad)
    adj_mask: np.ndarray  # [M, M] float32 (1.0 active edge/self-loop, 0.0 masked)
    edge_type_ids: np.ndarray  # [M, M] int64 in [0, 24]
    edge_scalars: np.ndarray  # [M, M, 4] float32
    bm25_raw: np.ndarray  # [N] float32
    bm25_norm: np.ndarray  # [N] float32
    num_nodes: int
    node_ids: list[str]


def build_subgraph_tensors(
    sample: SubgraphSample,
    text_scores: dict[str, float] | None = None,
    max_nodes: int = 64,
    pad_to_max: bool = False,
    seed_bm25_threshold: float = 0.22,
    max_seeds: int = 4,
) -> SubgraphTensors:
    """Convert a SubgraphSample into dense ONNX-compatible feature matrices.

    If `text_scores` is None (Ultra-Light BM25 + Mini-GATv2 mode), `text_score`
    falls back cleanly to `bm25_norm`.
    """
    nodes = sample.nodes[:max_nodes]
    n = len(nodes)
    m = max_nodes if pad_to_max else max(1, n)

    node_ids = [node.node_id for node in nodes]
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

    docs = [f"{node.title} {node.text}".strip() for node in nodes]
    bm25_raw, bm25_norm = compute_bm25_scores(sample.query, docs)

    entity_overlaps = np.array(
        [
            compute_entity_overlap(sample.query, sample.query_entities, node.entities, docs[i])
            for i, node in enumerate(nodes)
        ],
        dtype=np.float32,
    )

    # Identify observable seeds (strictly blind to gold labels)
    seed_candidates = [
        (i, float(bm25_norm[i]) + 0.5 * float(entity_overlaps[i]))
        for i in range(n)
        if bm25_norm[i] >= seed_bm25_threshold or entity_overlaps[i] >= 0.35
    ]
    if not seed_candidates and n > 0:
        # Allow a single best weak seed only if lexical signal > 0.05
        best_idx = int(np.argmax(bm25_norm))
        if bm25_norm[best_idx] > 0.05:
            seed_candidates = [(best_idx, float(bm25_norm[best_idx]))]

    seed_candidates.sort(key=lambda item: item[1], reverse=True)
    seed_indices = [idx for idx, _ in seed_candidates[:max_seeds]]
    seed_set = set(seed_indices)

    undirected_adj: list[list[int]] = [[] for _ in range(n)]
    for edge in sample.edges:
        u = id_to_idx.get(edge.src)
        v = id_to_idx.get(edge.dst)
        if u is None or v is None or u == v:
            continue
        undirected_adj[u].append(v)
        undirected_adj[v].append(u)

    hop_dist_norm = compute_hop_distances(n, seed_indices, undirected_adj, max_hop=4)

    node_features = np.zeros((m, len(NODE_FEATURE_NAMES)), dtype=np.float32)
    node_mask = np.zeros((m,), dtype=np.float32)

    q_domain = sample.query_domain.strip().lower()
    for i, node in enumerate(nodes):
        node_mask[i] = 1.0
        t_score = float(text_scores[node.node_id]) if (text_scores is not None and node.node_id in text_scores) else float(bm25_norm[i])
        n_domain = node.domain.strip().lower()
        if q_domain in ("", "general") or n_domain in ("", "general"):
            domain_match = 0.5
        else:
            domain_match = 1.0 if q_domain == n_domain else 0.0

        log_w = math.log1p(max(0.0, float(node.node_weight)))
        recency = float(np.clip(node.recency_decay, 0.0, 1.0))
        if sample.query_timestamp > 0.0 and node.timestamp > 0.0 and node.recency_decay == 1.0:
            age_days = max(0.0, (sample.query_timestamp - node.timestamp) / 86400.0)
            recency = float(math.exp(-age_days / 180.0))

        node_features[i] = np.array(
            [
                t_score,
                float(bm25_norm[i]),
                float(entity_overlaps[i]),
                domain_match,
                1.0 if i in seed_set else 0.0,
                float(hop_dist_norm[i]),
                float(log_w),
                1.0 if node.pinned else 0.0,
                recency,
                float(np.clip(node.success_rate, 0.0, 1.0)),
                float(np.clip(node.fail_rate, 0.0, 1.0)),
                1.0 if node.is_deprecated else 0.0,
            ],
            dtype=np.float32,
        )

    adj_mask = np.zeros((m, m), dtype=np.float32)
    edge_type_ids = np.full((m, m), SELF_LOOP_REL_ID, dtype=np.int64)
    edge_scalars = np.zeros((m, m, len(EDGE_SCALAR_NAMES)), dtype=np.float32)
    edge_best_prio = np.full((m, m), -1.0, dtype=np.float32)

    # Self-loops for real nodes (ensures non-empty softmax neighborhood in GATv2)
    for i in range(n):
        adj_mask[i, i] = 1.0
        edge_type_ids[i, i] = SELF_LOOP_REL_ID
        edge_scalars[i, i] = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    # Populate directed edges (both out: src->dst and in: dst->src with distinct IDs)
    # Convention: adj_mask[target, source] = 1.0 means target aggregates message from source.
    for edge in sample.edges:
        u = id_to_idx.get(edge.src)
        v = id_to_idx.get(edge.dst)
        if u is None or v is None or u == v:
            continue

        temporally_valid = edge.is_temporally_valid
        if sample.query_timestamp > 0.0:
            if edge.valid_from is not None and sample.query_timestamp < edge.valid_from:
                temporally_valid = False
            if edge.valid_to is not None and sample.query_timestamp > edge.valid_to:
                temporally_valid = False

        prio = float(EDGE_PRIORITY.get(edge.rel_type, 1)) + 0.01 * float(edge.edge_weight)
        scalars = np.array(
            [
                float(np.clip(edge.edge_weight, 0.0, 5.0)),
                1.0 if temporally_valid else 0.0,
                1.0 if edge.scope_match else 0.0,
                1.0 if edge.is_derived else 0.0,
            ],
            dtype=np.float32,
        )

        # Forward message: u -> v (v receives outgoing edge of type rel_type from u)
        if prio > edge_best_prio[v, u]:
            adj_mask[v, u] = 1.0
            edge_type_ids[v, u] = directed_relation_id(edge.rel_type, "out")
            edge_scalars[v, u] = scalars
            edge_best_prio[v, u] = prio

        # Reverse message: v -> u (u receives inverse edge of type rel_type from v)
        if prio > edge_best_prio[u, v]:
            adj_mask[u, v] = 1.0
            edge_type_ids[u, v] = directed_relation_id(edge.rel_type, "in")
            edge_scalars[u, v] = scalars
            edge_best_prio[u, v] = prio

    return SubgraphTensors(
        node_features=node_features,
        node_mask=node_mask,
        adj_mask=adj_mask,
        edge_type_ids=edge_type_ids,
        edge_scalars=edge_scalars,
        bm25_raw=bm25_raw,
        bm25_norm=bm25_norm,
        num_nodes=n,
        node_ids=node_ids,
    )
