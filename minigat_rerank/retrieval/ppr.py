"""Baseline 2: BM25 + 4-Head Deterministic Personalized PageRank (PPR).

Four domain-agnostic deterministic heads over the candidate subgraph:
  Head 1 (Contextual / Co-occurrence): lexical seeds + structural context edges.
  Head 2 (Causal / Remediation): forward propagation along causa -> mitiga -> corrige.
  Head 3 (Dependency / Lineage): propagation along depende_de / requer / exige_ferramenta / produz / entra.
  Head 4 (Temporal / Contradiction Suppression): penalty propagation along substitui & contradiz + deprecated flags.
"""

from __future__ import annotations

import numpy as np

from minigat_rerank.features import build_subgraph_tensors
from minigat_rerank.retrieval.bm25 import BaseReranker
from minigat_rerank.schema import SubgraphSample

HEAD_EDGE_WEIGHTS: tuple[dict[str, tuple[float, float]], ...] = (
    # Head 1: structural / temporal context (forward_w, backward_w)
    {
        "co_ocorre": (1.0, 1.0),
        "precede": (0.8, 0.4),
        "entra": (0.7, 0.7),
        "produz": (0.7, 0.7),
        "causa": (0.4, 0.3),
        "depende_de": (0.4, 0.4),
    },
    # Head 2: causal -> remediation chain
    {
        "causa": (1.4, 0.3),
        "mitiga": (1.6, 0.2),
        "corrige": (1.6, 0.2),
        "precede": (0.5, 0.1),
    },
    # Head 3: lineage / dependency / tooling
    {
        "depende_de": (1.3, 0.6),
        "requer": (1.3, 0.5),
        "exige_ferramenta": (1.2, 0.3),
        "entra": (1.0, 0.8),
        "produz": (1.1, 0.7),
    },
    # Head 4: suppression (propagates suppression from newer/authoritative node to superseded/contradicted node)
    {
        "substitui": (2.0, 0.0),  # new --substitui--> old suppresses old
        "contradiz": (1.6, 0.15),  # authoritative --contradiz--> contradicted suppresses target strongly
    },
)


def _run_ppr(
    transition_col_stoch: np.ndarray,
    personalization: np.ndarray,
    alpha: float = 0.25,
    num_iters: int = 12,
) -> np.ndarray:
    """Power iteration for personalized PageRank: r = alpha * p + (1 - alpha) * M @ r."""
    p_sum = float(personalization.sum())
    if p_sum <= 1e-12:
        return np.zeros_like(personalization)
    p = personalization / p_sum
    r = p.copy()
    for _ in range(num_iters):
        r = alpha * p + (1.0 - alpha) * (transition_col_stoch @ r)
    return r


class FourHeadPPRBaseline(BaseReranker):
    """Deterministic BM25 + 4-Head PPR graph baseline (zero neural parameters)."""

    name = "bm25_4head_ppr"

    def __init__(
        self,
        abstain_threshold: float = 0.60,
        alpha: float = 0.28,
        num_iters: int = 12,
        head_weights: tuple[float, float, float, float] = (0.35, 0.40, 0.30, -0.45),
    ) -> None:
        super().__init__(abstain_threshold=abstain_threshold)
        self.alpha = alpha
        self.num_iters = num_iters
        self.head_weights = head_weights

    def score_nodes(self, sample: SubgraphSample) -> tuple[dict[str, float], float]:
        tensors = build_subgraph_tensors(sample, text_scores=None, pad_to_max=False)
        n = tensors.num_nodes
        if n == 0:
            return {}, 1.0

        id_to_idx = {nid: idx for idx, nid in enumerate(tensors.node_ids)}
        bm25_n = tensors.bm25_norm.astype(np.float64)
        ent_ov = tensors.node_features[:n, 2].astype(np.float64)
        domain_match = tensors.node_features[:n, 3].astype(np.float64)
        recency = tensors.node_features[:n, 8].astype(np.float64)
        is_deprecated = tensors.node_features[:n, 11].astype(np.float64)

        # Personalization vector driven strictly by observable lexical + entity match
        seed_mass = (bm25_n + 0.45 * ent_ov) * (0.35 + 0.65 * domain_match)
        seed_strength = float(np.max(seed_mass)) if n > 0 else 0.0

        head_scores: list[np.ndarray] = []
        for head_idx, rel_map in enumerate(HEAD_EDGE_WEIGHTS):
            adj = np.zeros((n, n), dtype=np.float64)
            for edge in sample.edges:
                u = id_to_idx.get(edge.src)
                v = id_to_idx.get(edge.dst)
                if u is None or v is None or u == v:
                    continue
                if edge.rel_type not in rel_map:
                    continue
                fwd_w, bwd_w = rel_map[edge.rel_type]
                validity = 1.0 if edge.is_temporally_valid else (0.8 if head_idx == 3 else 0.15)
                scope = 1.0 if edge.scope_match else 0.4
                w = max(0.0, float(edge.edge_weight)) * validity * scope
                if fwd_w > 0.0:
                    adj[v, u] += fwd_w * w  # flow u -> v
                if bwd_w > 0.0:
                    adj[u, v] += bwd_w * w  # flow v -> u

            # Column-normalize into Markov transition matrix
            col_sums = adj.sum(axis=0, keepdims=True)
            nonzero = col_sums > 1e-12
            trans = np.divide(adj, col_sums, out=np.zeros_like(adj), where=nonzero)

            if head_idx == 3:
                # Suppression starts from active recent nodes that supersede/contradict others
                sup_seed = np.where(
                    adj.sum(axis=0) > 0.0,
                    (1.0 - is_deprecated) * (0.5 + 0.5 * recency) * np.maximum(seed_mass, 0.35),
                    0.0,
                )
                r = np.minimum(1.5, adj @ sup_seed)
            else:
                r = _run_ppr(trans, seed_mass, alpha=self.alpha, num_iters=self.num_iters)
                r_max = float(np.max(r))
                if r_max > 1e-12:
                    r = r / r_max
            head_scores.append(r)

        w1, w2, w3, w4 = self.head_weights
        combined = (
            0.55 * bm25_n
            + 0.25 * ent_ov
            + w1 * head_scores[0]
            + w2 * head_scores[1]
            + w3 * head_scores[2]
            + w4 * np.clip(head_scores[3], 0.0, 1.5)
            - 0.40 * is_deprecated
            + 0.12 * recency
            + 0.12 * domain_match
        )
        # Scale down scores globally if lexical/domain evidence is weak
        combined = combined * (0.25 + 0.75 * min(1.0, seed_strength * 1.4))

        scores = {nid: float(combined[i]) for i, nid in enumerate(tensors.node_ids)}
        # Abstention signal blends seed strength + domain match of top node
        best_idx = int(np.argmax(combined))
        top_evidence = float(np.clip(0.75 * seed_strength + 0.25 * domain_match[best_idx], 0.0, 1.0))
        abstain_prob = float(np.clip(1.0 - top_evidence, 0.0, 1.0))
        return scores, abstain_prob
