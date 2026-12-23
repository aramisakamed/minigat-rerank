"""Noisy Graph Stress Test generator for anti-criticism benchmarking.

Applies realistic production degradation to holdout subgraphs without altering ground truth:
  1. Drops 20% of graph edges randomly (simulating incomplete lineage/AST/CVE extraction).
  2. Injects 10% spurious `co_ocorre` noise edges (simulating heuristic graph construction noise).
  3. Paraphrases queries by replacing explicit domain keywords with abstract phrasing to
     reduce lexical overlap and test true multi-hop + structural robustness.
"""

from __future__ import annotations

import copy
import random
import re

from minigat_rerank.schema import EdgeRecord, SubgraphSample

_PARAPHRASE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bhardening countermeasure\b", re.I), "protective adjustment"),
    (re.compile(r"\boperational runbook\b", re.I), "response procedure"),
    (re.compile(r"\bsecurity remediation guidance\b", re.I), "recommended defensive setting"),
    (re.compile(r"\bmitigation patch\b", re.I), "corrective update"),
    (re.compile(r"\bgovernance or cost mandate\b", re.I), "operational constraint"),
    (re.compile(r"\bwarehouse policy\b", re.I), "storage guardrail"),
    (re.compile(r"\brow-level security policy\b", re.I), "record visibility rule"),
    (re.compile(r"\bverified patch and regression harness\b", re.I), "validated fix and check suite"),
    (re.compile(r"\bvalidated code patch\b", re.I), "approved source revision"),
    (re.compile(r"\bimplementation pattern\b", re.I), "coding approach"),
    (re.compile(r"\bservice inventory entry\b", re.I), "deployed component record"),
    (re.compile(r"\bwarehouse table\b", re.I), "analytical dataset"),
    (re.compile(r"\bproduction crash signature\b", re.I), "runtime fault trace"),
    (re.compile(r"\badvisory\b", re.I), "bulletin"),
    (re.compile(r"\bmitigates\b", re.I), "neutralizes"),
    (re.compile(r"\bresolves\b", re.I), "addresses"),
    (re.compile(r"\bfixes\b", re.I), "eliminates"),
    (re.compile(r"\bcurrently valid\b", re.I), "presently active"),
    (re.compile(r"\bactive\b", re.I), "in-force"),
    (re.compile(r"\bapproved\b", re.I), "endorsed"),
)


def paraphrase_query_reduce_overlap(query: str) -> str:
    out = query
    for pat, repl in _PARAPHRASE_MAP:
        out = pat.sub(repl, out)
    return out


def build_noisy_graph_stress_set(
    samples: list[SubgraphSample],
    edge_drop_rate: float = 0.20,
    noise_edge_ratio: float = 0.10,
    paraphrase_queries: bool = True,
    seed: int = 2026,
) -> list[SubgraphSample]:
    """Produce a deterministic stressed copy of holdout samples (20% edge drop + paraphrasing)."""
    rng = random.Random(seed)
    stressed: list[SubgraphSample] = []

    for s in samples:
        ns = copy.deepcopy(s)
        ns.sample_id = f"{s.sample_id}_noisy"

        if paraphrase_queries:
            ns.query = paraphrase_query_reduce_overlap(ns.query)

        # Drop 20% of edges uniformly at random
        kept_edges = [e for e in ns.edges if rng.random() >= edge_drop_rate]

        # Add ~10% random spurious co_ocorre noise edges
        n_nodes = len(ns.nodes)
        n_noise = max(1, round(len(ns.edges) * noise_edge_ratio)) if n_nodes >= 2 else 0
        existing_pairs = {(e.src, e.dst) for e in kept_edges}
        for _ in range(n_noise):
            u_idx = rng.randrange(n_nodes)
            v_idx = rng.randrange(n_nodes)
            if u_idx == v_idx:
                continue
            u_id = ns.nodes[u_idx].node_id
            v_id = ns.nodes[v_idx].node_id
            if (u_id, v_id) not in existing_pairs:
                existing_pairs.add((u_id, v_id))
                kept_edges.append(
                    EdgeRecord(
                        src=u_id,
                        dst=v_id,
                        rel_type="co_ocorre",
                        edge_weight=0.5,
                        is_temporally_valid=True,
                        scope_match=True,
                        is_derived=True,
                    )
                )

        ns.edges = kept_edges
        ns.metadata = {
            **ns.metadata,
            "stress_edge_drop_rate": edge_drop_rate,
            "stress_noise_edge_ratio": noise_edge_ratio,
            "stress_paraphrased": paraphrase_queries,
        }
        stressed.append(ns)

    return stressed
