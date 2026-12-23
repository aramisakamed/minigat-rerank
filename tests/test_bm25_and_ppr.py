"""Unit tests for BM25, FTS5 subgraph extraction, and 4-Head PPR baseline."""

from __future__ import annotations

from minigat_rerank.data.synthetic_gen import generate_synthetic_suite
from minigat_rerank.retrieval.bm25 import BM25Baseline, FTS5SubgraphStore
from minigat_rerank.retrieval.ppr import FourHeadPPRBaseline
from minigat_rerank.schema import SLICE_MULTI_HOP, SLICE_TEMPORAL_CONTRADICTION, SLICE_UNANSWERABLE


def test_fts5_store_retrieves_multi_hop_neighborhood() -> None:
    samples = generate_synthetic_suite(num_graphs_per_domain=2, queries_per_graph=10, seed=7)
    mh_sample = next(s for s in samples if s.slice_type == SLICE_MULTI_HOP)

    store = FTS5SubgraphStore()
    store.ingest(mh_sample.nodes, mh_sample.edges)
    sub_nodes, sub_edges = store.retrieve_subgraph(mh_sample.query, top_k_seeds=5, hops=2, max_nodes=32)
    store.close()

    assert len(sub_nodes) >= 3
    assert len(sub_edges) >= 2


def test_ppr_prefers_active_node_over_deprecated_superseded_node() -> None:
    samples = generate_synthetic_suite(num_graphs_per_domain=4, queries_per_graph=10, seed=11)
    temp_samples = [s for s in samples if s.slice_type == SLICE_TEMPORAL_CONTRADICTION]
    ppr = FourHeadPPRBaseline(abstain_threshold=0.99)

    wins = 0
    for s in temp_samples:
        scores, _ = ppr.score_nodes(s)
        gold_id = s.gold_node_ids[0]
        dep_ids = s.deprecated_or_contradicted_ids
        if all(scores[gold_id] > scores[d] for d in dep_ids):
            wins += 1
    assert wins / len(temp_samples) >= 0.85


def test_bm25_and_ppr_assign_higher_abstain_prob_on_cross_domain_unanswerable() -> None:
    samples = generate_synthetic_suite(num_graphs_per_domain=4, queries_per_graph=10, seed=19)
    ans = [s for s in samples if s.is_answerable]
    unans = [s for s in samples if s.slice_type == SLICE_UNANSWERABLE]

    for model in (BM25Baseline(), FourHeadPPRBaseline()):
        mean_ans = sum(model.score_nodes(s)[1] for s in ans) / len(ans)
        mean_unans = sum(model.score_nodes(s)[1] for s in unans) / len(unans)
        assert mean_unans > mean_ans + 0.15
