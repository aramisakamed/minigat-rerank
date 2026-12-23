"""Unit tests for Recall@3, MRR@5, NDCG@5, FPIR, and Deprecated@3 metrics."""

from __future__ import annotations

import math

from minigat_rerank.eval.metrics import (
    deprecated_leak_at_k,
    evaluate_predictions,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from minigat_rerank.schema import (
    SLICE_TEMPORAL_CONTRADICTION,
    SLICE_UNANSWERABLE,
    NodeRecord,
    RankedNode,
    RerankResult,
    SubgraphSample,
)


def test_ranking_metric_primitives() -> None:
    assert recall_at_k(["a", "b", "c", "d"], ["b", "d"], k=3) == 0.5
    assert mrr_at_k(["x", "b", "c"], ["b", "c"], k=5) == 0.5
    # Ideal DCG for 1 gold is 1.0; gold at rank 2 gives 1 / log2(3)
    assert math.isclose(ndcg_at_k(["x", "g", "y"], ["g"], k=5), 1.0 / math.log2(3.0), rel_tol=1e-6)
    assert deprecated_leak_at_k(["old", "new"], ["old"], k=3) == 1.0
    assert deprecated_leak_at_k(["new", "ok1", "ok2", "old"], ["old"], k=3) == 0.0


def test_abstaining_on_answerable_penalizes_recall_and_unanswerable_tracks_fpir() -> None:
    s_ans = SubgraphSample(
        sample_id="s_ans",
        source="cybersec",
        graph_id="g1",
        domain="cybersec",
        slice_type=SLICE_TEMPORAL_CONTRADICTION,
        query="q1",
        query_entities=[],
        query_domain="cybersec",
        query_timestamp=0.0,
        nodes=[NodeRecord("n_new", "new"), NodeRecord("n_old", "old", is_deprecated=True)],
        edges=[],
        gold_node_ids=["n_new"],
        is_answerable=True,
        deprecated_or_contradicted_ids=["n_old"],
    )
    s_unans = SubgraphSample(
        sample_id="s_unans",
        source="cybersec",
        graph_id="g2",
        domain="cybersec",
        slice_type=SLICE_UNANSWERABLE,
        query="q2",
        query_entities=[],
        query_domain="clinical",
        query_timestamp=0.0,
        nodes=[NodeRecord("n1", "sql")],
        edges=[],
        gold_node_ids=[],
        is_answerable=False,
    )

    # Abstain falsely on answerable, and inject falsely on unanswerable
    r_ans = RerankResult("s_ans", ranked_nodes=[], abstain=True, abstain_prob=0.9, confidence=0.1)
    r_unans = RerankResult(
        "s_unans",
        ranked_nodes=[RankedNode("n1", 0.8, 1)],
        abstain=False,
        abstain_prob=0.2,
        confidence=0.8,
    )

    rep = evaluate_predictions("dummy", [s_ans, s_unans], [r_ans, r_unans], abstain_threshold=0.5)
    assert rep.slices[SLICE_TEMPORAL_CONTRADICTION].recall_at_3 == 0.0
    assert rep.slices[SLICE_TEMPORAL_CONTRADICTION].false_abstain_rate == 1.0
    assert rep.slices[SLICE_UNANSWERABLE].fpir == 1.0
