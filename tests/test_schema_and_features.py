"""Unit tests for schemas, directed relation encoding, and deterministic feature extraction."""

from __future__ import annotations

import numpy as np

from minigat_rerank.features import build_subgraph_tensors, compute_bm25_scores
from minigat_rerank.schema import (
    EDGE_SCALAR_NAMES,
    NODE_FEATURE_NAMES,
    NUM_DIRECTED_RELATIONS,
    RELATION_TYPES,
    SELF_LOOP_REL_ID,
    EdgeRecord,
    NodeRecord,
    SubgraphSample,
    directed_relation_id,
)


def test_directed_relation_ids_cover_all_relations_uniquely() -> None:
    seen: set[int] = set()
    for rel in RELATION_TYPES:
        out_id = directed_relation_id(rel, "out")
        in_id = directed_relation_id(rel, "in")
        assert 0 <= out_id < 12
        assert 12 <= in_id < 24
        seen.add(out_id)
        seen.add(in_id)
    assert len(seen) == 24
    assert SELF_LOOP_REL_ID == 24
    assert NUM_DIRECTED_RELATIONS == 25


def test_bm25_preserves_zero_for_unrelated_query() -> None:
    raw, norm = compute_bm25_scores(
        "vancomycin loading dose septic aki",
        [
            "CVE-2026-10001 affects libtls package heap parser",
            "PostgreSQL row level security policy composite index",
        ],
    )
    assert np.allclose(raw, 0.0)
    assert np.allclose(norm, 0.0)


def test_subgraph_tensors_shape_and_directed_edges() -> None:
    nodes = [
        NodeRecord(node_id="n0", title="CVE-1", text="Vulnerability in libfoo", domain="cybersec", entities=["libfoo"]),
        NodeRecord(node_id="n1", title="Patch V2", text="Upgrade runtime guard", domain="cybersec", entities=["guard"], is_deprecated=False),
        NodeRecord(node_id="n2", title="Patch V1", text="Legacy disable check", domain="cybersec", entities=["legacy"], is_deprecated=True),
    ]
    edges = [
        EdgeRecord(src="n0", dst="n1", rel_type="mitiga", edge_weight=1.5),
        EdgeRecord(src="n1", dst="n2", rel_type="substitui", edge_weight=1.8),
    ]
    sample = SubgraphSample(
        sample_id="s1",
        source="cybersec",
        graph_id="g1",
        domain="cybersec",
        slice_type="multi_hop",
        query="How to fix vulnerability in libfoo?",
        query_entities=["libfoo"],
        query_domain="cybersec",
        query_timestamp=1_760_000_000.0,
        nodes=nodes,
        edges=edges,
        gold_node_ids=["n1"],
        is_answerable=True,
    )

    tensors = build_subgraph_tensors(sample, max_nodes=16, pad_to_max=True)
    assert tensors.node_features.shape == (16, len(NODE_FEATURE_NAMES))
    assert tensors.adj_mask.shape == (16, 16)
    assert tensors.edge_type_ids.shape == (16, 16)
    assert tensors.edge_scalars.shape == (16, 16, len(EDGE_SCALAR_NAMES))
    assert tensors.num_nodes == 3

    # Self-loops active on real nodes, masked on padded nodes
    assert tensors.adj_mask[0, 0] == 1.0
    assert tensors.adj_mask[3, 3] == 0.0
    assert tensors.edge_type_ids[0, 0] == SELF_LOOP_REL_ID

    # n1 --substitui--> n2 means n2 receives outgoing substitui from n1, and n1 receives inverse substitui from n2
    assert tensors.edge_type_ids[2, 1] == directed_relation_id("substitui", "out")
    assert tensors.edge_type_ids[1, 2] == directed_relation_id("substitui", "in")
    # Deprecated flag at feature index 11
    assert tensors.node_features[2, 11] == 1.0
    assert tensors.node_features[1, 11] == 0.0
