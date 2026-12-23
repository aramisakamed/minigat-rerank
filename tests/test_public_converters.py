"""Unit tests for public benchmark converters (HotpotQA, MuSiQue, MultiHop-RAG) and blind-graph invariance."""

from __future__ import annotations

from minigat_rerank.data.public_benchmarks import (
    convert_hotpotqa_rows,
    convert_multihop_rag_rows,
    convert_musique_rows,
)
from minigat_rerank.schema import SLICE_MULTI_HOP, SLICE_TEMPORAL_CONTRADICTION, SLICE_UNANSWERABLE


def test_hotpotqa_graph_edges_are_strictly_blind_to_supporting_facts() -> None:
    base_row = {
        "id": "hp_test_1",
        "question": "Which river flows near the city where Studio Alpha is headquartered?",
        "context": {
            "title": ["Studio Alpha", "Verona City", "Adige River", "Unrelated Topic"],
            "sentences": [
                ["Studio Alpha is an independent animation house founded in Verona City."],
                ["Verona City sits along the bends of the Adige River in northern Italy."],
                ["The Adige River is the second-longest river in Italy."],
                ["Bicycles have two wheels and pedals."],
            ],
        },
        "supporting_facts": {"title": ["Studio Alpha", "Verona City"]},
    }
    flipped_row = {
        **base_row,
        "supporting_facts": {"title": ["Unrelated Topic"]},
    }

    s1 = convert_hotpotqa_rows([base_row], "test", max_samples=5)[0]
    s2 = convert_hotpotqa_rows([flipped_row], "test", max_samples=5)[0]

    # Graph topology MUST be 100% identical regardless of supporting_facts!
    edges1 = sorted((e.src, e.dst, e.rel_type) for e in s1.edges)
    edges2 = sorted((e.src, e.dst, e.rel_type) for e in s2.edges)
    assert edges1 == edges2
    assert len(edges1) >= 2
    assert s1.slice_type == SLICE_MULTI_HOP


def test_musique_handles_answerable_and_unanswerable() -> None:
    rows = [
        {
            "id": "mq_1",
            "question": "Who founded the lab that built Satellite X?",
            "answerable": True,
            "paragraphs": [
                {"title": "Satellite X", "paragraph_text": "Satellite X was built by Orbital Lab.", "is_supporting": True},
                {"title": "Orbital Lab", "paragraph_text": "Orbital Lab was founded by Elena Vance.", "is_supporting": True},
                {"title": "Noise", "paragraph_text": "Cooking recipes use salt.", "is_supporting": False},
            ],
        },
        {
            "id": "mq_2",
            "question": "What medal did Quantum X win in 1920?",
            "answerable": False,
            "paragraphs": [
                {"title": "Noise A", "paragraph_text": "Nothing relevant here.", "is_supporting": False},
            ],
        },
    ]
    out = convert_musique_rows(rows, "test", max_samples=10, unanswerable_cap_ratio=0.5)
    assert len(out) == 2
    assert out[0].is_answerable is True and out[0].slice_type == SLICE_MULTI_HOP
    assert out[1].is_answerable is False and out[1].slice_type == SLICE_UNANSWERABLE


def test_multihop_rag_creates_temporal_edges_and_null_queries() -> None:
    corpus = [
        {
            "url": "https://news.example/1",
            "title": "Acme Corp Launches V1",
            "body": "Acme Corp announced Titan Engine launch in January with CEO Jane Doe.",
            "published_at": "2024-01-10T10:00:00",
        },
        {
            "url": "https://news.example/2",
            "title": "Acme Corp Replaces V1 with V2",
            "body": "Acme Corp updated Titan Engine to V2 under CEO Jane Doe in June.",
            "published_at": "2024-06-15T10:00:00",
        },
    ]
    queries = [
        {
            "query": "Did Acme Corp update Titan Engine after January?",
            "question_type": "temporal_query",
            "evidence_list": [{"url": "https://news.example/2"}],
        },
        {
            "query": "What is the price of Mars real estate?",
            "question_type": "null_query",
            "evidence_list": [],
        },
    ]
    out = convert_multihop_rag_rows(queries, corpus, max_samples=10, max_nodes_per_sample=4)
    assert len(out) == 2
    assert out[0].slice_type == SLICE_TEMPORAL_CONTRADICTION
    assert any(e.rel_type == "precede" for e in out[0].edges)
    assert out[1].slice_type == SLICE_UNANSWERABLE and out[1].is_answerable is False
