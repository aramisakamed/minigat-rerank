"""Unit tests for strict anti-leakage splitter and auditor + episode counterfactual loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from minigat_rerank.data.episode_loader import load_episode_jsonl
from minigat_rerank.data.splits import assert_zero_leakage, split_by_graph_id
from minigat_rerank.data.synthetic_gen import generate_synthetic_suite


def test_synthetic_suite_has_zero_leakage_across_splits() -> None:
    samples = generate_synthetic_suite(num_graphs_per_domain=10, queries_per_graph=10, seed=42)
    train, val, test = split_by_graph_id(samples, train_ratio=0.70, val_ratio=0.15, seed=42)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0

    report = assert_zero_leakage(
        {"train": train, "val": val, "test": test},
        check_source_docs=True,
        check_synthetic_entities=True,
    )
    assert report.ok


def test_leakage_guard_catches_injected_graph_leak() -> None:
    samples = generate_synthetic_suite(num_graphs_per_domain=6, queries_per_graph=6, seed=99)
    train, val, test = split_by_graph_id(samples, seed=99)
    # Deliberately leak one sample from train into test
    leaked_test = test + [train[0]]
    with pytest.raises(AssertionError, match="LEAKAGE_DETECTED"):
        assert_zero_leakage({"train": train, "val": val, "test": leaked_test})


def test_episode_loader_parses_counterfactual_deltas(tmp_path: Path) -> None:
    ep_file = tmp_path / "episodes.jsonl"
    record = {
        "episode_id": "ep_001",
        "graph_id": "mem_g1",
        "domain": "agent_memory",
        "query": "Which flag avoids timeout in deploy step?",
        "nodes": [
            {"node_id": "m1", "text": "Use --max-retries=3 with backoff"},
            {"node_id": "m2", "text": "Unrelated legacy note", "is_deprecated": True},
        ],
        "edges": [{"src": "m1", "dst": "m2", "rel_type": "substitui"}],
        "node_deltas": {"m1": 0.42, "m2": -0.18},
    }
    ep_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

    loaded = load_episode_jsonl(ep_file)
    assert len(loaded) == 1
    assert loaded[0].gold_node_ids == ["m1"]
    assert loaded[0].deprecated_or_contradicted_ids == ["m2"]
    assert loaded[0].is_answerable is True
