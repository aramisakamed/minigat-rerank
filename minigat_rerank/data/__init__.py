"""Data pipelines: synthetic domain suite, public multi-hop benchmarks, episode logs, and anti-leakage splits."""

from minigat_rerank.data.episode_loader import load_episode_jsonl
from minigat_rerank.data.splits import (
    LeakageReport,
    assert_zero_leakage,
    check_split_leakage,
    load_jsonl,
    save_jsonl,
    split_by_graph_id,
)
from minigat_rerank.data.synthetic_gen import generate_synthetic_suite

__all__ = [
    "LeakageReport",
    "assert_zero_leakage",
    "check_split_leakage",
    "generate_synthetic_suite",
    "load_episode_jsonl",
    "load_jsonl",
    "save_jsonl",
    "split_by_graph_id",
]
