"""Evaluation harness: per-slice ranking metrics, FPIR, latency/RAM profiling, and report rendering."""

from minigat_rerank.eval.metrics import (
    SliceMetrics,
    evaluate_predictions,
    render_scoreboard_markdown,
)

__all__ = [
    "SliceMetrics",
    "evaluate_predictions",
    "render_scoreboard_markdown",
]
