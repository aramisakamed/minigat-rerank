"""Ranking and abstention metrics strictly separated by evaluation slice."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from minigat_rerank.schema import (
    SLICE_MULTI_HOP,
    SLICE_SINGLE_HOP,
    SLICE_TEMPORAL_CONTRADICTION,
    SLICE_UNANSWERABLE,
    RerankResult,
    SubgraphSample,
)


def recall_at_k(ranked_ids: list[str], gold_ids: list[str], k: int = 3) -> float:
    if not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    hits = sum(1 for nid in ranked_ids[:k] if nid in gold_set)
    return float(hits / len(gold_set))


def mrr_at_k(ranked_ids: list[str], gold_ids: list[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    for idx, nid in enumerate(ranked_ids[:k], start=1):
        if nid in gold_set:
            return float(1.0 / idx)
    return 0.0


def ndcg_at_k(ranked_ids: list[str], gold_ids: list[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    dcg = 0.0
    for idx, nid in enumerate(ranked_ids[:k], start=1):
        if nid in gold_set:
            dcg += 1.0 / math.log2(idx + 1.0)
    ideal_hits = min(k, len(gold_set))
    idcg = sum(1.0 / math.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def deprecated_leak_at_k(ranked_ids: list[str], deprecated_ids: list[str], k: int = 3) -> float:
    if not deprecated_ids:
        return 0.0
    dep_set = set(deprecated_ids)
    return 1.0 if any(nid in dep_set for nid in ranked_ids[:k]) else 0.0


@dataclass
class SliceMetrics:
    count: int = 0
    recall_at_3: float = 0.0
    mrr_at_5: float = 0.0
    ndcg_at_5: float = 0.0
    ungated_recall_at_3: float = 0.0
    ungated_mrr_at_5: float = 0.0
    false_abstain_rate: float = 0.0
    deprecated_at_3: float = 0.0
    fpir: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationReport:
    model_name: str
    abstain_threshold: float
    slices: dict[str, SliceMetrics] = field(default_factory=dict)
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    peak_rss_mb: float = 0.0
    model_size_mb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "abstain_threshold": self.abstain_threshold,
            "slices": {k: v.to_dict() for k, v in self.slices.items()},
            "latency_p50_ms": self.latency_p50_ms,
            "latency_p95_ms": self.latency_p95_ms,
            "peak_rss_mb": self.peak_rss_mb,
            "model_size_mb": self.model_size_mb,
        }


def _aggregate_answerable(
    pairs: list[tuple[SubgraphSample, RerankResult]],
    include_deprecated: bool = False,
) -> SliceMetrics:
    if not pairs:
        return SliceMetrics()
    n = len(pairs)
    r3 = 0.0
    m5 = 0.0
    n5 = 0.0
    ur3 = 0.0
    um5 = 0.0
    far = 0.0
    dep_hits = 0.0
    dep_count = 0

    for sample, res in pairs:
        if res.raw_scores:
            ungated_ids = [nid for nid, _ in sorted(res.raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        else:
            ungated_ids = [rn.node_id for rn in res.ranked_nodes]
        ur3 += recall_at_k(ungated_ids, sample.gold_node_ids, k=3)
        um5 += mrr_at_k(ungated_ids, sample.gold_node_ids, k=5)

        if res.abstain:
            far += 1.0
            ranked_ids: list[str] = []
        else:
            ranked_ids = [rn.node_id for rn in res.ranked_nodes]
        r3 += recall_at_k(ranked_ids, sample.gold_node_ids, k=3)
        m5 += mrr_at_k(ranked_ids, sample.gold_node_ids, k=5)
        n5 += ndcg_at_k(ranked_ids, sample.gold_node_ids, k=5)
        if include_deprecated and sample.deprecated_or_contradicted_ids:
            dep_hits += deprecated_leak_at_k(ranked_ids, sample.deprecated_or_contradicted_ids, k=3)
            dep_count += 1

    return SliceMetrics(
        count=n,
        recall_at_3=r3 / n,
        mrr_at_5=m5 / n,
        ndcg_at_5=n5 / n,
        ungated_recall_at_3=ur3 / n,
        ungated_mrr_at_5=um5 / n,
        false_abstain_rate=far / n,
        deprecated_at_3=(dep_hits / dep_count) if dep_count > 0 else 0.0,
    )


def _aggregate_unanswerable(pairs: list[tuple[SubgraphSample, RerankResult]]) -> SliceMetrics:
    if not pairs:
        return SliceMetrics()
    n = len(pairs)
    fp = sum(1 for _, res in pairs if not res.abstain)
    return SliceMetrics(count=n, fpir=fp / n)


def evaluate_predictions(
    model_name: str,
    samples: list[SubgraphSample],
    results: list[RerankResult],
    abstain_threshold: float,
) -> EvaluationReport:
    """Compute per-slice metrics matching the briefing's Go/No-Go benchmark protocol."""
    assert len(samples) == len(results), "samples and results length mismatch"
    paired = list(zip(samples, results))

    by_slice: dict[str, list[tuple[SubgraphSample, RerankResult]]] = {
        SLICE_SINGLE_HOP: [],
        SLICE_MULTI_HOP: [],
        SLICE_TEMPORAL_CONTRADICTION: [],
        SLICE_UNANSWERABLE: [],
    }
    for sample, res in paired:
        if not sample.is_answerable or sample.slice_type == SLICE_UNANSWERABLE:
            by_slice[SLICE_UNANSWERABLE].append((sample, res))
        elif sample.slice_type in by_slice:
            by_slice[sample.slice_type].append((sample, res))
        else:
            by_slice[SLICE_MULTI_HOP].append((sample, res))

    multi_plus_temp = by_slice[SLICE_MULTI_HOP] + by_slice[SLICE_TEMPORAL_CONTRADICTION]
    all_answerable = by_slice[SLICE_SINGLE_HOP] + multi_plus_temp

    slices: dict[str, SliceMetrics] = {
        SLICE_SINGLE_HOP: _aggregate_answerable(by_slice[SLICE_SINGLE_HOP]),
        SLICE_MULTI_HOP: _aggregate_answerable(by_slice[SLICE_MULTI_HOP]),
        SLICE_TEMPORAL_CONTRADICTION: _aggregate_answerable(
            by_slice[SLICE_TEMPORAL_CONTRADICTION], include_deprecated=True
        ),
        "multi_hop_plus_temporal": _aggregate_answerable(multi_plus_temp, include_deprecated=True),
        "all_answerable": _aggregate_answerable(all_answerable, include_deprecated=True),
        SLICE_UNANSWERABLE: _aggregate_unanswerable(by_slice[SLICE_UNANSWERABLE]),
    }

    return EvaluationReport(
        model_name=model_name,
        abstain_threshold=abstain_threshold,
        slices=slices,
    )


def _pct(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def render_scoreboard_markdown(title: str, reports: list[EvaluationReport]) -> str:
    """Render a concise Markdown table comparing all evaluated models across every required slice."""
    lines = [
        f"## {title}",
        "",
        "| Model | Single-Hop R@3 / MRR@5 / NDCG@5 | Multi-Hop R@3 / MRR@5 / NDCG@5 | Temporal/Contr. R@3 / MRR@5 / NDCG@5 (Dep@3) | Multi+Temp R@3 (Ungated) | FPIR (Unans) | FAR (Ans) | P50 / P95 (ms) | Peak RSS (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rep in reports:
        sh = rep.slices.get(SLICE_SINGLE_HOP, SliceMetrics())
        mh = rep.slices.get(SLICE_MULTI_HOP, SliceMetrics())
        tc = rep.slices.get(SLICE_TEMPORAL_CONTRADICTION, SliceMetrics())
        mt = rep.slices.get("multi_hop_plus_temporal", SliceMetrics())
        aa = rep.slices.get("all_answerable", SliceMetrics())
        un = rep.slices.get(SLICE_UNANSWERABLE, SliceMetrics())

        sh_str = f"{_pct(sh.recall_at_3)} / {_pct(sh.mrr_at_5)} / {_pct(sh.ndcg_at_5)}" if sh.count else "n/a"
        mh_str = f"{_pct(mh.recall_at_3)} / {_pct(mh.mrr_at_5)} / {_pct(mh.ndcg_at_5)}" if mh.count else "n/a"
        tc_str = (
            f"{_pct(tc.recall_at_3)} / {_pct(tc.mrr_at_5)} / {_pct(tc.ndcg_at_5)} ({_pct(tc.deprecated_at_3)})"
            if tc.count
            else "n/a"
        )
        mt_str = f"{_pct(mt.recall_at_3)} ({_pct(mt.ungated_recall_at_3)})" if mt.count else "n/a"
        fpir_str = _pct(un.fpir) if un.count else "n/a"
        far_str = _pct(aa.false_abstain_rate) if aa.count else "n/a"
        lat_str = f"{rep.latency_p50_ms:.2f} / {rep.latency_p95_ms:.2f}" if rep.latency_p50_ms > 0 else "n/a"
        ram_str = f"{rep.peak_rss_mb:.1f}" if rep.peak_rss_mb > 0 else "n/a"

        lines.append(
            f"| `{rep.model_name}` | {sh_str} | {mh_str} | {tc_str} | **{mt_str}** | {fpir_str} | {far_str} | {lat_str} | {ram_str} |"
        )
    return "\n".join(lines) + "\n"
