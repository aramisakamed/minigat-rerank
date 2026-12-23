"""Counterfactual supervision loader for future flywheel episodes (EpisodeLogger JSONL).

Supports both:
- Continuous counterfactual gain: delta = log P(gold | q, v) - log P(gold | q)
- Deterministic judge verdicts per candidate node (helpful / harmful / neutral)
"""

from __future__ import annotations

import json
from pathlib import Path

from minigat_rerank.schema import (
    SLICE_MULTI_HOP,
    SLICE_SINGLE_HOP,
    SLICE_TEMPORAL_CONTRADICTION,
    SLICE_UNANSWERABLE,
    EdgeRecord,
    NodeRecord,
    SubgraphSample,
)


def load_episode_jsonl(
    path: Path,
    positive_delta_threshold: float = 0.05,
    negative_delta_threshold: float = -0.05,
) -> list[SubgraphSample]:
    """Parse EpisodeLogger JSONL records into SubgraphSample instances for training/eval."""
    samples: list[SubgraphSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            episode_id = str(row.get("episode_id", f"ep_{line_idx:06d}"))
            graph_id = str(row.get("graph_id", f"ep_graph_{episode_id}"))
            domain = str(row.get("domain", "agent_memory"))

            nodes = [NodeRecord.from_dict(n) for n in row.get("nodes", [])]
            edges = [EdgeRecord.from_dict(e) for e in row.get("edges", [])]

            raw_deltas = row.get("node_deltas", {})
            node_deltas = {str(k): float(v) for k, v in raw_deltas.items()}
            verdicts = {str(k): str(v).lower() for k, v in row.get("judge_verdicts", {}).items()}

            gold_ids: list[str] = []
            harmful_ids: list[str] = []
            for node in nodes:
                nid = node.node_id
                delta = node_deltas.get(nid)
                verdict = verdicts.get(nid)
                if verdict == "helpful" or (delta is not None and delta >= positive_delta_threshold):
                    gold_ids.append(nid)
                elif verdict == "harmful" or (delta is not None and delta <= negative_delta_threshold):
                    harmful_ids.append(nid)

            is_answerable = bool(row.get("is_answerable", len(gold_ids) > 0))
            slice_type = str(row.get("slice_type", ""))
            if not slice_type:
                if not is_answerable:
                    slice_type = SLICE_UNANSWERABLE
                elif any(n.is_deprecated for n in nodes) or any(
                    e.rel_type in ("substitui", "contradiz") for e in edges
                ):
                    slice_type = SLICE_TEMPORAL_CONTRADICTION
                elif len(gold_ids) >= 2:
                    slice_type = SLICE_MULTI_HOP
                else:
                    slice_type = SLICE_SINGLE_HOP

            samples.append(
                SubgraphSample(
                    sample_id=f"episode_{episode_id}",
                    source="episode_log",
                    graph_id=graph_id,
                    domain=domain,
                    slice_type=slice_type,
                    query=str(row["query"]),
                    query_entities=list(row.get("query_entities", [])),
                    query_domain=str(row.get("query_domain", domain)),
                    query_timestamp=float(row.get("query_timestamp", 0.0)),
                    nodes=nodes,
                    edges=edges,
                    gold_node_ids=gold_ids if is_answerable else [],
                    gold_hop_map={str(k): int(v) for k, v in row.get("gold_hop_map", {}).items()},
                    is_answerable=is_answerable,
                    deprecated_or_contradicted_ids=harmful_ids,
                    node_deltas=node_deltas,
                    metadata=dict(row.get("metadata", {})),
                )
            )
    return samples
