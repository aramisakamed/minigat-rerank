"""Strict graph/domain-isolated splitting, JSONL I/O, and zero-leakage auditor."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from minigat_rerank.schema import SubgraphSample

_WS_RE = re.compile(r"\s+")


def normalize_query(query: str) -> str:
    return _WS_RE.sub(" ", query.strip().lower())


def save_jsonl(samples: list[SubgraphSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[SubgraphSample]:
    samples: list[SubgraphSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            samples.append(SubgraphSample.from_dict(json.loads(line)))
    return samples


def split_by_graph_id(
    samples: list[SubgraphSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[SubgraphSample], list[SubgraphSample], list[SubgraphSample]]:
    """Deterministically partition samples by (source, domain, graph_id) with zero graph overlap."""
    rng = random.Random(seed)
    by_strata: dict[tuple[str, str], list[str]] = {}
    graph_to_samples: dict[str, list[SubgraphSample]] = {}

    for sample in samples:
        graph_to_samples.setdefault(sample.graph_id, []).append(sample)

    for gid, group in graph_to_samples.items():
        strata = (group[0].source, group[0].domain)
        by_strata.setdefault(strata, []).append(gid)

    train_gids: set[str] = set()
    val_gids: set[str] = set()
    test_gids: set[str] = set()

    for strata in sorted(by_strata.keys()):
        gids = sorted(by_strata[strata])
        rng.shuffle(gids)
        n = len(gids)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - n_val - 1)
        train_gids.update(gids[:n_train])
        val_gids.update(gids[n_train : n_train + n_val])
        test_gids.update(gids[n_train + n_val :])

    train = [s for s in samples if s.graph_id in train_gids]
    val = [s for s in samples if s.graph_id in val_gids]
    test = [s for s in samples if s.graph_id in test_gids]
    return train, val, test


@dataclass
class LeakageReport:
    ok: bool
    graph_id_overlaps: dict[str, list[str]] = field(default_factory=dict)
    query_overlaps: dict[str, list[str]] = field(default_factory=dict)
    source_doc_overlaps: dict[str, list[str]] = field(default_factory=dict)
    synthetic_entity_overlaps: dict[str, list[str]] = field(default_factory=dict)

    def summary(self) -> str:
        if self.ok:
            return "ZERO_LEAKAGE_VERIFIED"
        parts = []
        if self.graph_id_overlaps:
            parts.append(f"graph_id_overlaps={ {k: len(v) for k, v in self.graph_id_overlaps.items()} }")
        if self.query_overlaps:
            parts.append(f"query_overlaps={ {k: len(v) for k, v in self.query_overlaps.items()} }")
        if self.source_doc_overlaps:
            parts.append(f"source_doc_overlaps={ {k: len(v) for k, v in self.source_doc_overlaps.items()} }")
        if self.synthetic_entity_overlaps:
            parts.append(
                f"synthetic_entity_overlaps={ {k: len(v) for k, v in self.synthetic_entity_overlaps.items()} }"
            )
        return "LEAKAGE_DETECTED: " + "; ".join(parts)


def check_split_leakage(
    splits: dict[str, list[SubgraphSample]],
    check_source_docs: bool = True,
    check_synthetic_entities: bool = True,
) -> LeakageReport:
    """Audit pairwise train/val/test splits for graph, query, document, or synthetic entity leakage."""
    names = sorted(splits.keys())
    graph_sets: dict[str, set[str]] = {}
    query_sets: dict[str, set[str]] = {}
    doc_sets: dict[str, set[str]] = {}
    synth_ent_sets: dict[str, set[str]] = {}

    synthetic_sources = {"cybersec", "sql_lineage", "code_ast"}

    for name in names:
        gids: set[str] = set()
        qs: set[str] = set()
        docs: set[str] = set()
        ents: set[str] = set()
        for sample in splits[name]:
            gids.add(sample.graph_id)
            qs.add(normalize_query(sample.query))
            if check_source_docs:
                for node in sample.nodes:
                    if node.source_doc_id:
                        docs.add(node.source_doc_id)
            if check_synthetic_entities and sample.source in synthetic_sources:
                for ent in sample.query_entities:
                    if ent.strip():
                        ents.add(ent.strip().lower())
                for node in sample.nodes:
                    for ent in node.entities:
                        if ent.strip():
                            ents.add(ent.strip().lower())
        graph_sets[name] = gids
        query_sets[name] = qs
        doc_sets[name] = docs
        synth_ent_sets[name] = ents

    graph_overlaps: dict[str, list[str]] = {}
    query_overlaps: dict[str, list[str]] = {}
    doc_overlaps: dict[str, list[str]] = {}
    ent_overlaps: dict[str, list[str]] = {}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pair = f"{names[i]}<->{names[j]}"
            g_inter = sorted(graph_sets[names[i]] & graph_sets[names[j]])
            if g_inter:
                graph_overlaps[pair] = g_inter[:20]

            q_inter = sorted(query_sets[names[i]] & query_sets[names[j]])
            if q_inter:
                query_overlaps[pair] = q_inter[:20]

            if check_source_docs:
                d_inter = sorted(doc_sets[names[i]] & doc_sets[names[j]])
                if d_inter:
                    doc_overlaps[pair] = d_inter[:20]

            if check_synthetic_entities:
                e_inter = sorted(synth_ent_sets[names[i]] & synth_ent_sets[names[j]])
                if e_inter:
                    ent_overlaps[pair] = e_inter[:20]

    ok = not (graph_overlaps or query_overlaps or doc_overlaps or ent_overlaps)
    return LeakageReport(
        ok=ok,
        graph_id_overlaps=graph_overlaps,
        query_overlaps=query_overlaps,
        source_doc_overlaps=doc_overlaps,
        synthetic_entity_overlaps=ent_overlaps,
    )


def assert_zero_leakage(
    splits: dict[str, list[SubgraphSample]],
    check_source_docs: bool = True,
    check_synthetic_entities: bool = True,
) -> LeakageReport:
    report = check_split_leakage(
        splits,
        check_source_docs=check_source_docs,
        check_synthetic_entities=check_synthetic_entities,
    )
    if not report.ok:
        raise AssertionError(report.summary())
    return report
