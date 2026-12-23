"""Canonical data schemas for subgraphs, relations, and reranker outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

RELATION_TYPES: tuple[str, ...] = (
    "causa",
    "mitiga",
    "corrige",
    "depende_de",
    "requer",
    "exige_ferramenta",
    "substitui",
    "precede",
    "co_ocorre",
    "contradiz",
    "entra",
    "produz",
)

RELATION_TO_ID: dict[str, int] = {rel: idx for idx, rel in enumerate(RELATION_TYPES)}
NUM_BASE_RELATIONS: int = len(RELATION_TYPES)
SELF_LOOP_REL_ID: int = 2 * NUM_BASE_RELATIONS  # 24
NUM_DIRECTED_RELATIONS: int = SELF_LOOP_REL_ID + 1  # 25 (0..11 out, 12..23 in, 24 self)

# Priority order when collapsing parallel edges between the same (u, v) pair
# into the dense [N, N] representation for N <= 64 ONNX-first message passing.
EDGE_PRIORITY: dict[str, int] = {
    "substitui": 12,
    "contradiz": 11,
    "mitiga": 10,
    "corrige": 9,
    "causa": 8,
    "depende_de": 7,
    "requer": 6,
    "exige_ferramenta": 5,
    "produz": 4,
    "entra": 3,
    "precede": 2,
    "co_ocorre": 1,
}

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "text_score",
    "bm25_norm",
    "entity_overlap",
    "domain_match",
    "is_seed",
    "hop_dist",
    "log_node_weight",
    "pinned",
    "recency_decay",
    "success_rate",
    "fail_rate",
    "is_deprecated",
)

EDGE_SCALAR_NAMES: tuple[str, ...] = (
    "edge_weight",
    "is_temporally_valid",
    "scope_match",
    "is_derived",
)

SLICE_SINGLE_HOP = "single_hop"
SLICE_MULTI_HOP = "multi_hop"
SLICE_TEMPORAL_CONTRADICTION = "temporal_contradiction"
SLICE_UNANSWERABLE = "unanswerable_cross_domain"

ALL_SLICES: tuple[str, ...] = (
    SLICE_SINGLE_HOP,
    SLICE_MULTI_HOP,
    SLICE_TEMPORAL_CONTRADICTION,
    SLICE_UNANSWERABLE,
)


def directed_relation_id(rel_type: str, direction: Literal["out", "in"] = "out") -> int:
    """Map (relation_type, direction) to a stable integer ID in [0, 23]."""
    base_id = RELATION_TO_ID.get(rel_type, RELATION_TO_ID["co_ocorre"])
    if direction == "out":
        return base_id
    return NUM_BASE_RELATIONS + base_id


@dataclass
class NodeRecord:
    node_id: str
    text: str
    title: str = ""
    domain: str = "general"
    entities: list[str] = field(default_factory=list)
    node_weight: float = 1.0
    pinned: bool = False
    timestamp: float = 0.0
    recency_decay: float = 1.0
    success_rate: float = 0.5
    fail_rate: float = 0.0
    is_deprecated: bool = False
    source_doc_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NodeRecord:
        return cls(
            node_id=str(data["node_id"]),
            text=str(data["text"]),
            title=str(data.get("title", "")),
            domain=str(data.get("domain", "general")),
            entities=list(data.get("entities", [])),
            node_weight=float(data.get("node_weight", 1.0)),
            pinned=bool(data.get("pinned", False)),
            timestamp=float(data.get("timestamp", 0.0)),
            recency_decay=float(data.get("recency_decay", 1.0)),
            success_rate=float(data.get("success_rate", 0.5)),
            fail_rate=float(data.get("fail_rate", 0.0)),
            is_deprecated=bool(data.get("is_deprecated", False)),
            source_doc_id=str(data.get("source_doc_id", "")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class EdgeRecord:
    src: str
    dst: str
    rel_type: str
    edge_weight: float = 1.0
    is_temporally_valid: bool = True
    scope_match: bool = True
    is_derived: bool = False
    valid_from: float | None = None
    valid_to: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EdgeRecord:
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            rel_type=str(data["rel_type"]),
            edge_weight=float(data.get("edge_weight", 1.0)),
            is_temporally_valid=bool(data.get("is_temporally_valid", True)),
            scope_match=bool(data.get("scope_match", True)),
            is_derived=bool(data.get("is_derived", False)),
            valid_from=data.get("valid_from"),
            valid_to=data.get("valid_to"),
        )


@dataclass
class SubgraphSample:
    sample_id: str
    source: str
    graph_id: str
    domain: str
    slice_type: str
    query: str
    query_entities: list[str]
    query_domain: str
    query_timestamp: float
    nodes: list[NodeRecord]
    edges: list[EdgeRecord]
    gold_node_ids: list[str]
    gold_hop_map: dict[str, int] = field(default_factory=dict)
    is_answerable: bool = True
    deprecated_or_contradicted_ids: list[str] = field(default_factory=list)
    node_deltas: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "graph_id": self.graph_id,
            "domain": self.domain,
            "slice_type": self.slice_type,
            "query": self.query,
            "query_entities": list(self.query_entities),
            "query_domain": self.query_domain,
            "query_timestamp": self.query_timestamp,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "gold_node_ids": list(self.gold_node_ids),
            "gold_hop_map": {str(k): int(v) for k, v in self.gold_hop_map.items()},
            "is_answerable": bool(self.is_answerable),
            "deprecated_or_contradicted_ids": list(self.deprecated_or_contradicted_ids),
            "node_deltas": {str(k): float(v) for k, v in self.node_deltas.items()},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubgraphSample:
        return cls(
            sample_id=str(data["sample_id"]),
            source=str(data["source"]),
            graph_id=str(data["graph_id"]),
            domain=str(data["domain"]),
            slice_type=str(data["slice_type"]),
            query=str(data["query"]),
            query_entities=list(data.get("query_entities", [])),
            query_domain=str(data.get("query_domain", data["domain"])),
            query_timestamp=float(data.get("query_timestamp", 0.0)),
            nodes=[NodeRecord.from_dict(n) for n in data["nodes"]],
            edges=[EdgeRecord.from_dict(e) for e in data["edges"]],
            gold_node_ids=list(data.get("gold_node_ids", [])),
            gold_hop_map={str(k): int(v) for k, v in data.get("gold_hop_map", {}).items()},
            is_answerable=bool(data.get("is_answerable", True)),
            deprecated_or_contradicted_ids=list(data.get("deprecated_or_contradicted_ids", [])),
            node_deltas={str(k): float(v) for k, v in data.get("node_deltas", {}).items()},
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class RankedNode:
    node_id: str
    score: float
    rank: int


@dataclass
class RerankResult:
    sample_id: str
    ranked_nodes: list[RankedNode]
    abstain: bool
    abstain_prob: float
    confidence: float
    latency_ms: float = 0.0
    raw_scores: dict[str, float] = field(default_factory=dict)
