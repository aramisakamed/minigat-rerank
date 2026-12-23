"""MiniGAT-Rerank: Ultralight graph-aware hybrid reranker for CPU (zero-PyTorch runtime)."""

from minigat_rerank.hub import DEFAULT_HF_REPO, from_pretrained
from minigat_rerank.runtime.minilm_onnx import PureOnnxMiniLMScorer
from minigat_rerank.runtime.onnx_reranker import OnnxMiniGATReranker, rerank
from minigat_rerank.schema import (
    EDGE_SCALAR_NAMES,
    NODE_FEATURE_NAMES,
    NUM_DIRECTED_RELATIONS,
    RELATION_TYPES,
    SELF_LOOP_REL_ID,
    EdgeRecord,
    NodeRecord,
    RankedNode,
    RerankResult,
    SubgraphSample,
    directed_relation_id,
)

__version__ = "0.1.1"

__all__ = [
    "DEFAULT_HF_REPO",
    "EDGE_SCALAR_NAMES",
    "NODE_FEATURE_NAMES",
    "NUM_DIRECTED_RELATIONS",
    "RELATION_TYPES",
    "SELF_LOOP_REL_ID",
    "EdgeRecord",
    "NodeRecord",
    "OnnxMiniGATReranker",
    "PureOnnxMiniLMScorer",
    "RankedNode",
    "RerankResult",
    "SubgraphSample",
    "__version__",
    "directed_relation_id",
    "from_pretrained",
    "rerank",
]
