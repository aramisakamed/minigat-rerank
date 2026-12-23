"""ONNX-first MiniGATv2Reranker using dense masked attention over small subgraphs (N <= 64).

Implemented exclusively with standard PyTorch tensor ops (no PyG custom ops) so ONNX export
produces a clean, self-contained graph running in < 1-2 ms on CPU via onnxruntime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minigat_rerank.schema import EDGE_SCALAR_NAMES, NODE_FEATURE_NAMES, NUM_DIRECTED_RELATIONS


@dataclass
class MiniGATv2Config:
    node_in_dim: int = len(NODE_FEATURE_NAMES)  # 12
    edge_scalar_dim: int = len(EDGE_SCALAR_NAMES)  # 4
    num_relation_types: int = NUM_DIRECTED_RELATIONS  # 25
    hidden_dim: int = 96
    num_layers: int = 3
    num_heads: int = 4
    edge_emb_dim: int = 16
    dropout: float = 0.15
    use_edge_types: bool = True
    use_abstention_head: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> MiniGATv2Config:
        return cls(**data)


class DenseGATv2Layer(nn.Module):
    """Brody et al. (2022) GATv2 dynamic attention on dense N x N adjacency matrices."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.w_dst = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.w_src = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.w_edge_attn = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge_val = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, 1, 1, num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.w_out = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,  # [B, N, D]
        edge_h: torch.Tensor,  # [B, N, N, D]
        adj_mask: torch.Tensor,  # [B, N, N] (1.0 active, 0.0 masked)
        node_mask: torch.Tensor,  # [B, N] (1.0 real, 0.0 pad)
    ) -> torch.Tensor:
        bsz, n_nodes, _ = h.shape
        h_dst = self.w_dst(h).view(bsz, n_nodes, 1, self.num_heads, self.head_dim)
        h_src = self.w_src(h).view(bsz, 1, n_nodes, self.num_heads, self.head_dim)
        e_attn = self.w_edge_attn(edge_h).view(bsz, n_nodes, n_nodes, self.num_heads, self.head_dim)

        # GATv2: non-linearity BEFORE dot product with attention vector
        z = F.leaky_relu(h_dst + h_src + e_attn, negative_slope=0.2)
        logits = (z * self.attn_vec).sum(dim=-1)  # [B, N, N, H]

        mask_4d = adj_mask.unsqueeze(-1)  # [B, N, N, 1]
        masked_logits = logits + (1.0 - mask_4d) * (-1e4)
        attn = torch.softmax(masked_logits, dim=2) * mask_4d
        attn = self.dropout(attn)

        e_val = self.w_edge_val(edge_h).view(bsz, n_nodes, n_nodes, self.num_heads, self.head_dim)
        values = h_src + e_val  # [B, N, N, H, d_h]
        agg = (attn.unsqueeze(-1) * values).sum(dim=2).reshape(bsz, n_nodes, self.hidden_dim)

        h = self.norm1(h + self.dropout(self.w_out(agg)))
        h = self.norm2(h + self.dropout(self.ffn(h)))
        return h * node_mask.unsqueeze(-1)


class MiniGATv2Reranker(nn.Module):
    """Graph-aware reranker with per-node scoring head and global abstention gate."""

    def __init__(self, config: MiniGATv2Config | None = None) -> None:
        super().__init__()
        self.config = config or MiniGATv2Config()
        c = self.config

        self.node_in = nn.Sequential(
            nn.Linear(c.node_in_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
        )

        if c.use_edge_types:
            self.edge_emb = nn.Embedding(c.num_relation_types, c.edge_emb_dim)
            edge_in_dim = c.edge_emb_dim + c.edge_scalar_dim
        else:
            self.edge_emb = None
            edge_in_dim = c.edge_scalar_dim

        self.edge_in = nn.Sequential(
            nn.Linear(edge_in_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
        )

        self.layers = nn.ModuleList(
            [DenseGATv2Layer(c.hidden_dim, c.num_heads, dropout=c.dropout) for _ in range(c.num_layers)]
        )

        # Skip-connected node ranking MLP: sees both multi-hop GAT representation and raw features
        self.node_head = nn.Sequential(
            nn.Linear(c.hidden_dim + c.node_in_dim, c.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim // 2, 1),
        )

        # Global abstention gate: attention pooling + max pooling + top-2 score & raw signal summary
        self.att_pool_proj = nn.Linear(c.hidden_dim, 1)
        # Summary scalars: top1, top2, gap(top1-top2), max_text, max_bm25, max_ent, max_dom, mean_dom (8)
        self.abstain_head = nn.Sequential(
            nn.Linear(c.hidden_dim * 2 + 8, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, 1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        node_features: torch.Tensor,  # [B, N, 12]
        node_mask: torch.Tensor,  # [B, N]
        adj_mask: torch.Tensor,  # [B, N, N]
        edge_type_ids: torch.Tensor,  # [B, N, N] int64
        edge_scalars: torch.Tensor,  # [B, N, N, 4]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (node_scores [B, N], abstain_logit [B])."""
        h = self.node_in(node_features) * node_mask.unsqueeze(-1)

        if self.edge_emb is not None:
            e_type = self.edge_emb(edge_type_ids)
            e_raw = torch.cat([e_type, edge_scalars], dim=-1)
        else:
            e_raw = edge_scalars
        edge_h = self.edge_in(e_raw) * adj_mask.unsqueeze(-1)

        for layer in self.layers:
            h = layer(h, edge_h, adj_mask, node_mask)

        # Head 1: Node ranking logits
        node_cat = torch.cat([h, node_features], dim=-1)
        node_logits = self.node_head(node_cat).squeeze(-1)  # [B, N]
        # Mask padded positions strongly negative
        masked_node_logits = node_logits * node_mask + (1.0 - node_mask) * (-1e4)

        # Head 2: Global abstention gate
        top2 = torch.topk(masked_node_logits, k=2, dim=1).values  # [B, 2]
        top1_s = top2[:, 0:1]
        top2_s = top2[:, 1:2]
        gap_s = top1_s - top2_s

        if not self.config.use_abstention_head:
            # Ablation mode: no learned abstention MLP, just negative top-1 node score
            abstain_logit = (-top1_s).squeeze(-1)
            return masked_node_logits, abstain_logit

        att_logits = self.att_pool_proj(h).squeeze(-1) + (1.0 - node_mask) * (-1e4)
        att_w = torch.softmax(att_logits, dim=1) * node_mask  # [B, N]
        h_att = (att_w.unsqueeze(-1) * h).sum(dim=1)  # [B, D]

        h_masked_for_max = h + (1.0 - node_mask.unsqueeze(-1)) * (-1e4)
        h_max = h_masked_for_max.max(dim=1).values  # [B, D]

        # Raw graph-level evidence summary from observable node features
        pad_neg = (1.0 - node_mask) * (-1e4)
        max_text = (node_features[:, :, 0] + pad_neg).max(dim=1, keepdim=True).values
        max_bm25 = (node_features[:, :, 1] + pad_neg).max(dim=1, keepdim=True).values
        max_ent = (node_features[:, :, 2] + pad_neg).max(dim=1, keepdim=True).values
        max_dom = (node_features[:, :, 3] + pad_neg).max(dim=1, keepdim=True).values
        denom = node_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_dom = (node_features[:, :, 3] * node_mask).sum(dim=1, keepdim=True) / denom

        global_feat = torch.cat(
            [h_att, h_max, top1_s, top2_s, gap_s, max_text, max_bm25, max_ent, max_dom, mean_dom],
            dim=-1,
        )
        abstain_logit = self.abstain_head(global_feat).squeeze(-1)  # [B]
        return masked_node_logits, abstain_logit
