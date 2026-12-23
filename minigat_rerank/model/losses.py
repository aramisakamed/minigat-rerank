"""Composite loss for MiniGAT-Rerank: multi-hop weighted ListNet + hard-negative/deprecated margin + asymmetric abstention BCE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MiniGATLoss(nn.Module):
    """L_total = L_rank + abstain_lambda * L_abstain.

    - L_rank combines:
      1. Multi-hop weighted ListNet cross-entropy (`1.5x` weight on gold nodes with hop >= 1).
      2. Hard-negative pairwise margin loss with explicit extra penalty on deprecated/contradicted nodes.
    - L_abstain is asymmetric BCE penalizing false-positive injection (`target_abstain=1`) by `2.5x`.
    """

    def __init__(
        self,
        multi_hop_pos_weight: float = 1.5,
        deprecated_penalty_weight: float = 1.5,
        margin: float = 1.0,
        pairwise_weight: float = 0.65,
        abstain_fp_weight: float = 2.5,
        abstain_lambda: float = 0.6,
    ) -> None:
        super().__init__()
        self.multi_hop_pos_weight = multi_hop_pos_weight
        self.deprecated_penalty_weight = deprecated_penalty_weight
        self.margin = margin
        self.pairwise_weight = pairwise_weight
        self.abstain_fp_weight = abstain_fp_weight
        self.abstain_lambda = abstain_lambda

    def forward(
        self,
        node_logits: torch.Tensor,  # [B, N]
        abstain_logit: torch.Tensor,  # [B]
        node_mask: torch.Tensor,  # [B, N]
        gold_weights: torch.Tensor,  # [B, N] (>0 for gold nodes, weighted 1.5x for hop>=1)
        deprecated_mask: torch.Tensor,  # [B, N] (1.0 for deprecated/contradicted nodes)
        is_answerable: torch.Tensor,  # [B] (1.0 answerable, 0.0 unanswerable)
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz, n_nodes = node_logits.shape
        device = node_logits.device

        # 1. Ranking loss (answerable samples only)
        ans_mask = is_answerable > 0.5
        if ans_mask.any():
            ans_logits = node_logits[ans_mask]
            ans_nmask = node_mask[ans_mask]
            ans_gold_w = gold_weights[ans_mask]
            ans_dep = deprecated_mask[ans_mask]

            # ListNet / Soft-target InfoNCE
            gold_sum = ans_gold_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            target_dist = ans_gold_w / gold_sum
            log_probs = F.log_softmax(ans_logits + (1.0 - ans_nmask) * (-1e4), dim=-1)
            listnet_loss = -(target_dist * log_probs).sum(dim=-1).mean()

            # Pairwise margin loss with hard-negative weighting + deprecated/contradicted emphasis
            pos_bool = (ans_gold_w > 0.0).unsqueeze(2)  # [Ba, N, 1]
            neg_bool = ((ans_gold_w <= 0.0) & (ans_nmask > 0.5)).unsqueeze(1)  # [Ba, 1, N]
            pair_valid = (pos_bool & neg_bool).float()  # [Ba, N, N]

            diff = ans_logits.unsqueeze(2) - ans_logits.unsqueeze(1)  # s_pos - s_neg
            pair_hinge = F.relu(self.margin - diff)

            # Weight each pair by positive multi-hop importance and negative hardness/deprecation
            pos_imp = ans_gold_w.unsqueeze(2)  # [Ba, N, 1]
            neg_dep_mult = 1.0 + self.deprecated_penalty_weight * ans_dep.unsqueeze(1)  # [Ba, 1, N]
            # Focus harder on active negatives that currently violate the margin
            pair_w = pair_valid * pos_imp * neg_dep_mult
            denom = pair_w.sum().clamp(min=1.0)
            pairwise_loss = (pair_hinge * pair_w).sum() / denom

            # Direct suppression penalty keeping deprecated/contradicted logits safely below 0
            dep_count = ans_dep.sum()
            if dep_count > 0:
                dep_supp = (F.relu(ans_logits + 1.5) * ans_dep).sum() / dep_count
            else:
                dep_supp = torch.zeros((), device=device)

            rank_loss = listnet_loss + self.pairwise_weight * pairwise_loss + 0.35 * dep_supp
        else:
            rank_loss = torch.zeros((), device=device)
            listnet_loss = rank_loss
            pairwise_loss = rank_loss

        # 2. Asymmetric abstention BCE: target_abstain = 1.0 for unanswerable queries
        target_abstain = 1.0 - is_answerable
        pos_w = torch.tensor(self.abstain_fp_weight, device=device, dtype=abstain_logit.dtype)
        abstain_loss = F.binary_cross_entropy_with_logits(
            abstain_logit,
            target_abstain,
            pos_weight=pos_w,
        )

        total_loss = rank_loss + self.abstain_lambda * abstain_loss
        stats = {
            "total": float(total_loss.detach().item()),
            "rank": float(rank_loss.detach().item()),
            "listnet": float(listnet_loss.detach().item()),
            "pairwise": float(pairwise_loss.detach().item()),
            "abstain": float(abstain_loss.detach().item()),
        }
        return total_loss, stats
