"""Dataset collation, PyTorch trainer, and MiniGATv2 reranker wrapper."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from minigat_rerank.eval.metrics import evaluate_predictions
from minigat_rerank.features import build_subgraph_tensors
from minigat_rerank.model.gatv2 import MiniGATv2Config, MiniGATv2Reranker
from minigat_rerank.model.losses import MiniGATLoss
from minigat_rerank.retrieval.bm25 import BaseReranker
from minigat_rerank.schema import RankedNode, RerankResult, SubgraphSample


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class PreparedExample:
    sample_id: str
    node_features: np.ndarray  # [M, 12]
    node_mask: np.ndarray  # [M]
    adj_mask: np.ndarray  # [M, M]
    edge_type_ids: np.ndarray  # [M, M]
    edge_scalars: np.ndarray  # [M, M, 4]
    gold_weights: np.ndarray  # [M]
    deprecated_mask: np.ndarray  # [M]
    is_answerable: float
    num_nodes: int
    node_ids: list[str]


def prepare_examples(
    samples: list[SubgraphSample],
    stage1_scores_map: dict[str, dict[str, float]] | None = None,
    max_nodes: int = 64,
    multi_hop_pos_weight: float = 1.5,
) -> list[PreparedExample]:
    """Pre-extract dense NumPy tensors for fast CPU training and zero-overhead epochs."""
    out: list[PreparedExample] = []
    for sample in samples:
        text_scores = stage1_scores_map.get(sample.sample_id) if stage1_scores_map is not None else None
        tensors = build_subgraph_tensors(
            sample,
            text_scores=text_scores,
            max_nodes=max_nodes,
            pad_to_max=False,
        )
        # Ensure at least 2 slots so topk(k=2) is always valid even for 1-node edge cases
        n = tensors.num_nodes
        m = max(2, n)
        if m > tensors.node_features.shape[0]:
            nf = np.zeros((m, tensors.node_features.shape[1]), dtype=np.float32)
            nf[:n] = tensors.node_features[:n]
            nm = np.zeros((m,), dtype=np.float32)
            nm[:n] = tensors.node_mask[:n]
            am = np.zeros((m, m), dtype=np.float32)
            am[:n, :n] = tensors.adj_mask[:n, :n]
            et = np.full((m, m), 24, dtype=np.int64)
            et[:n, :n] = tensors.edge_type_ids[:n, :n]
            es = np.zeros((m, m, tensors.edge_scalars.shape[2]), dtype=np.float32)
            es[:n, :n] = tensors.edge_scalars[:n, :n]
        else:
            nf = tensors.node_features
            nm = tensors.node_mask
            am = tensors.adj_mask
            et = tensors.edge_type_ids
            es = tensors.edge_scalars

        gold_set = set(sample.gold_node_ids)
        dep_set = set(sample.deprecated_or_contradicted_ids)
        gold_w = np.zeros((m,), dtype=np.float32)
        dep_m = np.zeros((m,), dtype=np.float32)

        for idx, nid in enumerate(tensors.node_ids):
            if nid in gold_set:
                hop = sample.gold_hop_map.get(nid, 0)
                w = multi_hop_pos_weight if hop >= 1 else 1.0
                if nid in sample.node_deltas and sample.node_deltas[nid] > 0.0:
                    w *= 1.0 + min(1.0, float(sample.node_deltas[nid]))
                gold_w[idx] = float(w)
            if nid in dep_set or nf[idx, 11] > 0.5:
                dep_m[idx] = 1.0

        out.append(
            PreparedExample(
                sample_id=sample.sample_id,
                node_features=nf,
                node_mask=nm,
                adj_mask=am,
                edge_type_ids=et,
                edge_scalars=es,
                gold_weights=gold_w,
                deprecated_mask=dep_m,
                is_answerable=1.0 if (sample.is_answerable and gold_w.sum() > 0.0) else 0.0,
                num_nodes=n,
                node_ids=tensors.node_ids,
            )
        )
    return out


class SubgraphDataset(Dataset):
    def __init__(self, examples: list[PreparedExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PreparedExample:
        return self.examples[idx]


def collate_subgraphs(batch: list[PreparedExample]) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    max_n = max(ex.node_features.shape[0] for ex in batch)
    f_dim = batch[0].node_features.shape[1]
    e_dim = batch[0].edge_scalars.shape[2]

    nf = np.zeros((bsz, max_n, f_dim), dtype=np.float32)
    nm = np.zeros((bsz, max_n), dtype=np.float32)
    am = np.zeros((bsz, max_n, max_n), dtype=np.float32)
    et = np.full((bsz, max_n, max_n), 24, dtype=np.int64)
    es = np.zeros((bsz, max_n, max_n, e_dim), dtype=np.float32)
    gw = np.zeros((bsz, max_n), dtype=np.float32)
    dm = np.zeros((bsz, max_n), dtype=np.float32)
    ans = np.zeros((bsz,), dtype=np.float32)

    for b, ex in enumerate(batch):
        m = ex.node_features.shape[0]
        nf[b, :m] = ex.node_features
        nm[b, :m] = ex.node_mask
        am[b, :m, :m] = ex.adj_mask
        et[b, :m, :m] = ex.edge_type_ids
        es[b, :m, :m] = ex.edge_scalars
        gw[b, :m] = ex.gold_weights
        dm[b, :m] = ex.deprecated_mask
        ans[b] = ex.is_answerable

    return {
        "node_features": torch.from_numpy(nf),
        "node_mask": torch.from_numpy(nm),
        "adj_mask": torch.from_numpy(am),
        "edge_type_ids": torch.from_numpy(et),
        "edge_scalars": torch.from_numpy(es),
        "gold_weights": torch.from_numpy(gw),
        "deprecated_mask": torch.from_numpy(dm),
        "is_answerable": torch.from_numpy(ans),
    }


class PyTorchMiniGATReranker(BaseReranker):
    """Wraps a trained PyTorch MiniGATv2Reranker under the BaseReranker evaluation contract."""

    def __init__(
        self,
        name: str,
        model: MiniGATv2Reranker,
        stage1_scores_map: dict[str, dict[str, float]] | None = None,
        stage1_scorer: Any | None = None,
        max_nodes: int = 64,
        abstain_threshold: float = 0.5,
    ) -> None:
        super().__init__(abstain_threshold=abstain_threshold)
        self.name = name
        self.model = model
        self.model.eval()
        self.stage1_scores_map = stage1_scores_map
        self.stage1_scorer = stage1_scorer
        self.max_nodes = max_nodes

    def score_nodes(self, sample: SubgraphSample) -> tuple[dict[str, float], float]:
        text_scores: dict[str, float] | None = None
        if self.stage1_scores_map is not None and sample.sample_id in self.stage1_scores_map:
            text_scores = self.stage1_scores_map[sample.sample_id]
        elif self.stage1_scorer is not None:
            text_scores, _ = self.stage1_scorer.score_nodes(sample)

        ex = prepare_examples([sample], {sample.sample_id: text_scores} if text_scores else None, self.max_nodes)[0]
        batch = collate_subgraphs([ex])
        with torch.no_grad():
            node_logits, abs_logit = self.model(
                batch["node_features"],
                batch["node_mask"],
                batch["adj_mask"],
                batch["edge_type_ids"],
                batch["edge_scalars"],
            )
            scores_np = node_logits[0, : ex.num_nodes].cpu().numpy()
            abs_prob = float(torch.sigmoid(abs_logit[0]).item())

        scores = {nid: float(scores_np[i]) for i, nid in enumerate(ex.node_ids)}
        return scores, abs_prob


@dataclass
class TrainConfig:
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    epochs: int = 35
    batch_size: int = 32
    early_stopping_patience: int = 7
    multi_hop_pos_weight: float = 1.5
    deprecated_penalty_weight: float = 1.5
    abstain_fp_weight: float = 2.5
    abstain_lambda: float = 0.6
    seed: int = 42
    max_nodes: int = 64
    target_fpir: float = 0.05
    domain_dropout_p: float = 0.35


def _fast_batched_val(
    name: str,
    model: MiniGATv2Reranker,
    val_samples: list[SubgraphSample],
    val_ex: list[PreparedExample],
    target_fpir: float,
    batch_size: int = 64,
) -> tuple[Any, float]:
    """Single batched forward pass over pre-extracted validation tensors (10x+ faster than per-sample loop)."""
    model.eval()
    all_raw_scores: list[dict[str, float]] = []
    all_abs_probs: list[float] = []

    with torch.no_grad():
        for start in range(0, len(val_ex), batch_size):
            chunk = val_ex[start : start + batch_size]
            batch = collate_subgraphs(chunk)
            node_logits, abs_logit = model(
                batch["node_features"],
                batch["node_mask"],
                batch["adj_mask"],
                batch["edge_type_ids"],
                batch["edge_scalars"],
            )
            scores_np = node_logits.cpu().numpy()
            probs_np = torch.sigmoid(abs_logit).cpu().numpy()
            for i, ex in enumerate(chunk):
                raw = {nid: float(scores_np[i, j]) for j, nid in enumerate(ex.node_ids)}
                all_raw_scores.append(raw)
                all_abs_probs.append(float(probs_np[i]))

    # Calibrate threshold directly from collected probabilities
    unans_probs = [p for s, p in zip(val_samples, all_abs_probs) if not s.is_answerable]
    ans_probs = [p for s, p in zip(val_samples, all_abs_probs) if s.is_answerable]
    best_thr = 0.5
    if unans_probs and ans_probs:
        candidates = sorted(set(unans_probs + ans_probs + [0.0, 0.5, 1.0]))
        best_key = (-1.0, -1.0)
        for thr in candidates:
            fpir = sum(1 for p in unans_probs if p <= thr) / len(unans_probs)
            ans_kept = sum(1 for p in ans_probs if p <= thr) / len(ans_probs)
            key = (1.0 if fpir <= target_fpir else 0.0, ans_kept - 2.5 * fpir)
            if key > best_key:
                best_key = key
                best_thr = float(thr)

    results: list[RerankResult] = []
    for s, raw, p_abs in zip(val_samples, all_raw_scores, all_abs_probs):
        ranked = sorted(raw.items(), key=lambda kv: (-kv[1], kv[0]))
        ranked_nodes = [RankedNode(node_id=nid, score=sc, rank=r) for r, (nid, sc) in enumerate(ranked, start=1)]
        abstain = bool(p_abs > best_thr)
        results.append(
            RerankResult(
                sample_id=s.sample_id,
                ranked_nodes=[] if abstain else ranked_nodes,
                abstain=abstain,
                abstain_prob=p_abs,
                confidence=1.0 - p_abs,
                raw_scores=raw,
            )
        )
    rep = evaluate_predictions(name, val_samples, results, abstain_threshold=best_thr)
    return rep, best_thr


def train_minigat(
    name: str,
    model_cfg: MiniGATv2Config,
    train_cfg: TrainConfig,
    train_samples: list[SubgraphSample],
    val_samples: list[SubgraphSample],
    stage1_scores_map: dict[str, dict[str, float]] | None = None,
    save_path: Path | None = None,
) -> tuple[MiniGATv2Reranker, dict[str, Any]]:
    """Train MiniGATv2Reranker on CPU with early stopping on validation Multi+Temp R@3 & FPIR."""
    seed_everything(train_cfg.seed)
    torch.set_num_threads(4)

    train_ex = prepare_examples(
        train_samples,
        stage1_scores_map=stage1_scores_map,
        max_nodes=train_cfg.max_nodes,
        multi_hop_pos_weight=train_cfg.multi_hop_pos_weight,
    )
    val_ex = prepare_examples(
        val_samples,
        stage1_scores_map=stage1_scores_map,
        max_nodes=train_cfg.max_nodes,
        multi_hop_pos_weight=train_cfg.multi_hop_pos_weight,
    )
    train_loader = DataLoader(
        SubgraphDataset(train_ex),
        batch_size=train_cfg.batch_size,
        shuffle=True,
        collate_fn=collate_subgraphs,
    )

    model = MiniGATv2Reranker(model_cfg)
    criterion = MiniGATLoss(
        multi_hop_pos_weight=train_cfg.multi_hop_pos_weight,
        deprecated_penalty_weight=train_cfg.deprecated_penalty_weight,
        abstain_fp_weight=train_cfg.abstain_fp_weight,
        abstain_lambda=train_cfg.abstain_lambda,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg.epochs, eta_min=train_cfg.lr * 0.05)

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_summary: dict[str, float] = {}
    patience_counter = 0

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        running = {"total": 0.0, "rank": 0.0, "abstain": 0.0}
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            nf = batch["node_features"]
            if train_cfg.domain_dropout_p > 0.0:
                nf = nf.clone()
                drop_mask = torch.rand(nf.shape[0], device=nf.device) < train_cfg.domain_dropout_p
                nf[drop_mask, :, 3] = 0.5
            node_logits, abs_logit = model(
                nf,
                batch["node_mask"],
                batch["adj_mask"],
                batch["edge_type_ids"],
                batch["edge_scalars"],
            )
            loss, stats = criterion(
                node_logits,
                abs_logit,
                batch["node_mask"],
                batch["gold_weights"],
                batch["deprecated_mask"],
                batch["is_answerable"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running["total"] += stats["total"]
            running["rank"] += stats["rank"]
            running["abstain"] += stats["abstain"]
            n_batches += 1

        scheduler.step()

        # Fast batched validation evaluation (reusing pre-extracted val_ex)
        rep, thr = _fast_batched_val(
            name=name,
            model=model,
            val_samples=val_samples,
            val_ex=val_ex,
            target_fpir=train_cfg.target_fpir,
        )

        mt = rep.slices["multi_hop_plus_temporal"]
        aa = rep.slices["all_answerable"]
        un = rep.slices["unanswerable_cross_domain"]
        # Composite selection score: maximize Multi+Temp R@3 + overall NDCG@5, penalize Dep@3 & FPIR > target
        sel_score = (
            0.55 * mt.recall_at_3
            + 0.30 * aa.ndcg_at_5
            + 0.15 * (1.0 - mt.deprecated_at_3)
            - 2.0 * max(0.0, un.fpir - train_cfg.target_fpir)
        )

        if sel_score > best_score + 1e-5:
            best_score = sel_score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_val_summary = {
                "epoch": float(epoch),
                "train_loss": running["total"] / max(1, n_batches),
                "val_mt_r3": mt.recall_at_3,
                "val_mt_ungated_r3": mt.ungated_recall_at_3,
                "val_dep3": mt.deprecated_at_3,
                "val_fpir": un.fpir,
                "val_far": aa.false_abstain_rate,
                "val_thr": thr,
                "sel_score": sel_score,
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 5 == 0 or patience_counter == 0:
            print(
                f"  [{name}] ep={epoch:02d} loss={running['total']/max(1,n_batches):.4f} "
                f"val_MT_R@3={mt.recall_at_3*100:.1f}% (ung={mt.ungated_recall_at_3*100:.1f}%) "
                f"Dep@3={mt.deprecated_at_3*100:.1f}% FPIR={un.fpir*100:.1f}% FAR={aa.false_abstain_rate*100:.1f}%",
                flush=True,
            )

        if patience_counter >= train_cfg.early_stopping_patience:
            print(f"  [{name}] Early stopping at epoch {epoch} (best={best_epoch})", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()

    meta = {
        "name": name,
        "params": model.count_parameters(),
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.__dict__,
        "best_val": best_val_summary,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": meta}, save_path)

    return model, meta
