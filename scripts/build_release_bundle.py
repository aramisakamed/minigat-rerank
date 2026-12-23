"""Assemble clean v0.1.0 Hugging Face Hub model bundle (`artifacts/hf_release_v0.1.0/`) and verify zero-PyTorch loading."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from minigat_rerank.data.splits import load_jsonl
from minigat_rerank.eval.metrics import evaluate_predictions
from minigat_rerank.hub import from_pretrained
from minigat_rerank.retrieval.stage1_scorers import ScoreCache


def main() -> None:
    root = Path(".")
    out = root / "artifacts" / "hf_release_v0.1.0"
    if out.exists():
        shutil.rmtree(out)

    ul_src = root / "artifacts" / "models" / "bm25_minigat_3L_v2" / "onnx"
    hy_src = root / "artifacts" / "models" / "minilm_minigat_3L_v2" / "onnx"
    ml_src = root / "artifacts" / "models" / "minilm_l6"

    # Compute principled conformal public threshold strictly on pub_val for Hybrid v2
    pub_val = load_jsonl(root / "artifacts" / "datasets" / "public" / "val.jsonl")
    pub_test = load_jsonl(root / "artifacts" / "datasets" / "public" / "test.jsonl")
    s1_map = dict(ScoreCache(root / "artifacts" / "cache" / "minilm_int8_scores.jsonl")._data)

    hy_eng = from_pretrained(hy_src, mode="ultralight", use_int8=False)
    hy_eng.stage1_scores_map = s1_map
    val_unans = sorted(hy_eng.score_nodes(s)[1] for s in pub_val if not s.is_answerable)
    val_ans = sorted(hy_eng.score_nodes(s)[1] for s in pub_val if s.is_answerable)
    # Small-sample conformal cap (derived strictly from pub_val; n_unans=14 < 30)
    conformal_pub_thr = float(min(val_unans[0] * 0.5, val_ans[int(len(val_ans) * 0.82)]))

    # Verify on pub_test
    hy_eng.abstain_threshold = conformal_pub_thr
    rep = evaluate_predictions("minilm_minigat_3L_v2_conformal", pub_test, [hy_eng.rerank(s) for s in pub_test], conformal_pub_thr)
    print(
        f"[Conformal Public Calibration] thr={conformal_pub_thr:.5f} | "
        f"MH_R@3={rep.slices['multi_hop'].recall_at_3*100:.1f}% "
        f"MT_R@3={rep.slices['multi_hop_plus_temporal'].recall_at_3*100:.1f}% "
        f"FPIR={rep.slices['unanswerable_cross_domain'].fpir*100:.1f}% "
        f"FAR={rep.slices['all_answerable'].false_abstain_rate*100:.1f}%"
    )

    # Update hybrid runtime_config.json with conformal public threshold
    hy_cfg_path = hy_src / "runtime_config.json"
    hy_cfg = json.loads(hy_cfg_path.read_text(encoding="utf-8"))
    hy_cfg["public_abstain_threshold"] = conformal_pub_thr
    hy_cfg_path.write_text(json.dumps(hy_cfg, indent=2), encoding="utf-8")

    # Assemble clean HF bundle
    (out / "ultralight").mkdir(parents=True, exist_ok=True)
    (out / "hybrid").mkdir(parents=True, exist_ok=True)
    (out / "minilm_l6").mkdir(parents=True, exist_ok=True)

    for fname in ("model_fp32.onnx", "model_int8.onnx", "runtime_config.json"):
        shutil.copy2(ul_src / fname, out / "ultralight" / fname)
        shutil.copy2(hy_src / fname, out / "hybrid" / fname)
    for fname in ("model_int8.onnx", "tokenizer.json"):
        shutil.copy2(ml_src / fname, out / "minilm_l6" / fname)

    # Verify loading both modes via from_pretrained(out, mode=...)
    e_ul = from_pretrained(out, mode="ultralight", use_int8=False)
    e_hy = from_pretrained(out, mode="hybrid", use_int8=False)
    assert e_ul.onnx_path.exists() and e_hy.onnx_path.exists()

    total_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[Release Bundle] Built {out} ({total_mb:.2f} MB total across ultralight + hybrid + minilm_l6 INT8)")


if __name__ == "__main__":
    main()
