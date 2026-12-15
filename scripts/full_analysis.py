# -*- coding: utf-8 -*-
"""full_analysis.py — 用 full_probe 的逐条中间量做 §5 的对比分析。

读 results/phase4/full_probe_1m.npz 与训练集标签分布，输出：
  - τ 规则 / top1-top2 gap 规则 / support 规则的覆盖率—准确率对照
  - 有叙事 / 无叙事 的覆盖率与准确率
  - 校准分箱（置信度 vs 实际正确率）
  - 按训练 support 分层的准确率与 top-3 命中率
用法：python -m scripts.full_analysis
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROBE = ROOT / "results" / "phase4" / "full_probe.npz"
META = ROOT / "results" / "phase4" / "full_probe.json"
SPLIT = ROOT / "data" / "cache" / "split_200000_42_0.2_3fa4a185e4cc.pkl"
OUT = ROOT / "results" / "phase4" / "full_analysis.json"
TAU = 0.21


def sweep_keep(keep_score: np.ndarray, correct: np.ndarray, thresholds: np.ndarray,
               key: str) -> list:
    """keep_score >= threshold 视为“给出答案”。"""
    rows = []
    for t in thresholds:
        keep = keep_score >= t
        rows.append({
            key: round(float(t), 4),
            "coverage": round(float(keep.mean()), 4),
            "accuracy": round(float(correct[keep].mean()) if keep.any() else 0.0, 4),
        })
    return rows


def main() -> int:
    z = np.load(PROBE, allow_pickle=True)
    meta = json.loads(META.read_text(encoding="utf-8"))
    classes = list(meta["classes"])
    conf = z["conf"].astype(np.float64)
    gap = z["gap"].astype(np.float64)
    has_narr = z["has_narr"].astype(bool)
    top3_hit = z["top3_hit"].astype(bool)
    pred_id = z["pred_id"].astype(np.int64)
    true_id = z["true_id"].astype(np.int64)
    ood = z["ood"].astype(bool)
    vocab = np.asarray(meta["true_vocab"], dtype=object)
    true_label = vocab[true_id]
    pred_label = np.asarray(classes, dtype=object)[pred_id]
    correct = true_label == pred_label
    n = len(conf)

    split = joblib.load(SPLIT)
    train_counts = Counter(c.issue for c in split["train"])
    support = np.asarray([train_counts.get(c, 0) for c in classes])
    pred_support = support[pred_id]
    true_support = np.asarray([train_counts.get(c, 0) for c in vocab])[true_id]

    keep_tau = (conf >= TAU) & (~ood)
    cov_target = float(keep_tau.mean())
    res: dict = {
        "n_rows": int(n),
        "tau": TAU,
        "tau_rule": {
            "coverage": round(cov_target, 4),
            "accuracy": round(float(correct[keep_tau].mean()), 4),
            "accuracy_forced_on_abstained": round(float(correct[~keep_tau].mean()), 4),
        },
    }

    # top1-top2 gap 规则：gap 小于阈值就弃权（等价 keep_score = gap）
    gap_grid = np.quantile(gap, np.linspace(0.0, 1.0, 41))
    gap_rows = sweep_keep(gap, correct, gap_grid, "gap_threshold")
    best_gap = min(gap_rows, key=lambda r: abs(r["coverage"] - cov_target))
    res["gap_rule"] = {"best_at_matched_coverage": best_gap, "curve_every4": gap_rows[::4]}

    # support 规则：预测类的训练 support 低于阈值就弃权
    sup_grid = np.unique(np.quantile(pred_support, np.linspace(0, 1, 25)))
    sup_rows = sweep_keep(pred_support.astype(float), correct, sup_grid.astype(float),
                          "support_threshold")
    best_sup = min(sup_rows, key=lambda r: abs(r["coverage"] - cov_target))
    res["support_rule"] = {"best_at_matched_coverage": best_sup, "curve_every3": sup_rows[::3]}

    # 有叙事 / 无叙事
    res["narrative_split"] = {}
    for flag, name in ((True, "with_narrative"), (False, "no_narrative")):
        m = has_narr == flag
        res["narrative_split"][name] = {
            "share": round(float(m.mean()), 4),
            "accuracy_all": round(float(correct[m].mean()), 4),
            "coverage": round(float(keep_tau[m].mean()), 4),
            "accuracy_when_answered": round(float(correct[m & keep_tau].mean()), 4),
            "top3_hit_rate": round(float(top3_hit[m].mean()), 4),
        }

    # 校准分箱
    bins = np.linspace(0, 1, 11)
    calib = []
    for i in range(10):
        m = (conf >= bins[i]) & (conf < bins[i + 1])
        if m.sum() == 0:
            continue
        calib.append({"bin": f"{bins[i]:.1f}-{bins[i + 1]:.1f}", "n": int(m.sum()),
                      "share": round(float(m.mean()), 4),
                      "mean_conf": round(float(conf[m].mean()), 4),
                      "accuracy": round(float(correct[m].mean()), 4)})
    res["calibration"] = calib

    # 按真实类在训练集的 support 分层
    strata = []
    for lo, hi, name in ((0, 0, "unseen_in_train"), (1, 50, "1-50"), (51, 500, "51-500"),
                         (501, 10 ** 9, "500+")):
        m = (true_support >= lo) & (true_support <= hi)
        if m.sum() == 0:
            continue
        strata.append({
            "stratum": name, "rows": int(m.sum()), "share": round(float(m.mean()), 4),
            "accuracy_all": round(float(correct[m].mean()), 4),
            "top3_hit_rate": round(float(top3_hit[m].mean()), 4),
            "coverage": round(float(keep_tau[m].mean()), 4),
        })
    res["support_strata"] = strata


    # 同覆盖率对照：把三种信号都尽量对齐到同一覆盖率，比较准确率
    def at_coverage(score: np.ndarray, target_cov: float) -> dict:
        """取使 coverage 最接近 target_cov 的阈值（>= 阈值视为保留）。"""
        order = np.sort(score)[::-1]
        k = int(round(target_cov * len(score)))
        k = min(max(k, 1), len(score))
        thr = order[k - 1]
        keep = score >= thr
        return {
            "threshold": round(float(thr), 4),
            "coverage": round(float(keep.mean()), 4),
            "accuracy": round(float(correct[keep].mean()), 4),
        }

    matched = []
    for target in (0.9044, 0.875, 0.75):
        matched.append({
            "target_coverage": target,
            "tau_conf": at_coverage(conf, target),
            "gap": at_coverage(gap, target),
            "support": at_coverage(pred_support.astype(float), target),
        })
    res["matched_coverage"] = matched

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("tau_rule", "narrative_split", "support_strata")},
                     ensure_ascii=False, indent=1))
    print("matched:", json.dumps(matched, ensure_ascii=False))
    print("gap best:", res["gap_rule"]["best_at_matched_coverage"])
    print("support best:", res["support_rule"]["best_at_matched_coverage"])
    print("calibration:", json.dumps(calib, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
