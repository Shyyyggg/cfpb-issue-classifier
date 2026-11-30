# -*- coding: utf-8 -*-
"""深挖分析：子组配对 CI、模型不一致计数、错误来源细分。

一次重训覆盖三处【待填】与一处点估计缺口：

1. §5.3 表 3 的三个差值（0.0946 / 0.0096 / 0.0111）目前只是点估计之差，
   这里在**子组内部**用同一套分层重采样做配对 bootstrap，给出区间与 p 值。
2. §6.5 融合与元数据"谁对谁错"的 2×2 计数，整体与分有/无叙事两列。
3. §6.4 的 48.2%"表示问题"按"有没有叙事、叙事多长"再拆一层。

复用主结果同一个 split 缓存与同一组超参（从 results/phase3/*.json 抄下来），
所以这里的点估计应与已发表表格逐位一致——不一致就说明缓存或超参被动过。

用法：
    python -m scripts.run_deep_dive --data D:/QQ/complaints.csv/complaints.csv \
        --sample 200000 --seed 42 --n-boot 1000 \
        --out results/phase3/deep_dive.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import load_split, run_one, temporal_validation_split  # noqa: E402
from src.features import complaints_to_frame  # noqa: E402
from src.metrics import paired_bootstrap_diff  # noqa: E402

# 与 results/phase3/core_5.json、a3_200k.json 记录的选参结果一致；
# 直接给定可跳过网格搜索，省掉 4 次候选拟合。
PARAMS = {
    "meta_lr": {"C": 0.5, "class_weight": "balanced"},
    "fusion_lr": {"C": 1.0, "class_weight": "balanced"},
    "fusion_no_h_lr": {"C": 1.0, "class_weight": "balanced"},
    "text_lr": {"C": 2.0, "class_weight": "balanced"},
}
MODELS = ["meta_lr", "fusion_lr", "fusion_no_h_lr", "text_lr"]


def _pair(y, pa, pb, mask, n_boot, seed, tag):
    """子组内配对 bootstrap；标签集用该子组真实出现的类。"""
    yy = y[mask]
    sub_labels = sorted(set(yy))
    out = paired_bootstrap_diff(yy, pa[mask], pb[mask], sub_labels, n_boot=n_boot, seed=seed)
    return {"pair": tag, "n": int(mask.sum()), "n_labels": len(sub_labels), **out}


def _inconsistency(y, pa, pb, masks):
    """两个模型判定对错的 2×2；分整体与两个子组。"""
    ca, cb = pa == y, pb == y
    rows = {}
    for name, mask in masks.items():
        rows[name] = {
            "n": int(mask.sum()),
            "both_right": int((ca & cb & mask).sum()),
            "a_right_b_wrong": int((ca & ~cb & mask).sum()),
            "a_wrong_b_right": int((~ca & cb & mask).sum()),
            "both_wrong": int((~ca & ~cb & mask).sum()),
        }
    return rows


def _trio(labels):
    """信用报告三类：同一起异议在三个环节上都成立，是"任务歧义"的来源。"""
    keys = ("Incorrect information", "investigation", "Improper use")
    return {lab for lab in labels if any(k.lower() in lab.lower() for k in keys)}


def _error_split(y, pred, has_narr, narr_len, small_labels):
    """把错误按"数据问题 → 任务歧义 → 表示问题（按叙事长度再拆）"划分。"""
    err = pred != y
    trio = _trio(set(y))
    data_mask = err & np.isin(y, list(small_labels))
    amb_mask = err & ~data_mask & np.isin(y, list(trio)) & np.isin(pred, list(trio))
    rep_mask = err & ~data_mask & ~amb_mask

    def _bucket(mask):
        return {
            "no_narrative": int((mask & ~has_narr).sum()),
            "narr_lt_40": int((mask & has_narr & (narr_len < 40)).sum()),
            "narr_ge_40": int((mask & has_narr & (narr_len >= 40)).sum()),
        }

    total = int(err.sum())
    rep = _bucket(rep_mask)
    return {
        "total_errors": total,
        "data_issue": int(data_mask.sum()),
        "ambiguity": int(amb_mask.sum()),
        "representation": {"total": int(rep_mask.sum()), **rep},
        "shares": {
            "data_issue": round(data_mask.sum() / total, 4) if total else 0.0,
            "ambiguity": round(amb_mask.sum() / total, 4) if total else 0.0,
            "representation": round(rep_mask.sum() / total, 4) if total else 0.0,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="子组配对 CI + 不一致计数 + 错误细分")
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out", default="results/phase3/deep_dive.json")
    ap.add_argument("--preds", default="results/phase3/preds_200k.npz")
    args = ap.parse_args()

    split = load_split(args.data, args.sample, args.seed, 0.2, args.cache_dir)
    train_sub, val = temporal_validation_split(split["train"], 0.15)
    train_df = complaints_to_frame(train_sub)
    val_df = complaints_to_frame(val)
    test_df = complaints_to_frame(split["test"])
    labels = sorted(set(test_df["issue"]))
    y = test_df["issue"].to_numpy(dtype=object)
    has_narr = test_df["has_narrative"].to_numpy(dtype=bool)
    narr_len = test_df["narrative"].fillna("").astype(str).str.len().to_numpy()

    print(f"[split] n_test={len(y)} 有叙事={has_narr.sum()} 标签={len(labels)}", flush=True)

    preds = {}
    meta = {}
    for name in MODELS:
        print(f"[run] {name} ...", flush=True)
        res = run_one(
            name, train_df, val_df, test_df, labels,
            seed=args.seed, tune=False, n_boot=200, fixed_params=PARAMS[name],
        )
        p = np.asarray(res["predictions"], dtype=object)
        if res["eval_subset"] == "text":
            # text_lr 只在有叙事行上预测，回填到全量长度以对齐索引
            full = np.array([None] * len(y), dtype=object)
            full[has_narr] = p
            p = full
        preds[name] = p
        meta[name] = {
            "macro_f1": res["test"]["macro_f1"],
            "accuracy": res["test"]["accuracy"],
            "seconds": res["seconds"],
            "n": res["test"]["n"],
        }
        print(f"      宏F1={res['test']['macro_f1']:.4f} 准确率={res['test']['accuracy']:.4f}", flush=True)

    masks = {
        "all": np.ones(len(y), dtype=bool),
        "有叙事": has_narr,
        "无叙事": ~has_narr,
    }

    print("[calc] 子组配对 bootstrap ...", flush=True)
    pairs = [
        ("fusion_lr", "meta_lr", "融合 vs 元数据"),
        ("fusion_no_h_lr", "fusion_lr", "A3 vs A0"),
    ]
    diffs = []
    for a, b, tag in pairs:
        for g, mask in masks.items():
            diffs.append(_pair(y, preds[a], preds[b], mask, args.n_boot, args.seed, f"{tag}｜{g}"))
    # text_lr 与融合只在有叙事子集上可比
    diffs.append(
        _pair(y, preds["text_lr"], preds["fusion_lr"], has_narr, args.n_boot, args.seed, "text_lr vs 融合｜有叙事")
    )

    inc = _inconsistency(y, preds["fusion_lr"], preds["meta_lr"], masks)

    counts = {lab: int((y == lab).sum()) for lab in labels}
    small = {lab for lab, c in counts.items() if c < 10}
    errs = _error_split(y, preds["fusion_lr"], has_narr, narr_len, small)

    payload = {
        "config": {
            "data": args.data, "sample": args.sample, "seed": args.seed,
            "n_boot": args.n_boot, "params": PARAMS,
        },
        "split": {"n_test": len(y), "n_test_text": int(has_narr.sum()), "n_labels": len(labels)},
        "models": meta,
        "subgroup_diffs": diffs,
        "inconsistency_fusion_vs_meta": inc,
        "error_split": errs,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 逐条预测落盘，后续 §6.5 抽样看样例可直接复用，不必重训
    np.savez_compressed(
        args.preds,
        y=y, has_narrative=has_narr, narr_len=narr_len,
        **{f"pred_{k}": v for k, v in preds.items()},
    )

    print("\n| 对比 | 子组 | n | 差值 | 95% CI | p | 显著 |")
    print("|---|---|---:|---:|---|---:|---|")
    for d in diffs:
        print(
            f"| {d['pair']} | {d['pair'].split('｜')[-1]} | {d['n']} | {d['diff']:.4f} | "
            f"{d['ci95'][0]:.4f}–{d['ci95'][1]:.4f} | {d['p_two_sided']:.3f} | "
            f"{'是' if d['significant'] else '否'} |"
        )
    print("\n不一致计数（融合 vs 元数据）：")
    for g, r in inc.items():
        print(f"  {g}: n={r['n']} 都对={r['both_right']} 融合对元数据错={r['a_right_b_wrong']} "
              f"融合错元数据对={r['a_wrong_b_right']} 都错={r['both_wrong']}")
    print(f"\n错误细分：总 {errs['total_errors']}；数据问题 {errs['data_issue']}；"
          f"任务歧义 {errs['ambiguity']}；表示问题 {errs['representation']}")
    print(f"\n已保存 {args.out} 与 {args.preds}")


if __name__ == "__main__":
    main()
