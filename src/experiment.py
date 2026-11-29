# -*- coding: utf-8 -*-
"""
experiment.py — 阶段 3 的统一实验入口。

流程：
  1. 解析/抽样/去重/时间外划分（结果缓存，保证所有模型同一 split）
  2. 训练集内部再切一个时间验证集，用于选超参数
  3. 每个模型：fit -> 验证集选参 -> 在 train+val 上重训 -> 测试集只评估一次
  4. 统一输出 accuracy / macro F1 / bootstrap CI / 尾部宏 F1 / 耗时
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from .features import FeatureBuilder, complaints_to_frame
from .metrics import (
    evaluate_predictions,
    macro_f1_fixed,
    paired_bootstrap_diff,
    per_class_table,
    subgroup_report,
    top_confusions,
)
from .models import MODEL_MODES, make_model
from .parser import Complaint
from .sampler import reservoir_sample
from .split import dedup_consumer, temporal_split

LR_GRID = [
    {"C": 0.5, "class_weight": "balanced"},
    {"C": 1.0, "class_weight": "balanced"},
    {"C": 2.0, "class_weight": "balanced"},
    {"C": 1.0, "class_weight": None},
]


def load_split(
    data_path: str,
    sample: int = 200000,
    seed: int = 42,
    test_ratio: float = 0.2,
    cache_dir: str = "data/cache",
) -> Dict:
    """返回 {train, test, stats, dedup}；缓存避免每次重扫 8.9GB CSV。"""
    cache = Path(cache_dir) / f"split_{sample}_{seed}_{test_ratio}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    complaints, stats = reservoir_sample(data_path, sample, seed)
    deduped, dup_count = dedup_consumer(complaints)
    train, test = temporal_split(deduped, test_ratio)
    payload = {
        "train": train,
        "test": test,
        "stats": stats,
        "dedup": {"before": len(complaints), "after": len(deduped), "removed": dup_count},
        "config": {"sample": sample, "seed": seed, "test_ratio": test_ratio},
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(payload, f)
    return payload


def temporal_validation_split(
    train: Sequence[Complaint], val_ratio: float = 0.15
) -> tuple:
    """按时间取训练集最后 val_ratio 作为验证集，测试集不动。"""
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须在 (0,1)")
    ordered = sorted(train, key=lambda c: (c.date_received, c.complaint_id))
    cut = int(len(ordered) * (1 - val_ratio))
    return ordered[:cut], ordered[cut:]


def _predict(model, df: pd.DataFrame, builder: Optional[FeatureBuilder], mode: Optional[str]):
    if mode is None:
        return model.predict(df)
    return model.predict(builder.transform(df, mode))


def run_one(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: Sequence[str],
    seed: int = 42,
    tune: bool = False,
    n_boot: int = 500,
) -> Dict:
    mode = MODEL_MODES.get(name)
    params: Dict = {}
    # 文本单线只在“有叙事”子集上训练/评估；融合模型使用全量。
    text_only = mode == "text"
    if text_only:
        train_fit = train_df[train_df["has_narrative"]].reset_index(drop=True)
        val_fit = val_df[val_df["has_narrative"]].reset_index(drop=True)
        test_fit = test_df[test_df["has_narrative"]].reset_index(drop=True)
    else:
        train_fit, val_fit, test_fit = train_df, val_df, test_df
    eval_subset = "text" if text_only else "full"

    t0 = time.perf_counter()
    if mode is None:
        # 规则/多数类基线
        model = make_model(name, seed=seed).fit(train_fit)
        pred_val = model.predict(val_fit)
    else:
        builder = FeatureBuilder(seed=seed, fit_text=(mode != "meta")).fit(train_fit)
        X_tr = builder.transform(train_fit, mode)
        y_tr = train_fit["issue"].to_numpy(dtype=object)
        model = make_model(name, seed=seed)
        model.fit(X_tr, y_tr)
        pred_val = model.predict(builder.transform(val_fit, mode))

        if tune and name in {"meta_lr", "text_lr", "fusion_lr"}:
            best = None
            for grid in LR_GRID:
                candidate = make_model(name, seed=seed, **grid)
                candidate.fit(X_tr, y_tr)
                score = macro_f1_fixed(
                    val_fit["issue"].to_numpy(dtype=object),
                    candidate.predict(builder.transform(val_fit, mode)),
                    labels=sorted(set(val_fit["issue"])),
                )
                if best is None or score > best[0]:
                    best = (score, grid, candidate)
            params = best[1]
            model = best[2]
            pred_val = model.predict(builder.transform(val_fit, mode))

    val_metrics = evaluate_predictions(
        val_fit["issue"].to_numpy(dtype=object),
        pred_val,
        labels=sorted(set(val_fit["issue"])),
        n_boot=n_boot,
        seed=seed,
    )

    # 在 train + val 上重训，测试集只评估一次
    full_df = pd.concat([train_fit, val_fit], ignore_index=True)
    if mode is None:
        final_model = make_model(name, seed=seed).fit(full_df)
        pred_test = final_model.predict(test_fit)
    else:
        final_builder = FeatureBuilder(seed=seed, fit_text=(mode != "meta")).fit(full_df)
        final_model = make_model(name, seed=seed, **params)
        final_model.fit(
            final_builder.transform(full_df, mode),
            full_df["issue"].to_numpy(dtype=object),
        )
        pred_test = final_model.predict(final_builder.transform(test_fit, mode))

    # 文本单线只在自身子集的标签上算宏 F1（与阶段 2 口径一致）；
    # 全量模型用测试集完整标签集，跨模型比较时看 eval_subset 列。
    eval_labels = sorted(set(test_fit["issue"])) if text_only else list(labels)
    test_metrics = evaluate_predictions(
        test_fit["issue"].to_numpy(dtype=object),
        pred_test,
        labels=eval_labels,
        n_boot=n_boot,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0

    return {
        "model": name,
        "mode": mode or "rule",
        "eval_subset": eval_subset,
        "params": params,
        "val": val_metrics,
        "test": test_metrics,
        "seconds": round(elapsed, 2),
        "predictions": pred_test,
        "per_class": per_class_table(
            test_fit["issue"].to_numpy(dtype=object), pred_test, eval_labels
        ),
        "top_confusions": top_confusions(
            test_fit["issue"].to_numpy(dtype=object), pred_test, eval_labels
        ),
        "subgroups": [
            subgroup_report(
                test_fit["issue"].to_numpy(dtype=object),
                pred_test,
                test_fit["has_narrative"].to_numpy(dtype=bool),
                "有叙事",
                n_boot=min(n_boot, 300),
            ),
            subgroup_report(
                test_fit["issue"].to_numpy(dtype=object),
                pred_test,
                ~test_fit["has_narrative"].to_numpy(dtype=bool),
                "无叙事",
                n_boot=min(n_boot, 300),
            ),
        ],
    }


def run_suite(
    data_path: str,
    models: Sequence[str],
    sample: int = 200000,
    seed: int = 42,
    test_ratio: float = 0.2,
    val_ratio: float = 0.15,
    tune: bool = False,
    n_boot: int = 500,
    cache_dir: str = "data/cache",
) -> Dict:
    split = load_split(data_path, sample, seed, test_ratio, cache_dir)
    train_sub, val = temporal_validation_split(split["train"], val_ratio)
    train_df = complaints_to_frame(train_sub)
    val_df = complaints_to_frame(val)
    test_df = complaints_to_frame(split["test"])

    labels = sorted(set(test_df["issue"]))
    results = []
    pred_map = {}
    for name in models:
        print(f"[run] {name} ...", flush=True)
        result = run_one(
            name,
            train_df,
            val_df,
            test_df,
            labels,
            seed=seed,
            tune=tune,
            n_boot=n_boot,
        )
        if result["eval_subset"] == "full":
            pred_map[name] = result["predictions"]
        results.append(result)

    # 以 fusion_lr 为参照做配对 bootstrap；文本单线只覆盖子集，不参与。
    reference = None
    comparisons = []
    if pred_map:
        reference = "fusion_lr" if "fusion_lr" in pred_map else next(iter(pred_map))
        y_test = test_df["issue"].to_numpy(dtype=object)
        for name, pred in pred_map.items():
            if name == reference:
                continue
            comparisons.append(
                {
                    "model": name,
                    "vs": reference,
                    **paired_bootstrap_diff(
                        y_test, pred, pred_map[reference], labels, n_boot=n_boot, seed=seed
                    ),
                }
            )

    return {
        "config": {
            "data": data_path,
            "sample": sample,
            "seed": seed,
            "test_ratio": test_ratio,
            "val_ratio": val_ratio,
            "models": list(models),
            "tune": tune,
            "n_boot": n_boot,
        },
        "split": {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_test_text": int(test_df["has_narrative"].sum()),
            "n_labels": len(labels),
            "dedup": split["dedup"],
        },
        "results": results,
        "paired_vs": reference,
        "comparisons": comparisons,
    }


def save_results(payload: Dict, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    clean = dict(payload)
    clean["results"] = [
        {k: v for k, v in r.items() if k != "predictions"} for r in payload["results"]
    ]
    serializable = json.loads(json.dumps(clean, default=str))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def format_table(payload: Dict) -> str:
    lines = [
        "| 模型 | 子集 | 测试 n | 准确率 | 宏 F1 [95% CI] | 尾部宏 F1 | 秒 |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for r in payload["results"]:
        t = r["test"]
        ci = f"{t['macro_f1_ci95'][0]:.3f}–{t['macro_f1_ci95'][1]:.3f}"
        tail = "—" if t["macro_f1_tail"] is None else f"{t['macro_f1_tail']:.3f}"
        subset = "有叙事" if r.get("eval_subset") == "text" else "全量"
        lines.append(
            f"| {r['model']} | {subset} | {t['n']} | {t['accuracy']:.3f} | "
            f"{t['macro_f1']:.3f} [{ci}] | {tail} | {r['seconds']:.1f} |"
        )
    return "\n".join(lines)