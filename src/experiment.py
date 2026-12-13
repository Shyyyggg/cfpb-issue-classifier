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

import hashlib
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
from .models import ABLATION_OF, MODEL_MODES, LR_MODELS, make_model
from .parser import Complaint
from .sampler import reservoir_sample
from .split import dedup_consumer, temporal_split

LR_GRID = [
    {"C": 0.5, "class_weight": "balanced"},
    {"C": 1.0, "class_weight": "balanced"},
    {"C": 2.0, "class_weight": "balanced"},
    {"C": 1.0, "class_weight": None},
]


def data_fingerprint(data_path: str) -> str:
    """数据源指纹：绝对路径 + 字节数 + mtime，用于隔离不同文件的缓存。

    只靠 sample 数做键是有坑的：用 sample.csv 跑 --sample 200000 会写一个
    名为 split_200000_*.pkl 的缓存，之后换成真 complaints.csv 跑同样的参数
    会命中这份 5000 行的假缓存，而且完全静默。
    """
    p = Path(data_path).resolve()
    st = p.stat()
    raw = f"{p}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def load_split(
    data_path: str,
    sample: int = 200000,
    seed: int = 42,
    test_ratio: float = 0.2,
    cache_dir: str = "data/cache",
    cut_date: Optional[str] = None,
) -> Dict:
    """返回 {train, test, stats, dedup}；缓存避免每次重扫 8.9GB CSV。"""
    fp = data_fingerprint(data_path)
    # 缓存键必须带切分方式：固定日期切分与按比例切分是两份不同的数据，
    # 共用一个键会让第二次运行静默拿到上一次的 split。
    suffix = f"cut{cut_date}" if cut_date else f"{test_ratio}"
    cache = Path(cache_dir) / f"split_{sample}_{seed}_{suffix}_{fp}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            payload = pickle.load(f)
        # 老缓存可能没有指纹字段；有就必须对得上，否则宁可重扫
        cached_fp = payload.get("config", {}).get("data_fp")
        if cached_fp is None or cached_fp == fp:
            return payload

    complaints, stats = reservoir_sample(data_path, sample, seed)
    deduped, dup_count = dedup_consumer(complaints)
    train, test = temporal_split(deduped, test_ratio, cut_date=cut_date)
    payload = {
        "train": train,
        "test": test,
        "stats": stats,
        "dedup": {"before": len(complaints), "after": len(deduped), "removed": dup_count},
        "config": {
            "sample": sample,
            "seed": seed,
            "test_ratio": test_ratio,
            "cut_date": cut_date,
            "data_path": str(Path(data_path).resolve()),
            "data_fp": fp,
        },
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(payload, f)
    return payload


def load_cached_split(cache_path: str | Path) -> Dict:
    """直接从缓存 pkl 载入固定 split。

    原始 8.9GB CSV 不随仓库分发（体积与许可），复现时只要有缓存就能跑；
    缓存由 `load_split()` 首次运行时生成，键里带数据指纹，不会被别的样本覆盖。
    """
    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"找不到 split 缓存：{cache_path}，请先跑 load_split() 生成")
    with open(cache_path, "rb") as f:
        return pickle.load(f)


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
    fixed_params: Optional[Dict] = None,
) -> Dict:
    """跑一个模型。

    fixed_params 非空时表示这是消融模型：**不做任何选参**，直接用基准模型
    传下来的超参。消融协议要求「同一模型、同一超参、全量测试、同一次运行」，
    自己再调一轮参会让 Δ 混入调参差异。
    """
    mode = MODEL_MODES.get(name)
    ablation_of = ABLATION_OF.get(name)
    params: Dict = dict(fixed_params) if fixed_params is not None else {}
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
        model = make_model(name, seed=seed, **params)
        model.fit(X_tr, y_tr)
        pred_val = model.predict(builder.transform(val_fit, mode))

        if tune and name in LR_MODELS and fixed_params is None:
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

    if fixed_params is not None:
        params_from = ablation_of or "fixed"
    elif params:
        params_from = "val_grid"
    else:
        params_from = "default"

    return {
        "model": name,
        "mode": mode or "rule",
        "eval_subset": eval_subset,
        "params": params,
        "params_from": params_from,
        "ablation_of": ablation_of,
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


def order_models(models: Sequence[str]) -> List[str]:
    """把消融模型排到它的基准模型之后；基准模型缺失时自动补进来。

    A3 必须与 A0 在**同一次运行**里选参并对比，所以不允许单独跑 fusion_no_h_lr
    再和另一次运行的 fusion_lr 拼表——那样 split、选参、随机数都可能不同。
    """
    ordered: List[str] = []
    added: List[str] = []
    for name in models:
        base = ABLATION_OF.get(name)
        if base and base not in ordered:
            ordered.append(base)
            added.append(base)
        if name not in ordered:
            ordered.append(name)
    for base in added:
        print(
            f"[note] 消融模型需要基准模型 {base} 在同一运行内提供超参，已自动加入",
            flush=True,
        )
    return ordered


def check_ablation_protocol(payload: Dict) -> List[Dict]:
    """校验消融对比是否满足协议，不满足就抛错（不许带缺陷交付）。

    四条硬约束：
      1. 同名模型：消融模型与基准模型同为逻辑回归（`ablation_of` 指向同一基准）
      2. 同一超参：两者 params 完全相等，且消融模型不是自己调出来的
      3. 全量测试：两者 eval_subset 都是 full，测试 n 与标签集相同
      4. 分整体和子组：两者都带“有叙事 / 无叙事”两个子组报告
    """
    by_name = {r["model"]: r for r in payload["results"]}
    checks: List[Dict] = []
    failures: List[str] = []

    for ablation, base in ABLATION_OF.items():
        if ablation not in by_name or base not in by_name:
            continue
        a, b = by_name[ablation], by_name[base]
        item = {
            "ablation": ablation,
            "base": base,
            "same_params": a["params"] == b["params"],
            "ablation_not_self_tuned": a.get("params_from") == base,
            "same_eval_subset_full": (
                a["eval_subset"] == "full" and b["eval_subset"] == "full"
            ),
            "same_test_n": a["test"]["n"] == b["test"]["n"],
            "same_test_labels": a["test"]["n_labels"] == b["test"]["n_labels"],
            "subgroups_reported": all(
                s.get("n", 0) > 0 for s in a.get("subgroups", [])
            )
            and all(s.get("n", 0) > 0 for s in b.get("subgroups", [])),
        }
        checks.append(item)
        for key, ok in item.items():
            if key in {"ablation", "base"}:
                continue
            if not ok:
                failures.append(f"{ablation} vs {base}: {key}=False")

    if failures:
        raise AssertionError(
            "消融协议校验失败，结果不可用于比较：\n  " + "\n  ".join(failures)
        )
    return checks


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
    cut_date: Optional[str] = None,
) -> Dict:
    split = load_split(data_path, sample, seed, test_ratio, cache_dir, cut_date=cut_date)
    train_sub, val = temporal_validation_split(split["train"], val_ratio)
    train_df = complaints_to_frame(train_sub)
    val_df = complaints_to_frame(val)
    test_df = complaints_to_frame(split["test"])

    labels = sorted(set(test_df["issue"]))
    ordered_models = order_models(models)
    results = []
    pred_map = {}
    params_by_name: Dict[str, Dict] = {}
    for name in ordered_models:
        base = ABLATION_OF.get(name)
        if base and base not in params_by_name:
            raise RuntimeError(
                f"{name} 需要基准模型 {base} 的超参，但 {base} 未在本轮运行中产出"
            )
        fixed_params = params_by_name[base] if base else None
        tag = f"（选参继承自 {base}）" if fixed_params is not None else ""
        print(f"[run] {name} ...{tag}", flush=True)
        result = run_one(
            name,
            train_df,
            val_df,
            test_df,
            labels,
            seed=seed,
            tune=tune,
            n_boot=n_boot,
            fixed_params=fixed_params,
        )
        params_by_name[name] = result["params"]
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

    payload = {
        "config": {
            "data": data_path,
            "sample": sample,
            "seed": seed,
            "test_ratio": test_ratio,
            "val_ratio": val_ratio,
            "models": list(models),
            "models_executed": ordered_models,
            "tune": tune,
            "n_boot": n_boot,
            "cut_date": cut_date,
        },
        "split": {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_test_text": int(test_df["has_narrative"].sum()),
            "n_labels": len(labels),
            "cut_date": cut_date,
            "test_start": str(test_df["date_received"].min()),
            "dedup": split["dedup"],
        },
        "results": results,
        "paired_vs": reference,
        "comparisons": comparisons,
    }
    # 消融协议自检：不满足「同名模型、同一超参、全量测试、子组报告」直接抛错
    payload["protocol"] = check_ablation_protocol(payload)
    return payload


def save_results(payload: Dict, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    clean = dict(payload)
    clean["results"] = [
        {k: v for k, v in r.items() if k != "predictions"} for r in payload["results"]
    ]
    serializable = json.loads(json.dumps(clean, default=str))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def _fmt(value, nd: int = 3) -> str:
    return "—" if value is None else f"{value:.{nd}f}"


def format_table(payload: Dict) -> str:
    """整体 + 子组一并打印：消融对比要能同时看到全量和有/无叙事两组。"""
    lines = [
        "| 模型 | 子集 | 测试 n | 准确率 | 宏 F1 [95% CI] | 尾部宏 F1 "
        "| 有叙事 宏F1 | 无叙事 宏F1 | 秒 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in payload["results"]:
        t = r["test"]
        ci = f"{t['macro_f1_ci95'][0]:.3f}–{t['macro_f1_ci95'][1]:.3f}"
        tail = _fmt(t["macro_f1_tail"])
        subs = {s["group"]: s for s in r.get("subgroups", [])}
        yes = _fmt((subs.get("有叙事") or {}).get("macro_f1"))
        no = _fmt((subs.get("无叙事") or {}).get("macro_f1"))
        name = r["model"] + ("（消融）" if r.get("ablation_of") else "")
        subset = "有叙事" if r.get("eval_subset") == "text" else "全量"
        lines.append(
            f"| {name} | {subset} | {t['n']} | {t['accuracy']:.3f} | "
            f"{t['macro_f1']:.3f} [{ci}] | {tail} | {yes} | {no} | {r['seconds']:.1f} |"
        )
    return "\n".join(lines)


def format_protocol(payload: Dict) -> str:
    """把消融协议自检结果打成一行一行的可核对结论。"""
    checks = payload.get("protocol") or []
    if not checks:
        return "（本次运行无消融模型，跳过协议校验）"
    out = []
    for c in checks:
        flags = [
            ("同名模型", c["ablation_not_self_tuned"]),
            ("同一超参", c["same_params"]),
            ("全量测试", c["same_eval_subset_full"] and c["same_test_n"]),
            ("同一标签集", c["same_test_labels"]),
            ("子组报告", c["subgroups_reported"]),
        ]
        detail = "，".join(f"{k}={'✓' if v else '✗'}" for k, v in flags)
        out.append(f"{c['ablation']} vs {c['base']}：{detail}")
    return "\n".join(out)