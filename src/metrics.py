# -*- coding: utf-8 -*-
"""
metrics.py — 阶段 3 统一评估：固定标签集、bootstrap 置信区间、子组与混淆分析。

阶段 2 的宏 F1 用 y_true ∪ y_pred 当分母，模型之间不可比。这里统一：
所有模型都在测试集真实出现的标签集 labels 上计算宏 F1，未预测到的类记 0。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def macro_f1_fixed(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> float:
    """固定标签集的宏 F1；labels 之外的预测不计入。"""
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=list(labels),
            average="macro",
            zero_division=0,
        )
    )


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """点估计 + 分层 bootstrap 95% CI + 尾部类宏 F1。"""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    labels = list(labels)

    acc = float(accuracy_score(y_true, y_pred))
    macro = macro_f1_fixed(y_true, y_pred, labels)

    counts = {lab: int((y_true == lab).sum()) for lab in labels}
    tail_labels = [lab for lab in labels if counts[lab] >= 10]
    macro_tail = (
        macro_f1_fixed(y_true, y_pred, tail_labels) if len(tail_labels) >= 2 else float("nan")
    )

    ci = macro_f1_ci(y_true, y_pred, labels, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(y_true)),
        "n_labels": len(labels),
        "n_tail_labels": len(tail_labels),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro, 4),
        "macro_f1_ci95": [round(ci[0], 4), round(ci[1], 4)],
        "macro_f1_tail": None if np.isnan(macro_tail) else round(macro_tail, 4),
        "weighted_f1": round(
            float(
                f1_score(
                    y_true, y_pred, labels=labels, average="weighted", zero_division=0
                )
            ),
            4,
        ),
    }


def _stratified_indices(y: np.ndarray, labels: Sequence[str], rng: np.random.Generator):
    parts = []
    for lab in labels:
        pos = np.flatnonzero(y == lab)
        if pos.size:
            parts.append(rng.choice(pos, size=pos.size, replace=True))
    return np.concatenate(parts)


def macro_f1_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple:
    """分层 bootstrap 的 95% 百分位区间。"""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    labels = list(labels)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = _stratified_indices(y_true, labels, rng)
        values.append(macro_f1_fixed(y_true[idx], y_pred[idx], labels))
    return tuple(np.percentile(values, [2.5, 97.5]))


def paired_bootstrap_diff(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    labels: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """两个模型宏 F1 差值的配对 bootstrap（a - b）。"""
    y_true = np.asarray(y_true, dtype=object)
    pred_a = np.asarray(pred_a, dtype=object)
    pred_b = np.asarray(pred_b, dtype=object)
    labels = list(labels)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = _stratified_indices(y_true, labels, rng)
        diffs.append(
            macro_f1_fixed(y_true[idx], pred_a[idx], labels)
            - macro_f1_fixed(y_true[idx], pred_b[idx], labels)
        )
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return {
        "diff": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided": round(min(p, 1.0), 4),
        "significant": bool(lo > 0 or hi < 0),
    }


def per_class_table(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> List[Dict]:
    rows = []
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        support = sum(1 for t in y_true if t == lab)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "label": lab,
                "support": support,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
    return sorted(rows, key=lambda r: (-r["support"], r["label"]))


def subgroup_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    mask: Sequence[bool],
    name: str,
    labels: Sequence[str] | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict:
    """子组指标；默认用该子组真实出现的标签，避免空类稀释。"""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return {"group": name, "n": 0}
    sub_labels = labels or sorted(set(y_true[mask]))
    result = evaluate_predictions(
        y_true[mask], y_pred[mask], sub_labels, n_boot=n_boot, seed=seed
    )
    result["group"] = name
    return result


def top_confusions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    top: int = 20,
) -> List[Dict]:
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    pairs = []
    for i, true_lab in enumerate(labels):
        for j, pred_lab in enumerate(labels):
            if i == j:
                continue
            count = int(cm[i, j])
            if count:
                pairs.append({"true": true_lab, "pred": pred_lab, "count": count})
    return sorted(pairs, key=lambda r: -r["count"])[:top]