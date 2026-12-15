# -*- coding: utf-8 -*-
"""batch_full.py — 全量投诉的流式批量推理（阶段 4 全量跑通）。

设计要点
--------
1. 8.9 GB 的 complaints.csv 不能整体载入：用 src.parser 的流式解析逐行读，
   凑满 --chunk-size（默认 50,000）条有效记录才做一次特征变换与推理。
2. 不复制一份推理逻辑：校验走 src.service.normalize()，特征走
   FeatureBuilder.transform(..., "fusion")，打概率走 model.predict_proba()，
   与 HTTP/CLI 是同一条链路；唯一区别是把逐条循环换成整块矩阵运算。
3. 指标在流上累加，不保存 16.5M 行的逐条结果：用「预测类 × 真实类」的计数矩阵
   累加，最后一次性算 accuracy 与宏 F1；内存占用与数据量无关。
4. 任何一行坏数据都记账（bad_reasons），不静默跳过。

用法
----
    python -m scripts.batch_full --limit 1000000          # 小批试跑
    python -m scripts.batch_full                          # 全量 16.5M
    python -m scripts.batch_full --limit 200000 --collect-cases 40
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import META_COLS, complaints_to_frame  # noqa: E402
from src.parser import UNKNOWN, ParseStats, parse_complaints  # noqa: E402
from src.service import InputError, Predictor, normalize  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "raw" / "complaints_full.csv"
DEFAULT_BUNDLE = ROOT / "models" / "phase4" / "fusion_lr-v1.joblib"
DEFAULT_OUT = ROOT / "results" / "phase4" / "full_data_eval.json"
CACHE_SPLIT = ROOT / "data" / "cache" / "split_200000_42_0.2_3fa4a185e4cc.pkl"

# 混淆矩阵的真实类维度上限：全量里出现过的 issue 种类数（历史口径约 200+）
K_MAX = 4096


def _v(x: str) -> str:
    """UNKNOWN 是内部占位符，不能当真实取值塞回 normalize()。"""
    return "" if x == UNKNOWN else x


def _payload(c) -> Dict[str, str]:
    return {
        "narrative": c.narrative or "",
        "product": _v(c.product),
        "sub_product": _v(c.sub_product),
        "company": _v(c.company),
        "state": _v(c.state),
        "submitted_via": _v(c.submitted_via),
        "tags": _v(c.tags),
        "zip_code": _v(c.zip_code),
    }


def _frame(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in META_COLS:
        df[col] = df[col].astype(str)
    df["narrative"] = df["narrative"].astype(str)
    df["has_narrative"] = df["has_narrative"].astype(bool)
    return df


class Accum:
    """流式累加器：分类计数 + 混淆矩阵 + 分块审计。"""

    def __init__(self, model_classes: List[str], tau: float, known_products: set):
        self.classes = model_classes
        self.cls_idx = {c: i for i, c in enumerate(model_classes)}
        self.tau = tau
        self.known_products = known_products
        self.conf = np.zeros((len(model_classes), K_MAX), dtype=np.int64)
        self.true_vocab: Dict[str, int] = {}
        self.n_valid = 0
        self.pred_counts: Counter = Counter()
        self.true_counts: Counter = Counter()
        self.product_counts: Counter = Counter()
        self.n_abstain = 0
        self.n_ood = 0
        self.n_low = 0
        self.n_correct = 0
        self.n_correct_answered = 0
        self.n_answered = 0
        self.conf_sum = 0.0
        self.chunks: List[Dict[str, Any]] = []

    def update(self, df: pd.DataFrame, proba: np.ndarray, known_products: set) -> None:
        n = len(df)
        order = np.argsort(-proba, axis=1)[:, :3]
        top_idx = order[:, 0]
        top1 = np.asarray(self.classes)[top_idx]
        conf = proba[np.arange(n), top_idx]

        products = df["product"].to_numpy()
        ood = np.array([(p != UNKNOWN) and (p not in known_products) for p in products])
        low = conf < self.tau
        abstain = ood | low

        true = df["issue"].to_numpy()
        correct = top1 == true

        # 混淆矩阵：按 (预测类, 真实类) 累加
        for lab in set(true.tolist()):
            if lab not in self.true_vocab:
                self.true_vocab[lab] = len(self.true_vocab)
        true_idx = np.fromiter((self.true_vocab[t] for t in true), dtype=np.int64, count=n)
        self.conf += np.bincount(top_idx.astype(np.int64) * K_MAX + true_idx,
                                 minlength=len(self.classes) * K_MAX).reshape(len(self.classes), K_MAX)

        self.n_valid += n
        self.n_abstain += int(abstain.sum())
        self.n_ood += int(ood.sum())
        self.n_low += int(low.sum())
        self.n_correct += int(correct.sum())
        self.n_answered += int((~abstain).sum())
        self.n_correct_answered += int((correct & ~abstain).sum())
        self.conf_sum += float(conf.sum())
        self.pred_counts.update(top1.tolist())
        self.true_counts.update(true.tolist())
        self.product_counts.update(products.tolist())

    def f1_macro(self, labels: List[str]) -> Tuple[float, int]:
        """按给定标签集算宏 F1（不在真实类别词表里的标签按 0 计，与 sklearn 口径一致）。"""
        f1s = []
        for lab in labels:
            mi = self.cls_idx.get(lab)
            ti = self.true_vocab.get(lab)
            if mi is None or ti is None:
                f1s.append(0.0)
                continue
            tp = int(self.conf[mi, ti])
            pred_total = int(self.conf[mi, :].sum())
            true_total = int(self.conf[:, ti].sum())
            denom = pred_total + true_total
            f1s.append(2 * tp / denom if denom else 0.0)
        return float(np.mean(f1s)), len(labels)


def main() -> int:
    ap = argparse.ArgumentParser(description="全量投诉批量推理")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--limit", type=int, default=0, help="只读前 N 行原始记录（0 = 全量）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--collect-cases", type=int, default=0, help="每类最多收集多少个候选案例")
    ap.add_argument("--cases-out", default=str(ROOT / "results" / "phase4" / "full_case_candidates.json"))
    args = ap.parse_args()

    import psutil

    proc = psutil.Process()
    peak_mb = 0.0
    base_mb = proc.memory_info().rss / 1e6

    t0 = time.perf_counter()
    predictor = Predictor.load(args.bundle)
    t_load = time.perf_counter() - t0
    peak_mb = max(peak_mb, proc.memory_info().rss / 1e6)

    builder, model = predictor.builder, predictor.model
    classes = list(model.classes_)
    known_products = predictor.known_products
    accum = Accum(classes, predictor.tau, known_products)

    stats = ParseStats()
    bad_extra: Counter = Counter()
    rows: List[Dict[str, Any]] = []
    raw_seen = 0
    chunk_no = 0
    t_start = time.perf_counter()

    # 案例候选（可选）：只在做案例挖掘时开启，避免常驻大内存
    case_cap = args.collect_cases
    cases: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    case_counts: Counter = Counter()

    def flush(rows: List[Dict[str, Any]], chunk_seconds_start: Optional[float] = None) -> float:
        nonlocal chunk_no, peak_mb
        if not rows:
            return 0.0
        tc = time.perf_counter()
        chunk_no += 1
        df = _frame(rows)
        X = builder.transform(df, "fusion")
        proba = model.predict_proba(X)
        accum.update(df, proba, known_products)
        dt = time.perf_counter() - tc
        mem = proc.memory_info().rss / 1e6
        peak_mb = max(peak_mb, mem)
        if len(accum.chunks) < 5:
            accum.chunks.append({
                "chunk": chunk_no, "rows": len(rows), "seconds": round(dt, 2),
                "rows_per_second": round(len(rows) / dt, 0), "rss_mb": round(mem, 0),
            })

        if case_cap:
            _collect_cases(df, proba, classes=classes, known_products=known_products,
                           tau=predictor.tau, cases=cases, counts=case_counts, cap=case_cap)
        return dt

    def ingest(limit: int) -> None:
        nonlocal rows, raw_seen, peak_mb
        for c in parse_complaints(args.data, stats):
            raw_seen += 1
            try:
                row = normalize(_payload(c))
            except InputError as exc:
                bad_extra[exc.code] += 1
                if limit and raw_seen >= limit:
                    break
                continue
            row.pop("warnings", None)
            row["issue"] = c.issue
            row["_cid"] = c.complaint_id
            row["_narrative_len"] = len(c.narrative or "")
            row["_product"] = c.product
            rows.append(row)
            if len(rows) >= args.chunk_size:
                flush(rows)
                rows = []
            if limit and raw_seen >= limit:
                break

    ingest(args.limit)
    if rows:
        flush(rows)
        rows = []
    elapsed = time.perf_counter() - t_start
    peak_mb = max(peak_mb, proc.memory_info().rss / 1e6)

    total_rows = stats.total_rows
    bad_total = stats.bad_rows + sum(bad_extra.values())
    valid_rows = accum.n_valid
    print(f"rows={total_rows:,} valid={valid_rows:,} bad={bad_total:,} "
          f"elapsed={elapsed:.0f}s ({valid_rows / max(elapsed, 1e-9):,.0f} valid/s)", flush=True)

    # ---- 评估标签空间
    test75: List[str] = []
    train_counts: Counter = Counter()
    if CACHE_SPLIT.exists():
        import joblib
        split = joblib.load(CACHE_SPLIT)
        test75 = sorted({c.issue for c in split["test"]})
        train_counts = Counter(c.issue for c in split["train"])

    acc = accum.n_correct / max(valid_rows, 1)
    f1_166, n166 = accum.f1_macro(sorted(set(classes)))
    f1_75 = f1_75_n = None
    if test75:
        f1_75, f1_75_n = accum.f1_macro(test75)
    outside_75 = None
    if test75:
        s75 = set(test75)
        outside_75 = sum(v for k, v in accum.pred_counts.items() if k not in s75) / max(valid_rows, 1)
    true_outside_75 = None
    if test75:
        s75 = set(test75)
        true_outside_75 = sum(v for k, v in accum.true_counts.items() if k not in s75) / max(valid_rows, 1)

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_version": predictor.version,
        "model_classes": len(classes),
        "tau": predictor.tau,
        "data": {
            "path": str(args.data),
            "limit": args.limit or None,
            "full": args.limit == 0,
            "chunk_size": args.chunk_size,
            "total_rows": int(total_rows),
            "valid_rows": int(valid_rows),
            "bad_rows": int(bad_total),
            "bad_reasons": {**dict(stats.bad_reasons), **dict(bad_extra)},
        },
        "timing": {
            "load_seconds": round(t_load, 2),
            "elapsed_seconds": round(elapsed, 2),
            "rows_per_second": round(valid_rows / max(elapsed, 1e-9), 1),
            "total_rows_per_second": round(total_rows / max(elapsed, 1e-9), 1),
            "peak_memory_mb": round(peak_mb, 1),
            "baseline_memory_mb": round(base_mb, 1),
            "chunks": accum.chunks,
        },
        "metrics": {
            "accuracy": round(acc, 4),
            "macro_f1_model_classes": round(f1_166, 4),
            "n_model_classes": n166,
            "macro_f1_test75": None if f1_75 is None else round(f1_75, 4),
            "label_space_note": "模型输出 166 类；macro_f1_test75 用阶段 3 测试集出现的 75 类计分，"
                                "预测落在 75 类之外一律计错",
        },
        "abstention": {
            "abstention_rate": round(accum.n_abstain / max(valid_rows, 1), 4),
            "out_of_domain_product_rate": round(accum.n_ood / max(valid_rows, 1), 4),
            "low_confidence_rate": round(accum.n_low / max(valid_rows, 1), 4),
            "accuracy_when_answered": round(accum.n_correct_answered / max(accum.n_answered, 1), 4),
            "n_answered": int(accum.n_answered),
            "n_abstained": int(accum.n_abstain),
        },
        "outside_75": {
            "prediction_outside_75_rate": None if outside_75 is None else round(outside_75, 4),
            "true_issue_outside_75_rate": None if true_outside_75 is None else round(true_outside_75, 4),
            "n_pred_labels": len(accum.pred_counts),
            "n_true_labels": len(accum.true_counts),
        },
        "distribution": {
            "pred_top": accum.pred_counts.most_common(30),
            "true_top": accum.true_counts.most_common(30),
            "train_top": train_counts.most_common(30),
            "products": accum.product_counts.most_common(30),
            "unseen_products": sorted(set(accum.product_counts) - known_products),
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if case_cap:
        Path(args.cases_out).write_text(
            json.dumps({k: v for k, v in cases.items()}, ensure_ascii=False, indent=1),
            encoding="utf-8")
    print("saved", out, "acc=%.4f f1_166=%.4f f1_75=%s" % (acc, f1_166, f1_75), flush=True)
    return 0


def _collect_cases(df: pd.DataFrame, proba: np.ndarray, *, classes: List[str],
                   known_products: set, tau: float,
                   cases: Dict[str, List[Dict[str, Any]]], counts: Counter,
                   cap: int) -> None:
    """在流上挑候选案例：困难但判对 / 尾部类 top-3 命中 / 高置信判错 / 弃权挡住错。

    每类用蓄水池抽样保留 cap 条，避免只留下文件开头的样本。
    """
    cls = np.asarray(classes)
    order = np.argsort(-proba, axis=1)[:, :3]
    n = len(df)
    idx = np.arange(n)
    top1 = cls[order[:, 0]]
    conf = proba[idx, order[:, 0]]
    gap = conf - proba[idx, order[:, 1]]
    top3_hit = (cls[order] == df["issue"].to_numpy()[:, None]).any(axis=1)
    true = df["issue"].to_numpy()
    products = df["product"].to_numpy()
    narr_len = df["_narrative_len"].to_numpy()
    ood = np.array([(p != UNKNOWN) and (p not in known_products) for p in products])
    abstain = ood | (conf < tau)
    correct = top1 == true

    def rec(i: int) -> Dict[str, Any]:
        return {
            "complaint_id": str(df["_cid"].iat[i]),
            "product": str(df["product"].iat[i]),
            "state": str(df["state"].iat[i]),
            "has_narrative": bool(df["has_narrative"].iat[i]),
            "narrative_chars": int(narr_len[i]),
            "narrative_head": str(df["narrative"].iat[i])[:160],
            "true": str(true[i]),
            "pred": str(top1[i]),
            "confidence": round(float(conf[i]), 4),
            "top3": [{"label": str(cls[order[i, k]]), "p": round(float(proba[i, order[i, k]]), 4)}
                     for k in range(3)],
            "abstained": bool(abstain[i]),
        }

    masks = {
        "hard_ambiguous_correct": correct & ~abstain & (gap < 0.03) & (narr_len > 200),
        "meta_only_correct": correct & ~abstain & (narr_len == 0) & (conf >= 0.35),
        "tail_top3_hit": (~correct) & (~abstain) & top3_hit,
        "high_conf_wrong": (~correct) & ~abstain & (conf >= 0.55),
        "abstained_would_be_wrong": abstain & (~correct),
    }
    for kind, mask in masks.items():
        for i in idx[mask]:
            k = int(i)
            counts[kind] += 1
            bucket = cases[kind]
            if len(bucket) < cap:
                bucket.append(rec(k))
            else:
                j = int(np.random.randint(0, counts[kind]))
                if j < cap:
                    bucket[j] = rec(k)


if __name__ == "__main__":
    raise SystemExit(main())
