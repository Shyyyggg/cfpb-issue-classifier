# -*- coding: utf-8 -*-
"""batch_full_a3.py — 用 A3（fusion_no_h_lr）流式跑完全量投诉。

用法：
    python -m scripts.batch_full_a3 --limit 10000 --out results/phase4/smoke_a3.json
    python -m scripts.batch_full_a3 --limit 1000000 --out results/phase4/trial_1m_a3.json
    python -m scripts.batch_full_a3 --out results/phase4/full_data_eval_a3.json

特征模式与 τ 均从 model_config.json 读取，不在这里硬编码。每 50,000 条有效
记录一批：normalize() -> FeatureBuilder.transform(mode) -> predict_proba()
-> top-3 / 弃权。只累加计数与混淆矩阵，不保存逐条预测，内存不随数据量增长。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import META_COLS  # noqa: E402
from src.parser import UNKNOWN, ParseStats, parse_complaints  # noqa: E402
from src.service import InputError, Predictor, normalize  # noqa: E402

DEFAULT_DATA = Path(r"D:/QQ/complaints.csv/complaints.csv")
DEFAULT_CONFIG = ROOT / "models/phase4/model_config.json"
DEFAULT_OUT = ROOT / "results/phase4/full_data_eval_a3.json"
CACHE_SPLIT = ROOT / "data/cache/split_200000_42_0.2_3fa4a185e4cc.pkl"
K_MAX = 4096


def _v(x: str) -> str:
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


class Segment:
    """一个评估切片（全体／有叙事／无叙事）的在线累加器。"""

    def __init__(self, classes: List[str]) -> None:
        self.classes = classes
        self.cls_idx = {c: i for i, c in enumerate(classes)}
        self.conf = np.zeros((len(classes), K_MAX), dtype=np.int64)
        self.true_vocab: Dict[str, int] = {}
        self.n = 0
        self.n_answered = 0
        self.n_correct = 0
        self.n_correct_answered = 0
        self.n_top3 = 0
        self.n_low = 0
        self.n_ood = 0
        self.n_abstain = 0
        self.conf_sum = 0.0
        self.pred_counts: Counter = Counter()
        self.true_counts: Counter = Counter()

    def update(self, top_idx, top3_hit, correct, abstain, ood, low, conf,
               true_labels: np.ndarray) -> None:
        n = len(true_labels)
        if n == 0:
            return
        for lab in set(true_labels.tolist()):
            if lab not in self.true_vocab:
                self.true_vocab[lab] = len(self.true_vocab)
        tid = np.fromiter((self.true_vocab[t] for t in true_labels), dtype=np.int64, count=n)
        self.conf += np.bincount(top_idx.astype(np.int64) * K_MAX + tid,
                                 minlength=len(self.classes) * K_MAX).reshape(len(self.classes), K_MAX)
        self.n += n
        self.n_answered += int((~abstain).sum())
        self.n_abstain += int(abstain.sum())
        self.n_low += int(low.sum())
        self.n_ood += int(ood.sum())
        self.n_correct += int(correct.sum())
        self.n_correct_answered += int((correct & ~abstain).sum())
        self.n_top3 += int(top3_hit.sum())
        self.conf_sum += float(conf.sum())
        names = np.asarray(self.classes, dtype=object)
        self.pred_counts.update(names[top_idx].tolist())
        self.true_counts.update(true_labels.tolist())

    def f1_macro(self, labels: List[str]) -> float:
        if not labels:
            return 0.0
        f1s = []
        for lab in labels:
            mi, ti = self.cls_idx.get(lab), self.true_vocab.get(lab)
            if mi is None or ti is None:
                f1s.append(0.0)
                continue
            tp = int(self.conf[mi, ti])
            denom = int(self.conf[mi, :].sum()) + int(self.conf[:, ti].sum())
            f1s.append(2 * tp / denom if denom else 0.0)
        return float(np.mean(f1s))

    def summary(self, labels75: List[str], labels166: List[str], total_n: int) -> Dict[str, Any]:
        n = self.n
        return {
            "n": int(n), "share": round(n / max(total_n, 1), 4),
            "n_answered": int(self.n_answered), "n_abstained": int(self.n_abstain),
            "n_low_confidence": int(self.n_low), "n_out_of_domain": int(self.n_ood),
            "coverage": round(self.n_answered / max(n, 1), 4),
            "abstention_rate": round(self.n_abstain / max(n, 1), 4),
            "accuracy": round(self.n_correct / max(n, 1), 4),
            "accuracy_when_answered": round(self.n_correct_answered / max(self.n_answered, 1), 4),
            "top3_hit_rate": round(self.n_top3 / max(n, 1), 4),
            "macro_f1_75": round(self.f1_macro(labels75), 4),
            "macro_f1_166": round(self.f1_macro(labels166), 4),
            "mean_confidence": round(self.conf_sum / max(n, 1), 4),
        }


class CaseCollector:
    """按随机优先级为每类保留固定数量的真实候选（向量化、均匀、可复现）。"""

    KINDS = ("low_conf_correct", "tail_tiny_support_correct",
             "no_narrative_or_short_correct", "high_conf_wrong")

    def __init__(self, cap: int, supports: Dict[str, int], seed: int = 42) -> None:
        self.cap = cap
        self.supports = supports
        self.rng = np.random.default_rng(seed)
        self.pools: Dict[str, List[Dict[str, Any]]] = {k: [] for k in self.KINDS}

    def collect(self, df: pd.DataFrame, proba: np.ndarray, classes: List[str],
                tau: float, known_products: set) -> None:
        n = len(df)
        if n == 0 or self.cap <= 0:
            return
        order = np.argsort(-proba, axis=1)[:, :3]
        cls = np.asarray(classes, dtype=object)
        top_idx = order[:, 0]
        top1 = cls[top_idx]
        conf = proba[np.arange(n), top_idx]
        gap = conf - proba[np.arange(n), order[:, 1]]
        true = df["issue"].to_numpy()
        products = df["product"].to_numpy()
        nlen = df["_narr_len"].to_numpy()
        ood = np.array([(p != UNKNOWN) and (p not in known_products) for p in products])
        low = conf < tau
        abstain = ood | low
        correct = top1 == true
        top3_hit = (cls[order] == true[:, None]).any(axis=1)
        sup = np.array([self.supports.get(str(x), 0) for x in top1], dtype=int)
        masks = {
            "low_conf_correct": correct & ~abstain & (nlen >= 100) & (conf < tau + 0.03),
            "tail_tiny_support_correct": correct & ~abstain & (sup <= 80) & (nlen >= 100),
            "no_narrative_or_short_correct": correct & ~abstain & (nlen <= 120),
            "high_conf_wrong": (~correct) & ~abstain & (conf >= 0.60) & top3_hit,
        }
        for kind, mask in masks.items():
            ids = np.flatnonzero(mask)
            if len(ids) == 0:
                continue
            score = self.rng.random(len(ids))
            take = min(self.cap, len(ids))
            chosen = ids[np.argpartition(score, take - 1)[:take]]
            bucket = self.pools[kind]
            picks = []
            for i in chosen:
                i = int(i)
                picks.append({
                    "kind": kind,
                    "complaint_id": str(df["_cid"].iat[i]),
                    "product": str(products[i]),
                    "sub_product": str(df["sub_product"].iat[i]),
                    "company": str(df["company"].iat[i]),
                    "state": str(df["state"].iat[i]),
                    "has_narrative": bool(nlen[i] > 0),
                    "narrative_chars": int(nlen[i]),
                    "narrative": str(df["narrative"].iat[i]),
                    "true": str(true[i]), "pred": str(top1[i]),
                    "confidence": round(float(conf[i]), 4),
                    "gap": round(float(gap[i]), 4),
                    "support_pred_in_train": int(sup[i]),
                    "top3": [{"label": str(cls[order[i, k]]),
                              "probability": round(float(proba[i, order[i, k]]), 4)} for k in range(3)],
                    "priority": float(self.rng.random()),
                })
            # 每个类别按固定随机优先级保留 cap 条；合并后截断，得到与块顺序无关的样本
            bucket.extend(picks)
            bucket.sort(key=lambda r: r["priority"])
            del bucket[self.cap:]


def _stability_hash(d: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser(description="A3 全量流式批处理")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--bundle", default=None, help="默认读取 model_config 的 artifact")
    ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--limit", type=int, default=0, help="只读前 N 条原始记录；0=全量")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cases-out", default=str(ROOT / "results/phase4/case_pool_a3.json"))
    ap.add_argument("--case-cap", type=int, default=30)
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    mode = config["feature_mode"]
    tau = float(config["abstention"]["tau"])
    bundle_path = Path(args.bundle) if args.bundle else ROOT / config["artifact"]
    artifact_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    if config.get("artifact_sha256") and artifact_sha != config["artifact_sha256"]:
        raise ValueError("bundle sha256 与 model_config 不一致")
    if config["model_version"] != "fusion_no_h_lr-v1":
        raise ValueError(f"本脚本只允许 A3，收到 {config['model_version']}")

    import psutil
    proc = psutil.Process()
    peak_mb = proc.memory_info().rss / 1e6

    t0 = time.perf_counter()
    predictor = Predictor.load(bundle_path)
    load_seconds = time.perf_counter() - t0
    if predictor.feature_mode != mode or abs(predictor.tau - tau) > 1e-12:
        raise ValueError("bundle 的 feature_mode/tau 与 model_config 不一致")
    peak_mb = max(peak_mb, proc.memory_info().rss / 1e6)

    builder, model = predictor.builder, predictor.model
    classes = [str(x) for x in model.classes_]
    known_products = predictor.known_products

    labels75: List[str] = []
    supports: Counter = Counter()
    if CACHE_SPLIT.exists():
        split = joblib.load(CACHE_SPLIT)
        labels75 = sorted({c.issue for c in split["test"]})
        supports = Counter(c.issue for c in split["train"])
    labels166 = sorted(set(classes))

    overall = Segment(classes)
    with_narr = Segment(classes)
    without_narr = Segment(classes)
    collector = CaseCollector(args.case_cap, dict(supports), seed=42)

    stats = ParseStats()
    bad_extra: Counter = Counter()
    chunks_meta: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    raw_seen = 0
    chunk_no = 0
    t_start = time.perf_counter()

    def flush() -> None:
        nonlocal rows, chunk_no, peak_mb
        if not rows:
            return
        tc = time.perf_counter()
        chunk_no += 1
        df = _frame(rows)
        X = builder.transform(df, mode)
        proba = model.predict_proba(X)
        order = np.argsort(-proba, axis=1)[:, :3]
        top_idx = order[:, 0]
        top1 = np.asarray(classes, dtype=object)[top_idx]
        top3_hit = (np.asarray(classes, dtype=object)[order] == df["issue"].to_numpy()[:, None]).any(axis=1)
        conf = proba[np.arange(len(df)), top_idx]
        products = df["product"].to_numpy()
        ood = np.array([(p != UNKNOWN) and (p not in known_products) for p in products])
        low = conf < tau
        abstain = ood | low
        true = df["issue"].to_numpy()
        correct = top1 == true

        overall.update(top_idx, top3_hit, correct, abstain, ood, low, conf, true)
        has_n = df["has_narrative"].to_numpy(dtype=bool)
        for seg, mask in ((with_narr, has_n), (without_narr, ~has_n)):
            if mask.any():
                seg.update(top_idx[mask], top3_hit[mask], correct[mask], abstain[mask],
                           ood[mask], low[mask], conf[mask], true[mask])
        if args.case_cap:
            collector.collect(df, proba, classes, tau, known_products)
        dt = time.perf_counter() - tc
        mem = proc.memory_info().rss / 1e6
        peak_mb = max(peak_mb, mem)
        if len(chunks_meta) < 5:
            chunks_meta.append({
                "chunk": chunk_no, "rows": len(df), "seconds": round(dt, 2),
                "rows_per_second": round(len(df) / max(dt, 1e-9), 1),
                "rss_mb": round(mem, 1),
            })
        rows = []

    for c in parse_complaints(args.data, stats):
        raw_seen += 1
        try:
            row = normalize(_payload(c))
        except InputError as exc:
            bad_extra[exc.code] += 1
            if args.limit and raw_seen >= args.limit:
                break
            continue
        row.pop("warnings", None)
        row["issue"] = c.issue
        row["_cid"] = c.complaint_id
        row["_narr_len"] = len(c.narrative or "")
        rows.append(row)
        if len(rows) >= args.chunk_size:
            flush()
        if args.limit and raw_seen >= args.limit:
            break
    flush()
    elapsed = time.perf_counter() - t_start
    peak_mb = max(peak_mb, proc.memory_info().rss / 1e6)

    total_rows = int(stats.total_rows)
    valid_rows = int(overall.n)
    bad_total = int(stats.bad_rows + sum(bad_extra.values()))
    bad_reasons = {**dict(stats.bad_reasons), **dict(bad_extra)}
    assert total_rows == valid_rows + bad_total or args.limit, (total_rows, valid_rows, bad_total)
    assert total_rows == raw_seen or not args.limit

    n_pred_out75 = sum(v for k, v in overall.pred_counts.items() if k not in set(labels75))
    n_true_out75 = sum(v for k, v in overall.true_counts.items() if k not in set(labels75))
    top20 = [{"label": k, "n": int(v), "share": round(v / max(valid_rows, 1), 4)}
             for k, v in overall.pred_counts.most_common(20)]
    by_narrative = {
        "with_narrative": with_narr.summary(labels75, labels166, valid_rows),
        "without_narrative": without_narr.summary(labels75, labels166, valid_rows),
    }
    out_of_domain = {
        "n": int(overall.n_ood), "rate": round(overall.n_ood / max(valid_rows, 1), 6),
        "low_confidence_n": int(overall.n_low), "both_n": int(overall.n_low + overall.n_ood - overall.n_abstain),
        "note": "product 不在训练词表内则直接弃权；域外规则优先于阈值",
    }
    outside_75 = {
        "n_predictions_outside_75": int(n_pred_out75),
        "prediction_outside_75_rate": round(n_pred_out75 / max(valid_rows, 1), 4),
        "n_true_labels_outside_75": int(n_true_out75),
        "true_issue_outside_75_rate": round(n_true_out75 / max(valid_rows, 1), 4),
        "n_pred_labels": len(overall.pred_counts), "n_true_labels": len(overall.true_counts),
        "test75_labels": len(labels75),
    }

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_scope": "full" if args.limit == 0 else f"limit_{args.limit}",
        "model_version": predictor.version,
        "feature_mode": mode,
        "tau": tau,
        "n_model_classes": len(classes),
        "model_artifact": {
            "artifact": str(bundle_path.resolve().relative_to(ROOT)).replace("\\", "/"),
            "artifact_sha256": artifact_sha,
            "artifact_bytes": bundle_path.stat().st_size,
            "load_seconds": round(load_seconds, 3),
        },
        "config_stability_hash": _stability_hash({
            "model_version": predictor.version, "feature_mode": mode, "tau": tau,
            "n_classes": len(classes), "artifact_sha256": artifact_sha,
        }),
        "data": {
            "path": str(args.data), "limit": args.limit or None, "chunk_size": args.chunk_size,
            "total_rows": total_rows, "valid_rows": valid_rows, "bad_rows": bad_total,
            "bad_reasons": bad_reasons,
        },
        # 用户要求的平铺字段
        "total_rows": total_rows, "valid_rows": valid_rows, "bad_rows": bad_total,
        "bad_reasons": bad_reasons,
        "elapsed_seconds": round(elapsed, 2),
        "rows_per_second": round(valid_rows / max(elapsed, 1e-9), 1),
        "peak_memory_mb": round(peak_mb, 1),
        "accuracy": round(overall.n_correct / max(valid_rows, 1), 4),
        "macro_f1_75": round(overall.f1_macro(labels75), 4),
        "macro_f1_166": round(overall.f1_macro(labels166), 4),
        "coverage": round(overall.n_answered / max(valid_rows, 1), 4),
        "abstention_rate": round(overall.n_abstain / max(valid_rows, 1), 4),
        "by_narrative": by_narrative,
        "out_of_domain": out_of_domain,
        "outside_75": outside_75,
        "top20_predictions": top20,
        "first5_chunks": chunks_meta,
        # 补充口径
        "metrics": {
            "accuracy": round(overall.n_correct / max(valid_rows, 1), 4),
            "accuracy_when_answered": round(overall.n_correct_answered / max(overall.n_answered, 1), 4),
            "top3_hit_rate": round(overall.n_top3 / max(valid_rows, 1), 4),
            "macro_f1_75": round(overall.f1_macro(labels75), 4),
            "macro_f1_166": round(overall.f1_macro(labels166), 4),
            "coverage": round(overall.n_answered / max(valid_rows, 1), 4),
            "abstention_rate": round(overall.n_abstain / max(valid_rows, 1), 4),
            "n_answered": int(overall.n_answered), "n_abstained": int(overall.n_abstain),
            "n_low_confidence": int(overall.n_low), "n_out_of_domain": int(overall.n_ood),
            "mean_confidence": round(overall.conf_sum / max(valid_rows, 1), 4),
        },
        "timing": {
            "load_seconds": round(load_seconds, 3), "elapsed_seconds": round(elapsed, 2),
            "rows_per_second": round(valid_rows / max(elapsed, 1e-9), 1),
            "total_rows_per_second": round(total_rows / max(elapsed, 1e-9), 1),
            "peak_memory_mb": round(peak_mb, 1), "first5_chunks": chunks_meta,
        },
        "true_top20": [{"label": k, "n": int(v), "share": round(v / max(valid_rows, 1), 4)}
                       for k, v in overall.true_counts.most_common(20)],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.case_cap:
        cp = Path(args.cases_out)
        cp.write_text(json.dumps({k: sorted(v, key=lambda r: r["priority"])
                                  for k, v in collector.pools.items()},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[A3/{result['data_scope']}] total={total_rows:,} valid={valid_rows:,} bad={bad_total:,} "
          f"elapsed={elapsed:.1f}s ({result['rows_per_second']:,.0f}/s) peak={peak_mb:.1f}MB", flush=True)
    print(f"acc={result['accuracy']:.4f} f1_75={result['macro_f1_75']:.4f} "
          f"f1_166={result['macro_f1_166']:.4f} coverage={result['coverage']:.4f} "
          f"abstain={result['abstention_rate']:.4f}", flush=True)
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
