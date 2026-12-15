# -*- coding: utf-8 -*-
"""data_quality_full.py — 全量 CSV 的数据质量审计（§5.4 用）。

只做流式扫描，不跑模型；与 batch_full.py 共用 src.parser.parse_complaints，
因此坏行口径完全一致。输出 results/phase4/data_quality.json。

统计维度：
  1. 行数 / 坏行原因（解析层）
  2. 重复：complaint_id 重复条数；叙事文本精确重复（64 位哈希）
  3. 缺失：各字段空值率（含 UNKNOWN 口径）与「无叙事」占比
  4. 叙事长度：分位、超长（>20k/10k/5k）、极短（<20）
  5. 日期：最早/最晚、年份分布、逻辑非法日期（如 2015-02-30）、越界年份
  6. 产品：全量出现但训练未见（域外）的产品及条数、空产品
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from array import array
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.batch_full import DEFAULT_BUNDLE, DEFAULT_DATA  # noqa: E402
from src.parser import UNKNOWN, ParseStats, parse_complaints  # noqa: E402

OUT = ROOT / "results" / "phase4" / "data_quality.json"
DAYS_IN_MONTH = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def calendar_ok(s: str) -> bool:
    """s 形如 YYYY-MM-DD...；只校验月日是否合法，不依赖 strptime（快 10 倍以上）。"""
    if len(s) < 10 or s[4] != "-" or s[7] != "-":
        return False
    try:
        y = int(s[0:4]); m = int(s[5:7]); d = int(s[8:10])
    except ValueError:
        return False
    if not (1 <= m <= 12):
        return False
    dim = DAYS_IN_MONTH[m]
    if m == 2 and (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)):
        dim = 29
    return 1 <= d <= dim


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    import joblib

    bundle = joblib.load(args.bundle)
    known_products = set(bundle["builder"].encoder_.categories_[0])
    model_classes = set(str(x) for x in bundle["labels"])

    stats = ParseStats()
    ids = array("q")
    narr_hashes = array("Q")

    n = 0  # 解析通过的行
    miss = Counter()
    narr_present = 0
    narr_len_buf: list = []  # 全量存会太大，按批做直方图 + 采样
    len_edges = np.array([0, 20, 100, 500, 1000, 2000, 5000, 10000, 20000, 10 ** 9])
    len_hist = np.zeros(len(len_edges) - 1, dtype=np.int64)
    len_sum = 0
    len_max = 0
    year_counts: Counter = Counter()
    month_counts: Counter = Counter()
    min_date: Optional[str] = None
    max_date: Optional[str] = None
    bad_calendar = 0
    out_of_range = 0
    product_counts: Counter = Counter()
    ood_counts: Counter = Counter()
    n_ood = 0
    n_prod_unknown = 0
    tag_counts: Counter = Counter()
    via_counts: Counter = Counter()
    resp_counts: Counter = Counter()
    issue_counts: Counter = Counter()
    unseen_issue_counts: Counter = Counter()

    t0 = time.perf_counter()
    for c in parse_complaints(args.data, stats):
        n += 1
        # 1) 缺失
        if c.product == UNKNOWN:
            miss["product"] += 1
            n_prod_unknown += 1
        if c.sub_product == UNKNOWN:
            miss["sub_product"] += 1
        if c.issue == UNKNOWN:
            miss["issue"] += 1
        if c.sub_issue == UNKNOWN:
            miss["sub_issue"] += 1
        if c.company == UNKNOWN:
            miss["company"] += 1
        if c.state == UNKNOWN:
            miss["state"] += 1
        if c.zip_code == UNKNOWN:
            miss["zip_code"] += 1
        if c.submitted_via == UNKNOWN:
            miss["submitted_via"] += 1
        if c.tags == UNKNOWN:
            miss["tags"] += 1
        if c.complaint_id != UNKNOWN:
            try:
                ids.append(int(c.complaint_id))
            except ValueError:
                miss["complaint_id_non_int"] += 1

        # 2) 叙事
        txt = c.narrative or ""
        if txt.strip():
            narr_present += 1
            h = hashlib.blake2b(txt.encode("utf-8", "ignore"), digest_size=8).digest()
            narr_hashes.append(int.from_bytes(h, "little"))
            L = len(txt)
            len_sum += L
            if L > len_max:
                len_max = L
            len_hist[min(int(np.searchsorted(len_edges, L, side="right") - 1), len(len_edges) - 2)] += 1
        else:
            miss["narrative"] += 1

        # 3) 日期
        d = c.date_received
        if d != UNKNOWN:
            if min_date is None or d < min_date:
                min_date = d
            if max_date is None or d > max_date:
                max_date = d
            ys = d[:4]
            year_counts[ys] += 1
            month_counts[d[:7]] += 1
            if not calendar_ok(d):
                bad_calendar += 1
            if ys < "2011" or ys > "2026":
                out_of_range += 1

        # 4) 产品 / 标签 / 渠道
        product_counts[c.product] += 1
        if c.product != UNKNOWN and c.product not in known_products:
            n_ood += 1
            ood_counts[c.product] += 1
        issue_counts[c.issue] += 1
        if c.issue not in model_classes:
            unseen_issue_counts[c.issue] += 1
        tag_counts[c.tags] += 1
        via_counts[c.submitted_via] += 1
        resp_counts[c.company_response] += 1

    el = time.perf_counter() - t0
    ids_np = np.frombuffer(ids, dtype=np.int64) if len(ids) else np.zeros(0, np.int64)
    h_np = np.frombuffer(narr_hashes, dtype=np.uint64) if len(narr_hashes) else np.zeros(0, np.uint64)
    dup_ids = int(len(ids_np) - np.unique(ids_np).size)
    dup_narr = int(len(h_np) - np.unique(h_np).size)

    rate = lambda k: round(miss[k] / max(n, 1), 4)

    res = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data": {
            "path": str(args.data),
            "total_rows": int(stats.total_rows),
            "parsed_rows": int(n),
            "parse_rejected_rows": int(stats.bad_rows),
            "parse_reject_reasons": dict(stats.bad_reasons),
            "valid_rows": int(stats.valid_rows),
        },
        "duplicates": {
            "id_rows_seen": int(len(ids_np)),
            "id_duplicate_rows": dup_ids,
            "id_duplicate_rate": round(dup_ids / max(len(ids_np), 1), 6),
            "id_unique": int(np.unique(ids_np).size),
            "narrative_rows_seen": int(len(h_np)),
            "narrative_duplicate_rows": dup_narr,
            "narrative_duplicate_rate": round(dup_narr / max(len(h_np), 1), 6),
        },
        "missing": {
            "counts": {k: int(v) for k, v in miss.items()},
            "rates": {k: rate(k) for k in miss},
            "narrative_present": narr_present,
            "narrative_present_rate": round(narr_present / max(n, 1), 4),
        },
        "narrative_length": {
            "present_rows": narr_present,
            "mean": round(len_sum / max(narr_present, 1), 1),
            "max": int(len_max),
            "hist_bins": len_edges.tolist(),
            "hist_counts": len_hist.tolist(),
            "gt_20000": int(len_hist[8:].sum()),
            "gt_10000": int(len_hist[7:].sum()),
            "gt_5000": int(len_hist[6:].sum()),
            "lt_20": int(len_hist[0]),
        },
        "dates": {
            "min": min_date,
            "max": max_date,
            "invalid_calendar_rows": int(bad_calendar),
            "out_of_2011_2026_rows": int(out_of_range),
            "by_year": dict(sorted(year_counts.items())),
            "by_month_top": month_counts.most_common(12),
        },
        "products": {
            "distinct": len(product_counts),
            "unknown_product_rows": int(n_prod_unknown),
            "unknown_product_rate": round(n_prod_unknown / max(n, 1), 4),
            "ood_rows": int(n_ood),
            "ood_rate": round(n_ood / max(n, 1), 4),
            "top": product_counts.most_common(25),
            "ood_top": ood_counts.most_common(25),
            "known_products": sorted(known_products),
        },
        "issues": {
            "distinct": len(issue_counts),
            "n_model_classes": len(model_classes),
            "unseen_issue_rows": int(sum(unseen_issue_counts.values())),
            "unseen_issue_rate": round(sum(unseen_issue_counts.values()) / max(n, 1), 4),
            "unseen_issue_distinct": len(unseen_issue_counts),
            "unseen_issue_top": unseen_issue_counts.most_common(25),
            "top": issue_counts.most_common(25),
            "in_model_classes": sorted(set(issue_counts) & model_classes)[:0],
            "model_class_rows": int(sum(v for k, v in issue_counts.items() if k in model_classes)),
        },
        "other_fields": {
            "top_tags": tag_counts.most_common(10),
            "top_submitted_via": via_counts.most_common(10),
            "top_company_response": resp_counts.most_common(10),
        },
        "elapsed_seconds": round(el, 1),
    }
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"rows={stats.total_rows:,} parsed={n:,} bad={stats.bad_rows:,} "
          f"dup_id={dup_ids:,} dup_narr={dup_narr:,} ood={n_ood:,} "
          f"({n_ood/max(n,1):.2%}) narr={narr_present/max(n,1):.2%} in {el:.0f}s")
    print("missing:", {k: rate(k) for k in sorted(miss)})
    print("dates:", min_date, max_date, "bad_cal", bad_calendar, "oor", out_of_range)
    print("products:", len(product_counts), "top:", product_counts.most_common(5))
    print("ood top:", ood_counts.most_common(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
