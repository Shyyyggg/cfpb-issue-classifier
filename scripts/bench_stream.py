# -*- coding: utf-8 -*-
"""bench_stream.py — 全量管线的分段耗时剖分（§5.1 用）。

回答一个问题：16.5M 行里 903 秒花在哪。
逐段计时（同一份前 N 行、同一台机器）：
  1. 只解析 CSV（parse_complaints）
  2. + normalize()（校验）
  3. + 组帧 + FeatureBuilder.transform + predict_proba（按 chunk 大小 10k/50k/200k）
另外测 pandas C 解析器读同样行的耗时，看解析层还有多少空间。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.batch_full import CACHE_SPLIT, DEFAULT_BUNDLE, DEFAULT_DATA, _frame, _payload  # noqa: E402
from src.parser import ParseStats, parse_complaints  # noqa: E402
from src.service import InputError, Predictor, normalize  # noqa: E402

OUT = ROOT / "results" / "phase4" / "bench_stream.json"
N = 200_000


def main() -> int:
    res: dict = {"n_rows": N}
    # 1) 只解析
    t = time.perf_counter()
    cnt = 0
    for _ in parse_complaints(DEFAULT_DATA, ParseStats()):
        cnt += 1
        if cnt >= N:
            break
    res["parse_only_s"] = round(time.perf_counter() - t, 2)

    # 2) 解析 + normalize
    t = time.perf_counter()
    cnt = 0
    for c in parse_complaints(DEFAULT_DATA, ParseStats()):
        try:
            normalize(_payload(c))
        except InputError:
            pass
        cnt += 1
        if cnt >= N:
            break
    res["parse_normalize_s"] = round(time.perf_counter() - t, 2)

    # 3) 完整管线，chunk 大小三种
    predictor = Predictor.load(DEFAULT_BUNDLE)
    builder, model = predictor.builder, predictor.model
    res["chunks"] = {}
    for cs in (10_000, 50_000, 200_000):
        rows = []
        t = time.perf_counter()
        cnt = 0
        for c in parse_complaints(DEFAULT_DATA, ParseStats()):
            try:
                row = normalize(_payload(c))
            except InputError:
                cnt += 1
                if cnt >= N:
                    break
                continue
            row.pop("warnings", None)
            row["issue"] = c.issue
            rows.append(row)
            if len(rows) >= cs:
                df = _frame(rows)
                proba = model.predict_proba(builder.transform(df, "fusion"))
                rows = []
            cnt += 1
            if cnt >= N:
                break
        if rows:
            df = _frame(rows)
            model.predict_proba(builder.transform(df, "fusion"))
        el = time.perf_counter() - t
        res["chunks"][str(cs)] = {
            "seconds": round(el, 2),
            "rows_per_second": round(N / el, 1),
        }

    # 4) 只做 transform + predict（不含解析），看推理链路本身的吞吐
    rows = []
    t = time.perf_counter()
    cnt = 0
    for c in parse_complaints(DEFAULT_DATA, ParseStats()):
        try:
            row = normalize(_payload(c))
        except InputError:
            continue
        row.pop("warnings", None)
        row["issue"] = c.issue
        rows.append(row)
        cnt += 1
        if cnt >= 50_000:
            break
    df = _frame(rows)
    t_inf = time.perf_counter()
    for _ in range(4):
        proba = model.predict_proba(builder.transform(df, "fusion"))
    dt_inf = time.perf_counter() - t_inf
    res["infer_only_rows_per_second"] = round(len(df) * 4 / dt_inf, 1)
    res["infer_only_seconds_per_50k"] = round(dt_inf / 4, 3)

    # 5) pandas C 解析器读同样行（含叙事列）
    t = time.perf_counter()
    dfp = pd.read_csv(DEFAULT_DATA, nrows=N, dtype=str, engine="c",
                      usecols=["Date received", "Consumer complaint narrative"])
    res["pandas_read_s"] = round(time.perf_counter() - t, 2)
    res["pandas_rows"] = int(len(dfp))
    res["pandas_narr_chars"] = int(dfp["Consumer complaint narrative"].str.len().fillna(0).sum())

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
