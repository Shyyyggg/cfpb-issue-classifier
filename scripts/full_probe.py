# -*- coding: utf-8 -*-
"""full_probe.py — 在前 N 行全量数据上存逐条推理中间量，供 §5 的替代方案分析用。

只做一件事：把 top1/top2 概率、真值、是否有叙事、产品等存成 npz，
后续可以在不重跑模型的情况下比较 τ / top1-top2 差 / support 加权三种弃权信号。

用法：python -m scripts.full_probe --limit 1000000
"""
from __future__ import annotations

import argparse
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
from src.parser import UNKNOWN, ParseStats, parse_complaints  # noqa: E402
from src.service import InputError, Predictor, normalize  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--limit", type=int, default=1_000_000)
    ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase4" / "full_probe_1m.npz"))
    args = ap.parse_args()

    predictor = Predictor.load(args.bundle)
    builder, model = predictor.builder, predictor.model
    classes = list(model.classes_)
    cls_arr = np.asarray(classes)
    known = predictor.known_products

    top2_ids, conf, gap = [], [], []
    true_ids, narr_len, has_narr, ood = [], [], [], []
    pred_ids, top3_hit = [], []
    true_vocab: dict = {}
    stats = ParseStats()
    rows, raw = [], 0
    t0 = time.perf_counter()

    def flush(batch):
        df = _frame(batch)
        proba = model.predict_proba(builder.transform(df, "fusion"))
        order = np.argsort(-proba, axis=1)[:, :3]
        n = len(df)
        idx = np.arange(n)
        top1 = order[:, 0]
        top2 = order[:, 1]
        top2_ids.append(top2.astype(np.int16))
        c1 = proba[idx, top1].astype(np.float32)
        conf.append(c1)
        gap.append((c1 - proba[idx, top2]).astype(np.float32))
        true = df["issue"].to_numpy()
        for lab in set(true.tolist()):
            if lab not in true_vocab:
                true_vocab[lab] = len(true_vocab)
        true_ids.append(np.fromiter((true_vocab[t] for t in true), dtype=np.int32, count=n))
        pred_ids.append(top1.astype(np.int16))
        top3_hit.append((cls_arr[order] == true[:, None]).any(axis=1))
        narr_len.append(df["has_narrative"].to_numpy() * 0 + df["narrative"].str.len().to_numpy().astype(np.int32))
        has_narr.append(df["has_narrative"].to_numpy())
        prods = df["product"].to_numpy()
        ood.append(np.array([(p != UNKNOWN) and (p not in known) for p in prods]))

    def ingest(limit: int) -> None:
        nonlocal rows, raw
        for c in parse_complaints(args.data, stats):
            raw += 1
            try:
                row = normalize(_payload(c))
            except InputError:
                if raw >= limit:
                    break
                continue
            row.pop("warnings", None)
            row["issue"] = c.issue
            rows.append(row)
            if len(rows) >= args.chunk_size:
                flush(rows)
                rows = []
            if raw >= limit:
                break

    ingest(args.limit)
    if rows:
        flush(rows)
    el = time.perf_counter() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        top2_id=np.concatenate(top2_ids),
        conf=np.concatenate(conf), gap=np.concatenate(gap),
        true_id=np.concatenate(true_ids), pred_id=np.concatenate(pred_ids),
        top3_hit=np.concatenate(top3_hit), narr_len=np.concatenate(narr_len),
        has_narr=np.concatenate(has_narr), ood=np.concatenate(ood),
    )
    meta = {
        "rows_read": raw, "rows_valid": int(sum(len(x) for x in conf)),
        "elapsed_seconds": round(el, 1), "classes": classes,
        "true_vocab": sorted(true_vocab, key=true_vocab.get),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("saved", out, meta["rows_valid"], "rows in", round(el, 1), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
