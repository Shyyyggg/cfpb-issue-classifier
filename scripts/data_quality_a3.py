# -*- coding: utf-8 -*-
"""data_quality_a3.py — 原版 16,545,376 行 CSV 的流式质量审计并并入全量 JSON。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.batch_full_a3 import DEFAULT_DATA, _payload  # noqa: E402
from src.parser import UNKNOWN, ParseStats, parse_complaints  # noqa: E402
from src.service import InputError, normalize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--full-json", default=str(ROOT / "results/phase4/full_data_eval_a3.json"))
    ap.add_argument("--out", default=str(ROOT / "results/phase4/data_quality_a3.json"))
    args = ap.parse_args()

    stats = ParseStats()
    bad_extra = Counter()
    n = 0
    n_nonempty = 0
    total_len = 0
    max_len = 0
    years = Counter()
    issues = set()
    products = set()
    missing = Counter()
    digests = set()
    dmin, dmax = None, None

    for c in parse_complaints(args.data, stats):
        try:
            normalize(_payload(c))
        except InputError as exc:
            bad_extra[exc.code] += 1
            continue
        n += 1
        nar = c.narrative.strip()
        if nar:
            n_nonempty += 1
            ln = len(nar)
            total_len += ln
            max_len = max(max_len, ln)
            d = int.from_bytes(hashlib.blake2b(nar.encode("utf-8", "replace"), digest_size=8).digest(), "little")
            digests.add(d)
        date = c.date_received[:10]
        if date:
            dmin = date if dmin is None or date < dmin else dmin
            dmax = date if dmax is None or date > dmax else dmax
            if len(date) >= 4 and date[:4].isdigit():
                years[date[:4]] += 1
        issues.add(c.issue)
        products.add(c.product)
        if not nar:
            missing["narrative"] += 1
        if c.sub_issue == UNKNOWN:
            missing["sub_issue"] += 1
        if c.sub_product == UNKNOWN:
            missing["sub_product"] += 1
        if c.tags == UNKNOWN:
            missing["tags"] += 1
        if c.state == UNKNOWN:
            missing["state"] += 1
        if c.zip_code == UNKNOWN:
            missing["zip_code"] += 1

    dup_excess = n_nonempty - len(digests)
    dq = {
        "valid_rows": n,
        "bad_rows": int(stats.bad_rows + sum(bad_extra.values())),
        "bad_reasons": {**dict(stats.bad_reasons), **dict(bad_extra)},
        "narrative": {
            "nonempty_n": n_nonempty, "share": round(n_nonempty / n, 4),
            "empty_n": n - n_nonempty, "empty_share": round((n - n_nonempty) / n, 4),
            "mean_chars": round(total_len / max(n_nonempty, 1), 1),
            "max_chars": int(max_len),
            "exact_duplicate_excess_n": int(dup_excess),
            "exact_duplicate_excess_share_of_nonempty": round(dup_excess / max(n_nonempty, 1), 4),
        },
        "missing_counts": {k: int(missing[k]) for k in ("narrative", "tags", "sub_issue", "sub_product", "state", "zip_code")},
        "missing_rates": {k: round(missing[k] / n, 4) for k in ("narrative", "tags", "sub_issue", "sub_product", "state", "zip_code")},
        "date_min": dmin, "date_max": dmax,
        "by_year": dict(sorted(years.items())),
        "n_issues": len(issues), "n_products": len(products),
    }
    outp = Path(args.out)
    outp.write_text(json.dumps(dq, ensure_ascii=False, indent=2), encoding="utf-8")

    full_path = Path(args.full_json)
    full = json.loads(full_path.read_text(encoding="utf-8"))
    size = Path(args.data).stat().st_size
    full["data"]["file_bytes"] = size
    full["data"]["file_gb"] = round(size / 1e9, 3)
    full["data_quality"] = dq

    rp = ROOT / "results/phase4"
    for key, name in (("smoke_10k", "smoke_a3.json"), ("trial_1m", "trial_1m_a3.json")):
        p = rp / name
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            full.setdefault("run_checks", {})[key] = {
                "total_rows": d["total_rows"], "valid_rows": d["valid_rows"],
                "bad_rows": d["bad_rows"], "elapsed_seconds": d["elapsed_seconds"],
                "rows_per_second": d["rows_per_second"], "peak_memory_mb": d["peak_memory_mb"],
                "accuracy": d["accuracy"], "macro_f1_75": d["macro_f1_75"],
                "macro_f1_166": d["macro_f1_166"], "coverage": d["coverage"],
                "abstention_rate": d["abstention_rate"],
            }
    full_path.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print("valid", n, "nonempty", n_nonempty, "mean/max", round(total_len/max(n_nonempty,1),1), max_len)
    print("dup excess", dup_excess, "missing", dq["missing_rates"])
    print("saved", outp, "and merged into", full_path)


if __name__ == "__main__":
    main()
