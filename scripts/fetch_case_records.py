# -*- coding: utf-8 -*-
"""fetch_case_records.py — 按 Complaint ID 从全量 CSV 里取出完整记录，供 §7 案例写作用。

用法：python -m scripts.fetch_case_records --ids 4304811 3899108 8667154 20097728
输出：results/phase4/case_records.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.batch_full import DEFAULT_DATA  # noqa: E402

csv.field_size_limit(10 ** 9)
FIELDS = ["date_received", "product", "sub_product", "issue", "sub_issue", "narrative",
          "company_public_response", "company", "state", "zip_code", "tags", "submitted_via",
          "date_sent_to_company", "company_response", "timely_response", "complaint_id"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase4" / "case_records.json"))
    args = ap.parse_args()
    want = set(str(x) for x in args.ids)
    found = {}
    with open(DEFAULT_DATA, "r", encoding="utf-8", errors="replace", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 16:
                continue
            cid = row[15].strip()
            if cid in want:
                rec = dict(zip(FIELDS, row[:16]))
                found[cid] = rec
                print("found", cid, len(rec["narrative"] or ""), flush=True)
                if len(found) == len(want):
                    break
    Path(args.out).write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", len(found), "of", len(want))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
