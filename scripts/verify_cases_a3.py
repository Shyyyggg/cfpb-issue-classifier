# -*- coding: utf-8 -*-
"""verify_cases_a3.py — 把选定的 3 成功 + 1 失败案例回查原版 CSR，记物理行号并并入全量 JSON。"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from scripts.batch_full_a3 import CACHE_SPLIT, DEFAULT_DATA  # noqa: E402

SELECTED = {
    "18292033": "success_low_confidence_near_tie",
    "17282839": "success_tiny_support_tail",
    "20425106": "success_no_narrative_boundary",
    "13179468": "failure_high_confidence_wrong",
}
CSV_FIELDS = ["date_received", "product", "sub_product", "issue", "sub_issue", "narrative",
              "company_public_response", "company", "state", "zip_code", "tags", "submitted_via",
              "date_sent_to_company", "company_response", "timely_response", "complaint_id"]


def main() -> None:
    csv.field_size_limit(10 ** 9)
    split = joblib.load(CACHE_SPLIT)
    support = Counter(c.issue for c in split["train"])
    records = {}
    prev_line = 1
    with open(DEFAULT_DATA, "r", encoding="utf-8", errors="replace", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 16:
                prev_line = r.line_num
                continue
            cid = row[15].strip()
            if cid in SELECTED:
                rec = dict(zip(CSV_FIELDS, row[:16]))
                rec["source_start_line"] = prev_line + 1
                rec["source_end_line"] = r.line_num
                rec["source_file"] = str(DEFAULT_DATA)
                records[cid] = rec
                if len(records) == len(SELECTED):
                    break
            prev_line = r.line_num
    assert set(records) == set(SELECTED), (set(records), set(SELECTED))

    pool = json.loads((ROOT / "results/phase4/case_pool_a3.json").read_text(encoding="utf-8"))
    by_id = {}
    for arr in pool.values():
        for rec in arr:
            by_id[rec["complaint_id"]] = rec

    cases = []
    for cid, role in SELECTED.items():
        cand, raw = by_id[cid], records[cid]
        assert cand["true"] == raw["issue"]
        cases.append({
            "role": role, "complaint_id": cid,
            "source_start_line": raw["source_start_line"], "source_end_line": raw["source_end_line"],
            "source_file": raw["source_file"], "date_received": raw["date_received"],
            "product": cand["product"], "sub_product": cand["sub_product"],
            "company": cand["company"], "state": cand["state"],
            "has_narrative": cand["has_narrative"], "narrative_chars": cand["narrative_chars"],
            "narrative": cand["narrative"], "true": cand["true"], "pred": cand["pred"],
            "confidence": cand["confidence"], "gap": cand["gap"], "top3": cand["top3"],
            "pred_support_in_train": int(support.get(cand["pred"], 0)),
            "true_support_in_train": int(support.get(cand["true"], 0)),
            "abstained": cand["confidence"] < 0.2,
            "correct_top1": cand["true"] == cand["pred"],
        })
    out = Path(ROOT / "results/phase4/cases_a3.json")
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    fp = Path(ROOT / "results/phase4/full_data_eval_a3.json")
    full = json.loads(fp.read_text(encoding="utf-8"))
    full["cases"] = cases
    full["case_selection"] = {
        "success_count": 3, "failure_count": 1,
        "rule": "3 个 top-1 正确但困难（低置信且近并列、训练 support 极小的长尾、无叙事且贴阈值各 1）；"
                "1 个高置信 top-1 判错（0.9319）。均由 A3 全量实测筛出并回查原始 CSV。",
    }
    fp.write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in cases:
        print(c["role"], c["complaint_id"], c["true"], "->", c["pred"], c["confidence"],
              "lines", c["source_start_line"], c["source_end_line"], "supports",
              c["true_support_in_train"], c["pred_support_in_train"])


if __name__ == "__main__":
    main()
