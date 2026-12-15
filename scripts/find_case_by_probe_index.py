# -*- coding: utf-8 -*-
"""find_case_by_probe_index.py — 按 full_probe 的“有效行序号”回查原记录与 complaint_id。

full_probe 的数组下标 = 通过 parse_complaints() 且通过 normalize() 的行的顺序号（0 起）。
用法：python -m scripts.find_case_by_probe_index --idx 621801 693716 ... --out results/phase4/case8.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from scripts.batch_full import DEFAULT_DATA, _payload  # noqa: E402
from src.parser import ParseStats, parse_complaints  # noqa: E402
from src.service import InputError, normalize  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", nargs="+", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase4" / "case8.json"))
    a = ap.parse_args()
    want = set(a.idx); maxi = max(want)
    out = {}; k = -1
    for c in parse_complaints(DEFAULT_DATA, ParseStats()):
        try:
            normalize(_payload(c))
        except InputError:
            continue
        k += 1
        if k in want:
            out[str(k)] = {
                "probe_index": k, "complaint_id": c.complaint_id, "date_received": c.date_received,
                "product": c.product, "sub_product": c.sub_product, "company": c.company, "state": c.state,
                "zip_code": c.zip_code, "tags": c.tags, "submitted_via": c.submitted_via,
                "issue": c.issue, "sub_issue": c.sub_issue, "narrative": c.narrative,
                "narrative_chars": len(c.narrative or ""),
            }
            print("hit", k, c.complaint_id, c.issue, len(c.narrative or ""), flush=True)
            if k >= maxi:
                break
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", len(out), "of", len(want))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
