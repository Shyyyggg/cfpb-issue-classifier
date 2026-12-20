# -*- coding: utf-8 -*-
"""把仓库外阶段 1 的全量聚合结果固定为仓库内 results/agg_full.json。

用法：python tools/aggregate_full.py [--src ../agg.json]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT.parent / "agg.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "agg_full.json"))
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if not src.exists():
        raise SystemExit(f"找不到聚合源文件：{src}")
    data = json.loads(src.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("saved", out, "bytes", out.stat().st_size)


if __name__ == "__main__":
    main()
