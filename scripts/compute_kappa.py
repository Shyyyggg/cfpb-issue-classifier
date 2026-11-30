# -*- coding: utf-8 -*-
"""读两人填好的标注表，算 Cohen's κ 与逐类一致率。

用法：
    python -m scripts.compute_kappa --sheet results/phase3/annotation_sheet.csv \
        --out results/phase3/kappa.json

输出：
- n：两人都填了的行数（只填一列的按缺失剔除，并单独报数）
- agreement：完全一致的比例
- kappa：Cohen's κ（剔除随机一致后的水平）
- by_label：每个类别的两人一致数 / 两人都用的次数
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score


def _clean(s: str) -> str:
    return (s or "").strip().strip('"').replace(" ", "")


def main() -> None:
    ap = argparse.ArgumentParser(description="计算标注一致性")
    ap.add_argument("--sheet", default="results/phase3/annotation_sheet.csv")
    ap.add_argument("--out", default="results/phase3/kappa.json")
    args = ap.parse_args()

    a, b = [], []
    missing = 0
    with open(args.sheet, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            la = _clean(row.get("标注人A", ""))
            lb = _clean(row.get("标注人B", ""))
            if not la or not lb:
                missing += 1
                continue
            a.append(la)
            b.append(lb)

    if not a:
        raise SystemExit("表里还没有两人都填的行，先标注再跑。")

    kappa = float(cohen_kappa_score(a, b))
    agree = sum(1 for x, y in zip(a, b) if x == y) / len(a)

    pairs = Counter((x, y) for x, y in zip(a, b))
    both_used = Counter()
    matched = Counter()
    for lab in set(a) | set(b):
        for (x, y), k in pairs.items():
            if x == lab or y == lab:
                both_used[lab] += k
                if x == y == lab:
                    matched[lab] += k
    by_label = {
        lab: {"agreed": matched[lab], "touched": both_used[lab]}
        for lab in sorted(both_used, key=lambda l: -both_used[l])
    }

    payload = {
        "n": len(a),
        "missing_rows": missing,
        "agreement": round(agree, 4),
        "kappa": round(kappa, 4),
        "n_labels_used": len(both_used),
        "by_label": by_label,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"有效行 {len(a)}（缺填 {missing}）  一致率 {agree:.3f}  Cohen's κ {kappa:.3f}")
    if kappa < 0.4:
        print("解读：κ < 0.4，说明连人都难一致——§6.4 的“任务歧义”归因得到支持。")
    elif kappa < 0.6:
        print("解读：0.4 ≤ κ < 0.6，中等一致；歧义存在但不算主导。")
    else:
        print("解读：κ ≥ 0.6，一致性较好；把多数错误归为“任务歧义”就偏强了。")
    print(f"已保存 {args.out}")


if __name__ == "__main__":
    main()
