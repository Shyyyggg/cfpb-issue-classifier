# -*- coding: utf-8 -*-
"""生成双人标注表：从测试集抽 200 条有叙事的投诉，供两人各自独立打标签。

为什么要做：报告 §6.4 说 51.3% 的错误属于"任务本身有歧义"。这句话默认
"人看过原始叙事也会犹豫"，但没有人工一致性做参照，它只是我们的判断。
两人各标一遍、算 Cohen's κ，才能说清"人工判断本身有多一致"。

设计要点：
- 只抽**有叙事**的测试集投诉——错误分析针对的是文本可读的那部分；
- 按真实类别分层，避免 200 条里全是一两类；
- **不给真实标签**，否则标注人会被"标准答案"带偏，κ 会虚高；
- 叙事截断到 400 字，够判断、又不至于让人读太久。

用法：
    python -m scripts.make_annotation_sheet --data D:/QQ/complaints.csv/complaints.csv \
        --sample 200000 --n 200 --out results/phase3/annotation_sheet.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import load_split  # noqa: E402


def stratified_sample(rows, n, seed=42):
    """按 issue 分层抽样：每类至少 1 条，余量按类规模分配。"""
    by_issue = defaultdict(list)
    for r in rows:
        by_issue[r.issue].append(r)
    rng = random.Random(seed)
    for v in by_issue.values():
        rng.shuffle(v)

    total = len(rows)
    quota = {}
    for lab, items in by_issue.items():
        quota[lab] = max(1, round(n * len(items) / total))
    # 配额可能超出或不足 n，按类规模增减
    while sum(quota.values()) > n:
        lab = max((l for l in quota if quota[l] > 1), key=lambda l: quota[l])
        quota[lab] -= 1
    while sum(quota.values()) < n:
        lab = max(by_issue, key=lambda l: len(by_issue[l]) - quota[l])
        if quota[lab] >= len(by_issue[lab]):
            break
        quota[lab] += 1

    picked = []
    for lab, k in quota.items():
        picked.extend(by_issue[lab][: min(k, len(by_issue[lab]))])
    rng.shuffle(picked)
    return picked[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description="生成双人标注表")
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-chars", type=int, default=400)
    ap.add_argument("--out", default="results/phase3/annotation_sheet.csv")
    args = ap.parse_args()

    split = load_split(args.data, args.sample, args.seed, 0.2, args.cache_dir)
    test = split["test"]
    pool = [c for c in test if c.has_narrative]
    picked = stratified_sample(pool, args.n, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "编号", "投诉编号", "日期", "产品", "子产品", "公司", "州",
            "叙事（截断）", "标注人A", "标注人B", "备注",
        ])
        for i, c in enumerate(picked, 1):
            w.writerow([
                i, c.complaint_id, c.date_received, c.product, c.sub_product,
                c.company, c.state,
                (c.narrative or "").replace("\n", " ")[: args.max_chars],
                "", "", "",
            ])

    labels = Counter(c.issue for c in test)
    lab_path = out.with_name("annotation_labels.csv")
    with open(lab_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["可选标签（测试集出现次数）", "次数"])
        for lab, k in labels.most_common():
            w.writerow([lab, k])

    print(f"已抽 {len(picked)} 条（有叙事共 {len(pool)} 条，{len(set(c.issue for c in picked))} 个类）")
    print(f"标注表: {out}")
    print(f"标签清单: {lab_path}")
    print("\n填写说明：")
    print("  1. 两人各自独立填写「标注人A」「标注人B」两列，可先后填，但不要看对方结果；")
    print("  2. 标签请从 annotation_labels.csv 里逐字复制（大小写、标点要一致）；")
    print("  3. 拿不准的照直觉选一个最像的，在「备注」写“犹豫”；")
    print("  4. 填完跑 compute_kappa.py 算一致性。")


if __name__ == "__main__":
    main()
