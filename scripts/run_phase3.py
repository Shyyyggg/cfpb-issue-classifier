# -*- coding: utf-8 -*-
"""阶段 3 一键实验入口。

示例（先用仓库里的 5,000 行 sample.csv 做冒烟测试）：
    python -m scripts.run_phase3 --data data/sample.csv --sample 5000 \
        --models majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_no_h_lr --n-boot 200

全量（需要本地 complaints.csv，约 8.9GB）：
    python -m scripts.run_phase3 --data /path/to/complaints.csv \
        --sample 200000 --models majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_no_h_lr,fusion_lgbm \
        --tune --n-boot 1000 --out results/phase3/results.json

fusion_no_h_lr 是消融 A3：与 fusion_lr 唯一的差别是去掉 has_narrative 指示变量，
用于判断融合增益有多少来自“是否披露叙事”这一元信息、而不是叙事内容本身。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许 `python scripts/run_phase3.py` 直接运行
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import (
    format_protocol,
    format_table,
    run_suite,
    save_results,
)  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="阶段 3：受控模型比较")
    ap.add_argument("--data", required=True, help="complaints.csv 或 sample.csv")
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument(
        "--models",
        default="majority,product_rule,meta_lr,text_lr,fusion_lr,fusion_no_h_lr",
        help=(
            "逗号分隔；可选 majority,product_rule,meta_lr,text_lr,fusion_lr,"
            "fusion_no_h_lr（消融 A3）,fusion_lgbm"
        ),
    )
    ap.add_argument("--tune", action="store_true", help="在时间验证集上做小网格选参")
    ap.add_argument(
        "--cut-date",
        default=None,
        help="改用固定日期切分（如 2024-07-01），用于第二切点稳健性检验；给了就不按 test-ratio 切",
    )
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out", default="results/phase3/results.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    payload = run_suite(
        data_path=args.data,
        models=models,
        sample=args.sample,
        seed=args.seed,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        tune=args.tune,
        n_boot=args.n_boot,
        cache_dir=args.cache_dir,
        cut_date=args.cut_date,
    )
    save_results(payload, args.out)
    print("\n" + format_table(payload))
    print("\n消融协议校验：\n" + format_protocol(payload))
    print(f"\n结果已保存: {args.out}")
    print(json.dumps(payload["split"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()