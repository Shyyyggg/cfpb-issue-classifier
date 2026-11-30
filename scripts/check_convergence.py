# -*- coding: utf-8 -*-
"""收敛敏感性检验：max_iter 是否够用。

正式运行里逻辑回归用 lbfgs + max_iter=300，在 2 万特征 × 百余类上会报
ConvergenceWarning。本脚本复用同一份 split 缓存、同一组超参、同一评估口径，
只改 max_iter，看宏 F1 是否随迭代上限变化。

用法：
    python -m scripts.check_convergence --data "D:/QQ/complaints.csv/complaints.csv" \
        --sample 200000 --max-iter 300,2000 --out results/phase3/convergence_200k.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from src.experiment import load_split  # noqa: E402
from src.features import FeatureBuilder, complaints_to_frame  # noqa: E402
from src.metrics import evaluate_predictions, macro_f1_fixed  # noqa: E402
from src.models import make_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--model", default="fusion_lr")
    ap.add_argument("--params", default='{"C": 1.0, "class_weight": "balanced"}')
    ap.add_argument("--max-iter", default="300,2000")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--out", default="results/phase3/convergence_200k.json")
    args = ap.parse_args()

    params = json.loads(args.params)
    iters = [int(x) for x in args.max_iter.split(",") if x.strip()]

    split = load_split(args.data, args.sample, args.seed, args.test_ratio, args.cache_dir)
    from src.experiment import temporal_validation_split

    train_sub, val = temporal_validation_split(split["train"], args.val_ratio)
    full_df = pd.concat(
        [complaints_to_frame(train_sub), complaints_to_frame(val)], ignore_index=True
    )
    test_df = complaints_to_frame(split["test"])
    labels = sorted(set(test_df["issue"]))
    y_full = full_df["issue"].to_numpy(dtype=object)
    y_test = test_df["issue"].to_numpy(dtype=object)

    t0 = time.perf_counter()
    builder = FeatureBuilder(seed=args.seed, fit_text=True).fit(full_df)
    X_full = builder.transform(full_df, "fusion")
    X_test = builder.transform(test_df, "fusion")
    print(f"[feat] X_full={X_full.shape} X_test={X_test.shape} "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    rows = []
    for mi in iters:
        t = time.perf_counter()
        model = make_model(args.model, seed=args.seed, max_iter=mi, **params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_full, y_full)
        pred = model.predict(X_test)
        elapsed = time.perf_counter() - t
        warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        n_iter = int(getattr(model, "n_iter_", -1) if not hasattr(model.n_iter_, "__len__")
                     else max(model.n_iter_))
        m = evaluate_predictions(y_test, pred, labels=labels, n_boot=args.n_boot, seed=args.seed)
        row = {
            "max_iter": mi,
            "n_iter_used": n_iter,
            "converged": not warn,
            "fit_seconds": round(elapsed, 1),
            "accuracy": round(m["accuracy"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "macro_f1_ci95": [round(v, 4) for v in m["macro_f1_ci95"]],
            "macro_f1_tail": round(m["macro_f1_tail"], 4),
            "weighted_f1": round(m["weighted_f1"], 4),
        }
        rows.append(row)
        print(f"[iter {mi}] n_iter_={n_iter} converged={not warn} "
              f"macro={row['macro_f1']} CI={row['macro_f1_ci95']} "
              f"wF1={row['weighted_f1']} tail={row['macro_f1_tail']} "
              f"({elapsed:.0f}s)", flush=True)

    out = {
        "model": args.model,
        "params": params,
        "split": {
            "n_train": len(train_sub),
            "n_val": len(val),
            "n_test": len(test_df),
            "n_labels": len(labels),
        },
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存: {args.out}")

    base = rows[0]["macro_f1"]
    for r in rows[1:]:
        print(f"Δ macro_f1 (max_iter {r['max_iter']} vs {rows[0]['max_iter']}): "
              f"{r['macro_f1'] - base:+.4f}")


if __name__ == "__main__":
    main()
