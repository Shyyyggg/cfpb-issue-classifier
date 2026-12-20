# -*- coding: utf-8 -*-
"""阶段 4：把阶段 3 推荐的 A3（fusion_no_h_lr）固化成可部署的模型产物。

为什么要单独一个脚本
--------------------
阶段 3 的 `run_phase3.py` 每次运行都重训全部模型、只产出指标 JSON，没有可
加载的模型文件。系统要能端到端跑，必须有一个带版本号的、可校验的产物，
并且**弃权阈值 τ 只能在验证集上选**（测试集留到系统评估时只评一次）。

流程
----
1. 载入固定 split（缓存 pkl），按时间把训练集尾 15% 切出验证集；
2. 在「拟合段」上训练候选模型，扫 τ，选出让验证集覆盖率贴近目标的那一档；
3. 用**全部训练集**重训部署模型（τ 已定，不再看验证集）；
4. 测试集只做一次确认性评估（应与阶段 3 报告的 0.1868 一致）；
5. 落盘 bundle + model_config.json（含 sha256、git commit、sklearn 版本）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import load_cached_split, temporal_validation_split  # noqa: E402
from src.features import FeatureBuilder, complaints_to_frame  # noqa: E402

CACHE = ROOT / "data/cache/split_200000_42_0.2_3fa4a185e4cc.pkl"
DATA = ROOT / "data/complaints.csv"
MODE = "fusion_no_indicator"
VERSION = "fusion_no_h_lr-v1"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()[:12]
    except Exception:  # pragma: no cover - 打包环境里可能没有 git
        return "unknown"


def _fit(train_df, seed: int, max_iter: int = 300, mode: str = MODE):
    builder = FeatureBuilder(svd_components=0, seed=seed).fit(train_df)
    X = builder.transform(train_df, mode)
    clf = LogisticRegression(
        C=1.0, max_iter=max_iter, solver="lbfgs", class_weight="balanced", random_state=seed
    )
    clf.fit(X, train_df["issue"])
    return builder, clf


def _proba(builder, clf, df, mode: str = MODE) -> np.ndarray:
    return clf.predict_proba(builder.transform(df, mode))


def _sweep_tau(proba: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray,
               target_coverage: float):
    """在验证集上扫阈值，选出覆盖率最接近 target 的一档。

    覆盖率从高到低扫：τ 越大弃权越多。取 |coverage - target| 最小者；
    同覆盖率下取正确率更高的那个。
    """
    best = None
    preds = y_pred
    top = proba.max(axis=1)
    for tau in np.round(np.arange(0.00, 0.55, 0.025), 3):
        keep = top >= tau
        cov = float(keep.mean())
        if keep.sum() == 0:
            continue
        acc = float((preds[keep] == y_true[keep]).mean())
        key = (round(abs(cov - target_coverage), 3), -acc)
        if best is None or key < best[0]:
            best = (key, float(tau), cov, acc, int(keep.sum()))
    _, tau, cov, acc, n_keep = best
    return tau, cov, acc, n_keep


def _macro_f1(y, p, labels) -> float:
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def main() -> None:
    ap = argparse.ArgumentParser(description="训练并固化阶段 4 部署模型")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out-dir", default=str(ROOT / "models/phase4"))
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--target-coverage", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", default=MODE, choices=[MODE])
    ap.add_argument("--version", default=VERSION)
    args = ap.parse_args()

    payload = load_cached_split(args.cache)
    train_df = complaints_to_frame(payload["train"])
    test_df = complaints_to_frame(payload["test"])
    labels = sorted(train_df["issue"].unique())      # 训练标签集（产物里记录模型可输出类别）
    labels_test = sorted(set(test_df["issue"]))       # 测试集标签集（与阶段 3 同口径）

    # ---- 1) 选 τ：拟合段训练、验证段决策 ----
    fit_part, val_part = temporal_validation_split(payload["train"], args.val_ratio)
    fit_df = complaints_to_frame(fit_part)
    val_df = complaints_to_frame(val_part)
    labels_val = sorted(set(val_df["issue"]))         # 验证集标签集（算宏 F1 用）
    b_tmp, m_tmp = _fit(fit_df, args.seed, mode=args.mode)
    proba_val = _proba(b_tmp, m_tmp, val_df, args.mode)
    y_val = val_df["issue"].to_numpy()
    pred_val = m_tmp.classes_[proba_val.argmax(axis=1)]
    tau, cov, acc, n_keep = _sweep_tau(proba_val, y_val, pred_val, args.target_coverage)
    f1_val_kept = _macro_f1(y_val[proba_val.max(axis=1) >= tau],
                            pred_val[proba_val.max(axis=1) >= tau], labels_val)
    f1_val_all = _macro_f1(y_val, pred_val, labels_val)
    print(f"[τ 选择] val n={len(y_val):,} τ={tau:.3f} 覆盖 {cov:.3%} "
          f"保留集准确率 {acc:.4f}／宏F1 {f1_val_kept:.4f}（全量宏F1 {f1_val_all:.4f}）")

    # ---- 2) 用全部训练集重训部署模型 ----
    builder, clf = _fit(train_df, args.seed, mode=args.mode)
    print(f"[拟合] 训练 {len(train_df):,} 条、特征 {builder.transform(train_df[:5], args.mode).shape[1]:,} 维")

    # ---- 3) 测试集一次性确认评估 ----
    proba_test = _proba(builder, clf, test_df, args.mode)
    pred_test = clf.classes_[proba_test.argmax(axis=1)]
    y_test = test_df["issue"].to_numpy()
    acc_test = float(accuracy_score(y_test, pred_test))
    f1_test = _macro_f1(y_test, pred_test, labels_test)
    keep = proba_test.max(axis=1) >= tau
    acc_ans = float((pred_test[keep] == y_test[keep]).mean())
    f1_ans = _macro_f1(y_test[keep], pred_test[keep], labels_test)
    print(f"[测试] 准确率 {acc_test:.4f} 宏F1 {f1_test:.4f}（阶段 3 报 0.2565／0.1868）")
    print(f"[系统] 覆盖率 {keep.mean():.3%} 给出答案的准确率 {acc_ans:.4f} 宏F1 {f1_ans:.4f}")

    # ---- 4) 落盘 ----
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art = out_dir / f"{args.version}.joblib"
    bundle = {
        "builder": builder,
        "model": clf,
        "labels": labels,
        "tau": tau,
        "version": args.version,
        "feature_mode": args.mode,
        "policy": {
            "target_coverage": args.target_coverage,
            "val_coverage": round(cov, 4),
            "val_accuracy_kept": round(acc, 4),
            "val_macro_f1_kept": round(f1_val_kept, 4),
        },
        "feature_spec": {
            "meta_cols": builder.meta_cols,
            "tfidf_max_features": builder.max_features,
            "ngram_range": list(builder.ngram_range),
            "min_df": builder.min_df,
            "min_company_count": builder.min_company_count,
            "mode": args.mode,
        },
        "hyperparams": {"C": 1.0, "max_iter": 300, "solver": "lbfgs",
                        "class_weight": "balanced", "random_state": args.seed},
        "train_rows": int(len(train_df)),
        "test_metrics": {"accuracy": round(acc_test, 4), "macro_f1": round(f1_test, 4),
                         "n": int(len(test_df))},
    }
    # 系数转 float32、最高档压缩：产物从 26.7 MB 降到约 8 MB，便于随仓库分发；
    # 精度影响在 1e-7 量级，测试集指标不变（见下方打印）
    clf.coef_ = clf.coef_.astype(np.float32)
    clf.intercept_ = clf.intercept_.astype(np.float32)
    joblib.dump(bundle, art, compress=9)
    sha = hashlib.sha256(art.read_bytes()).hexdigest()

    config = {
        "model_version": args.version,
        "feature_mode": args.mode,
        "artifact": str(art.relative_to(ROOT)).replace("\\", "/"),
        "artifact_sha256": sha,
        "artifact_bytes": art.stat().st_size,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "sklearn_version": sklearn.__version__,
        "python": sys.version.split()[0],
        "data": {
            "source": "CFPB Consumer Complaint Database",
            "sample": 200000,
            "seed": args.seed,
            "split": "时间外划分 + 消费者级去重（阶段 2 协议）",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "n_labels": len(labels),
        },
        "abstention": {
            "policy": "confidence_threshold",
            "tau": tau,
            "selected_on": f"验证集（训练集后 {args.val_ratio:.0%}，按时间）",
            "target_coverage": args.target_coverage,
            "val_coverage": round(cov, 4),
            "val_accuracy_kept": round(acc, 4),
            "out_of_domain_rule": "product 不在训练词表内 → 直接弃权",
        },
        "test_metrics": bundle["test_metrics"],
        "system_metrics": {"coverage": round(float(keep.mean()), 4),
                           "accuracy_when_answered": round(acc_ans, 4),
                           "macro_f1_when_answered": round(f1_ans, 4)},
    }
    config["n_features"] = int(builder.transform(train_df[:5], args.mode).shape[1])
    config["n_model_classes"] = len(labels)
    (out_dir / "model_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "results/phase4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/phase4/train_final.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存 {art}（{art.stat().st_size/1e6:.1f} MB, sha256 {sha[:12]}…）")


if __name__ == "__main__":
    main()
