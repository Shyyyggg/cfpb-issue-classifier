# -*- coding: utf-8 -*-
"""phase5_calibration.py — 阶段 5 扩展的受控评估。

扩展：Platt 置信度校准（主方案）与保序校准（对照）+ 风险受控弃权。
协议：
  1. 固定 split（阶段 2 同一 cache）拆 train/fit（85%）与 calibration（15%）；
  2. 在 fit 上训练与阶段 4 同配置的 A3 基座模型（feature_mode=fusion_no_indicator）；
  3. 在 calibration 上：选基座 τ（目标覆盖率 0.88，与阶段 4 同协议）、拟合
     Platt 校准器（主方案，严格单调）与 isotonic 校准器（对照，会产生平台）；
     按“与基座相同的 validation 覆盖率”选校准后的弃权阈值；
  4. 在固定测试集（n=16,931）上一次性比较 B0 / E1(Platt) / E2(Isotonic)，
     并做 1,000 次整行 paired bootstrap。
输出：results/phase5/calibration_eval.json；策略：models/phase5/calibration_policy.json。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import (  # noqa: E402
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    expected_calibration_error,
    reliability_bins,
)
from src.experiment import load_cached_split, temporal_validation_split  # noqa: E402
from src.features import FeatureBuilder, complaints_to_frame  # noqa: E402

CACHE = ROOT / "data/cache/split_200000_42_0.2_3fa4a185e4cc.pkl"
MODE = "fusion_no_indicator"
SEED = 42
TARGET_COVERAGE = 0.88
TAU_GRID = np.round(np.arange(0.00, 0.55, 0.025), 3)
RISK_TARGETS = [0.65, 0.68, 0.70, 0.72]


def _fit_a3(df: pd.DataFrame, seed: int = SEED):
    builder = FeatureBuilder(svd_components=0, seed=seed).fit(df)
    clf = LogisticRegression(
        C=1.0, max_iter=300, solver="lbfgs", class_weight="balanced", random_state=seed
    )
    clf.fit(builder.transform(df, MODE), df["issue"])
    return builder, clf


def _top1(proba: np.ndarray, classes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = proba.argmax(axis=1)
    return np.asarray(classes, dtype=object)[order], proba.max(axis=1)


def _ood(df: pd.DataFrame, known_products: set) -> np.ndarray:
    return np.array([p not in known_products and p != "UNKNOWN" for p in df["product"]],
                    dtype=bool)


def _macro_f1(y_true, y_pred, labels) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def _pick_threshold(score: np.ndarray, covered_target: float,
                    correct: np.ndarray, candidates: np.ndarray) -> Tuple[float, float, float]:
    """在候选阈值中选覆盖率最接近目标者；同覆盖率取准确率更高者。"""
    best = None
    for tau in candidates:
        keep = score >= tau
        if not keep.any():
            continue
        cov = float(keep.mean())
        acc = float(correct[keep].mean())
        key = (round(abs(cov - covered_target), 4), -acc)
        if best is None or key < best[0]:
            best = (key, float(tau), cov, acc)
    _, tau, cov, acc = best
    return tau, cov, acc


def _metrics(method: Dict[str, Any], df: pd.DataFrame, y: np.ndarray, pred: np.ndarray,
             correct: np.ndarray, score: np.ndarray, answered: np.ndarray,
             labels: List[str], in_domain: np.ndarray) -> Dict[str, Any]:
    cov = float(answered.mean())
    ans = answered
    return {
        "method": method["name"],
        "coverage": round(cov, 4),
        "n_answered": int(ans.sum()),
        "abstain_rate": round(float(1.0 - cov), 4),
        "accuracy_when_answered": round(float(correct[ans].mean()), 4) if ans.any() else 0.0,
        "macro_f1_when_answered": round(_macro_f1(y[ans], pred[ans], labels), 4) if ans.any() else 0.0,
        "end_to_end_success": round(float((ans & correct).mean()), 4),
        "ece_15bin": round(expected_calibration_error(score[in_domain], correct[in_domain]), 4),
        "brier": round(brier_score(score[in_domain], correct[in_domain]), 4),
        "ece_15bin_answered": round(expected_calibration_error(score[ans], correct[ans]), 4) if ans.any() else 0.0,
    }


def _by_narrative(method: Dict[str, Any], df: pd.DataFrame, y: np.ndarray, pred: np.ndarray,
                  correct: np.ndarray, score: np.ndarray, answered: np.ndarray,
                  labels: List[str], in_domain: np.ndarray, has_narr: np.ndarray) -> Dict[str, Any]:
    out = {}
    for key, mask in (("with_narrative", has_narr), ("without_narrative", ~has_narr)):
        m = mask & in_domain
        ans = answered[m]
        out[key] = {
            "n": int(m.sum()),
            "share": round(float(m.sum() / max(in_domain.sum(), 1)), 4),
            "coverage": round(float(ans.mean()), 4) if m.any() else 0.0,
            "n_answered": int(ans.sum()),
            "accuracy_when_answered": round(float(correct[m][ans].mean()), 4) if ans.any() else 0.0,
            "macro_f1_when_answered": round(_macro_f1(y[m][ans], pred[m][ans], labels), 4) if ans.any() else 0.0,
            "mean_confidence": round(float(score[m].mean()), 4) if m.any() else 0.0,
            "ece_15bin": round(expected_calibration_error(score[m], correct[m]), 4) if m.any() else 0.0,
        }
    return out


def _risk_threshold(score: np.ndarray, correct: np.ndarray, max_error: float) -> float:
    """在 calibration 上选满足“已回答错误率 ≤ max_error”的最高覆盖率阈值。"""
    candidates = np.unique(score)
    candidates = np.concatenate(([0.0], candidates))
    best_tau = 1.0
    best_cov = -1.0
    for tau in candidates:
        keep = score >= tau
        if not keep.any():
            continue
        err = 1.0 - float(correct[keep].mean())
        cov = float(keep.mean())
        if err <= max_error and cov > best_cov:
            best_cov, best_tau = cov, float(tau)
    return best_tau


def main() -> None:
    ap = argparse.ArgumentParser(description="阶段 5 校准扩展受控评估")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(ROOT / "results/phase5/calibration_eval.json"))
    ap.add_argument("--policy", default=str(ROOT / "models/phase5/calibration_policy.json"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    split = load_cached_split(args.cache)
    fit_part, val_part = temporal_validation_split(split["train"], 0.15)
    fit_df = complaints_to_frame(fit_part).reset_index(drop=True)
    val_df = complaints_to_frame(val_part).reset_index(drop=True)
    test_df = complaints_to_frame(split["test"]).reset_index(drop=True)

    t0 = time.time()
    builder, clf = _fit_a3(fit_df, args.seed)
    train_seconds = round(time.time() - t0, 1)
    classes = np.asarray(clf.classes_, dtype=object)
    known_products = set(builder.encoder_.categories_[0])

    X_val = builder.transform(val_df, MODE)
    proba_val = clf.predict_proba(X_val)
    pred_val, conf_val = _top1(proba_val, classes)
    y_val = val_df["issue"].to_numpy()
    correct_val = (pred_val == y_val)
    hn_val = val_df["has_narrative"].to_numpy(bool)
    ood_val = _ood(val_df, known_products)
    domain_val = ~ood_val

    # ---- B0：阶段 4 同协议选 τ（目标覆盖率 0.88） ----
    tau_base, val_cov_base, val_acc_base = _pick_threshold(
        conf_val, TARGET_COVERAGE, correct_val, TAU_GRID)
    base_val_answered = domain_val & (conf_val >= tau_base)

    # ---- 校准器：Platt（主方案，严格单调）与 Isotonic（对照，会产生平台） ----
    cal_platt = PlattCalibrator().fit(conf_val[domain_val], correct_val[domain_val])
    cal_iso = IsotonicCalibrator().fit(conf_val[domain_val], correct_val[domain_val])
    score_platt_val = cal_platt.predict(conf_val)
    score_iso_val = cal_iso.predict(conf_val)

    # 校准后阈值：
    # E1 Platt 严格单调，直接把阶段 4 的 τ 映射到校准尺度（g(τ)），
    # 因而与 B0 保持完全相同的 operating point（同覆盖率、同答案集）。
    tau_e1 = float(cal_platt.predict(np.array([tau_base]))[0])
    keep_e1_val = domain_val & (score_platt_val >= tau_e1)
    val_cov_e1 = float(keep_e1_val.mean())
    val_acc_e1 = float(correct_val[keep_e1_val].mean())
    # E2 Isotonic 有平台，只能按目标覆盖率网格选阈值；平台导致无法复现基线 operating point。
    cand = np.round(np.linspace(0.01, 0.999, 199), 3)
    tau_e2, val_cov_e2, val_acc_e2 = _pick_threshold(
        score_iso_val, val_cov_base, correct_val, cand)

    # ---- 测试集（一次性） ----
    X_test = builder.transform(test_df, MODE)
    proba_test = clf.predict_proba(X_test)
    pred_test, conf_test = _top1(proba_test, classes)
    y_test = test_df["issue"].to_numpy()
    correct_test = (pred_test == y_test)
    hn_test = test_df["has_narrative"].to_numpy(bool)
    ood_test = _ood(test_df, known_products)
    domain_test = ~ood_test
    labels_test = sorted(set(y_test))
    score_platt_test = cal_platt.predict(conf_test)
    score_iso_test = cal_iso.predict(conf_test)

    methods = {
        "B0_raw_a3": {"name": "B0 原始 A3（阶段 4 基线）", "score": conf_test,
                      "answered": domain_test & (conf_test >= tau_base), "tau": tau_base},
        "E1_platt": {"name": "E1 Platt 校准（主方案）", "score": score_platt_test,
                     "answered": domain_test & (score_platt_test >= tau_e1), "tau": tau_e1},
        "E2_isotonic": {"name": "E2 Isotonic 校准（对照）", "score": score_iso_test,
                        "answered": domain_test & (score_iso_test >= tau_e2), "tau": tau_e2},
    }
    val_scores = {"B0_raw_a3": conf_val, "E1_platt": score_platt_val,
                  "E2_isotonic": score_iso_val}

    results = {}
    for key, m in methods.items():
        results[key] = _metrics(m, test_df, y_test, pred_test, correct_test,
                                m["score"], m["answered"], labels_test, domain_test)
        results[key]["tau"] = round(float(m["tau"]), 3)
        results[key]["by_narrative"] = _by_narrative(
            m, test_df, y_test, pred_test, correct_test, m["score"], m["answered"],
            labels_test, domain_test, hn_test)

    # ---- 1,000 次整行 paired bootstrap ----
    rng = np.random.default_rng(args.seed)
    n = len(test_df)
    keys = list(methods.keys())
    boot_vals = {k: {m: [] for m in ["coverage", "accuracy_when_answered", "macro_f1_when_answered",
                                     "end_to_end_success", "ece_15bin", "brier"]}
                 for k in keys}
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_test[idx]
        pred_b = pred_test[idx]
        corr_b = correct_test[idx]
        dom_b = domain_test[idx]
        for key in keys:
            ans_b = methods[key]["answered"][idx]
            sc_b = methods[key]["score"][idx]
            boot_vals[key]["coverage"].append(float(ans_b.mean()))
            boot_vals[key]["accuracy_when_answered"].append(
                float(corr_b[ans_b].mean()) if ans_b.any() else 0.0)
            boot_vals[key]["macro_f1_when_answered"].append(
                _macro_f1(y_b[ans_b], pred_b[ans_b], labels_test) if ans_b.any() else 0.0)
            boot_vals[key]["end_to_end_success"].append(float((ans_b & corr_b).mean()))
            boot_vals[key]["ece_15bin"].append(
                expected_calibration_error(sc_b[dom_b], corr_b[dom_b]))
            boot_vals[key]["brier"].append(brier_score(sc_b[dom_b], corr_b[dom_b]))

    def ci(a):
        a = np.asarray(a, dtype=float)
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    boot = {"n_boot": args.n_boot, "seed": args.seed, "method": "整行有放回 paired bootstrap",
            "point": {}, "ci": {}, "diff_vs_B0": {}}
    for key in keys:
        boot["ci"][key] = {m: ci(boot_vals[key][m]) for m in boot_vals[key]}
        boot["point"][key] = {m: float(np.mean(boot_vals[key][m])) for m in boot_vals[key]}
    for key in ["E1_platt", "E2_isotonic"]:
        d = {}
        for m in ["accuracy_when_answered", "macro_f1_when_answered", "end_to_end_success",
                  "ece_15bin", "brier"]:
            arr = np.asarray(boot_vals[key][m]) - np.asarray(boot_vals["B0_raw_a3"][m])
            d[m] = {"diff_pp": round(float(arr.mean()), 4), "ci": ci(arr)}
        boot["diff_vs_B0"][key] = d

    # ---- 可靠性分箱 ----
    reliability = {}
    for key, m in methods.items():
        reliability[key] = reliability_bins(m["score"][domain_test], correct_test[domain_test])

    # ---- 目标风险阈值（在 calibration 上选，在测试上验收） ----
    risk_control = {}
    for key, m in methods.items():
        vscore = val_scores[key]
        rows = []
        for target in RISK_TARGETS:
            tau_r = _risk_threshold(vscore, correct_val, target)
            ans = domain_test & (m["score"] >= tau_r)
            err = float(1.0 - correct_test[ans].mean()) if ans.any() else 0.0
            rows.append({
                "target_max_error": target, "tau": round(float(tau_r), 3),
                "test_coverage": round(float(ans.mean()), 4),
                "test_error_when_answered": round(err, 4),
                "target_met_on_test": bool(ans.any() and err <= target),
            })
        risk_control[key] = rows

    # ---- 成本：校准开销 ----
    scale = 50
    t0 = time.perf_counter()
    for _ in range(scale):
        _ = cal_platt.predict(conf_test)
    ms_per_1000 = (time.perf_counter() - t0) * 1000.0 / scale

    # ---- 分数粒度诊断：isotonic 平台会压低可用的 operating point ----
    score_diag = {}
    for key, m in methods.items():
        vals, counts = np.unique(np.round(m["score"][domain_test], 6), return_counts=True)
        score_diag[key] = {
            "n_unique_scores": int(vals.size),
            "largest_tie_share": round(float(counts.max() / counts.sum()), 4),
        }

    # ---- 部署迁移核对：把同一校准层套到阶段 4 已部署产物上 ----
    # 参数仍来自 calibration 段，不在测试集上拟合；只核对“不重训、只加一层”时
    # 分数尺度是否仍能把原始置信度校准到位。
    transfer: Dict[str, Any] = {}
    art = ROOT / "models/phase4/fusion_no_h_lr-v1.joblib"
    if art.exists():
        bundle = joblib.load(art)
        X_dep = bundle["builder"].transform(test_df, bundle["feature_mode"])
        proba_dep = bundle["model"].predict_proba(X_dep)
        pred_dep = bundle["model"].classes_[proba_dep.argmax(axis=1)]
        conf_dep = proba_dep.max(axis=1)
        correct_dep = (pred_dep == y_test)
        dom_dep = ~_ood(test_df, set(bundle["builder"].encoder_.categories_[0]))
        tau_dep = float(cal_platt.predict(np.array([0.2]))[0])
        sc_dep = cal_platt.predict(conf_dep)
        transfer = {
            "artifact": "models/phase4/fusion_no_h_lr-v1.joblib",
            "n": int(len(test_df)),
            "raw_ece_15bin": round(expected_calibration_error(conf_dep[dom_dep], correct_dep[dom_dep]), 4),
            "raw_brier": round(brier_score(conf_dep[dom_dep], correct_dep[dom_dep]), 4),
            "raw_coverage_at_tau_0p2": round(float(((conf_dep >= 0.2) & dom_dep).mean()), 4),
            "platt_ece_15bin": round(expected_calibration_error(sc_dep[dom_dep], correct_dep[dom_dep]), 4),
            "platt_brier": round(brier_score(sc_dep[dom_dep], correct_dep[dom_dep]), 4),
            "platt_coverage_at_mapped_tau": round(float(((sc_dep >= tau_dep) & dom_dep).mean()), 4),
            "tau_base": 0.2,
            "tau_platt_mapped": round(tau_dep, 4),
            "mean_conf_raw": round(float(conf_dep[dom_dep].mean()), 4),
            "mean_conf_platt": round(float(sc_dep[dom_dep].mean()), 4),
            "note": "校准参数只来自 calibration 段（85% 基座模型）；对已部署 A3 产物做迁移核对，不重训、不放宽阈值",
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "extension": "Platt top-1 confidence calibration + risk-controlled abstention",
        "protocol": {
            "cache": str(Path(args.cache).relative_to(ROOT)).replace("\\", "/"),
            "split": "同一阶段 2 时间外 + 消费者去重 split；train 内部再按时间 85/15 拆 fit/calibration",
            "fit_rows": int(len(fit_df)), "calibration_rows": int(len(val_df)),
            "test_rows": int(len(test_df)), "feature_mode": MODE,
            "base_model": "A3 同配置 LR(C=1.0, max_iter=300, lbfgs, class_weight=balanced, seed=42)",
            "test_usage": "固定测试集此前已用于阶段 4 基线报告；本扩展只评估一次，阈值与校准器均未在测试集上调整",
            "target_coverage_validation": TARGET_COVERAGE,
            "calibration_eval_on": "in-domain test rows (OOD rows always abstain)",
            "seed": args.seed,
        },
        "fit": {"train_seconds": train_seconds},
        "validation": {
            "n": int(len(val_df)),
            "baseline_tau": round(float(tau_base), 3),
            "baseline_coverage": round(val_cov_base, 4),
            "baseline_accuracy": round(val_acc_base, 4),
            "E1_platt_tau": round(float(tau_e1), 3), "E1_platt_coverage": round(val_cov_e1, 4),
            "E1_platt_accuracy": round(val_acc_e1, 4),
            "E2_isotonic_tau": round(float(tau_e2), 3), "E2_isotonic_coverage": round(val_cov_e2, 4),
            "E2_isotonic_accuracy": round(val_acc_e2, 4),
            "platt_slope": round(float(cal_platt.slope), 4),
            "platt_intercept": round(float(cal_platt.intercept), 4),
            "ece_baseline_val": round(expected_calibration_error(conf_val[domain_val], correct_val[domain_val]), 4),
            "ece_E1_platt_val": round(expected_calibration_error(score_platt_val[domain_val], correct_val[domain_val]), 4),
            "ece_E2_isotonic_val": round(expected_calibration_error(score_iso_val[domain_val], correct_val[domain_val]), 4),
        },
        "test": {
            "n": int(len(test_df)), "n_in_domain": int(domain_test.sum()),
            "n_ood": int(ood_test.sum()), "n_with_narrative": int((domain_test & hn_test).sum()),
            "n_without_narrative": int((domain_test & ~hn_test).sum()),
            "n_labels": len(labels_test),
        },
        "results": results,
        "bootstrap": boot,
        "reliability": reliability,
        "risk_control": risk_control,
        "score_diagnostics": score_diag,
        "cost": {
            "calibration_predict_ms_per_1000": round(float(ms_per_1000), 3),
            "platt_parameters": 2,
            "isotonic_breakpoints": int(len(cal_iso.to_dict()["x"])),
            "retrain_seconds_for_controlled_eval": train_seconds,
            "note": "LR 推理成本不变；Platt 只是 2 个参数的闭式函数，开销可忽略",
        },
        "calibrators": {
            "platt": cal_platt.to_dict(),
            "isotonic": cal_iso.to_dict(),
        },
        "transfer_check": transfer,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    policy = {
        "model_version": "fusion_no_h_lr-v1 + platt-calibration-v1",
        "base_feature_mode": MODE,
        "base_train_rows": int(len(fit_df)),
        "calibration_rows": int(len(val_df)),
        "tau_base": round(float(tau_base), 3),
        "tau_platt": round(float(tau_e1), 3),
        "tau_isotonic": round(float(tau_e2), 3),
        "platt": payload["calibrators"]["platt"],
        "isotonic_reference_only": payload["calibrators"]["isotonic"],
        "recommended": "E1_platt",
        "transfer_check": transfer,
        "note": "Platt 严格单调，保留阶段 4 的全部 operating point；isotonic 仅作对照，不推荐上线",
    }
    pol = Path(args.policy)
    pol.parent.mkdir(parents=True, exist_ok=True)
    pol.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")

    for key, r in results.items():
        print(f"{key}: cov={r['coverage']:.4f} acc={r['accuracy_when_answered']:.4f} "
              f"f1={r['macro_f1_when_answered']:.4f} ece={r['ece_15bin']:.4f} brier={r['brier']:.4f}")
    print("saved", out, "and", pol)


if __name__ == "__main__":
    main()
