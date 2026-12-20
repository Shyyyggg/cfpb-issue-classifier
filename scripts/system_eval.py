# -*- coding: utf-8 -*-
"""system_eval.py — A3 系统级评估（测试集 n=16,931）。

产出 results/phase4/system_eval.json，包含覆盖率、准确率、宏 F1、1,000 次
整行有放回 bootstrap 区间、弃权组/保留组差值、有/无叙事分层、阈值扫描、
延迟、异常输入、规则基线和模型卡元信息。所有值均来自实际运行。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import load_cached_split, temporal_validation_split  # noqa: E402
from src.features import complaints_to_frame  # noqa: E402
from src.service import Predictor  # noqa: E402

CONFIG = ROOT / "models/phase4/model_config.json"
BUNDLE = ROOT / "models/phase4/fusion_no_h_lr-v1.joblib"
CACHE = ROOT / "data/cache/split_200000_42_0.2_3fa4a185e4cc.pkl"


def _payload_from_row(row: pd.Series) -> Dict[str, Any]:
    payload = {
        "narrative": row["narrative"], "product": row["product"],
        "sub_product": row["sub_product"], "company": row["company"],
        "submitted_via": row["submitted_via"], "tags": row["tags"],
    }
    if row["state"] != "UNKNOWN":
        payload["state"] = row["state"]
    if row["zip3"] != "UNKNOWN":
        payload["zip_code"] = row["zip3"]
    return payload


BAD_INPUTS: List[Dict[str, Any]] = [
    {"name": "空对象", "payload": {}, "expect": "400/no_signal"},
    {"name": "只有空白叙事", "payload": {"narrative": "   "}, "expect": "400/no_signal"},
    {"name": "叙事类型错误", "payload": {"narrative": 12345}, "expect": "422 or 400"},
    {"name": "state 写成全名", "payload": {"product": "Credit card", "state": "California"},
     "expect": "400/invalid_field"},
    {"name": "叙事超长", "payload": {"narrative": "x" * 25000}, "expect": "400/too_long"},
    {"name": "请求体不是对象", "payload": [1, 2, 3], "expect": "422 or 400"},
    {"name": "域外产品线", "payload": {"product": "Crypto wallet", "narrative": "lost my keys"},
     "expect": "200/abstain:out_of_domain_product"},
    {"name": "只有产品无叙事", "payload": {"product": "Credit card"}, "expect": "200/(预测或弃权)"},
    {"name": "含未知字段", "payload": {"product": "Credit card", "foo_bar": "x"}, "expect": "200/warning"},
    {"name": "tags 传数组", "payload": {"product": "Credit card", "tags": ["A", "B"]},
     "expect": "200/tags 拼接"},
]


def _rule_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, float]:
    top = train_df.groupby("product")["issue"].agg(lambda s: s.value_counts().index[0])
    pred = test_df["product"].map(top).fillna(train_df["issue"].value_counts().index[0])
    labels = sorted(set(test_df["issue"]))
    return {
        "accuracy": round(float(accuracy_score(test_df["issue"], pred)), 4),
        "macro_f1": round(float(f1_score(test_df["issue"], pred, labels=labels,
                                          average="macro", zero_division=0)), 4),
    }


def _judge(case: Dict[str, Any]) -> bool:
    expect, status, detail = case["expect"], case["status"], case["detail"]
    if expect.startswith("400/"):
        return status == 400 and detail == expect.split("/", 1)[1]
    if expect.startswith("422"):
        return status in (400, 422)
    if expect.startswith("200/"):
        return status == 200
    if expect == "413":
        return status == 413
    return False


def _run_http_checks(cases: List[Dict[str, Any]], predictor: Predictor) -> List[Dict[str, Any]]:
    from fastapi.testclient import TestClient
    from scripts.serve_api import create_app

    client = TestClient(create_app(predictor=predictor))
    out = []
    for case in cases:
        resp = client.post("/predict", json=case["payload"])
        body = resp.json()
        if not isinstance(case["payload"], dict):
            detail = "not_dict"
        elif isinstance(body, dict) and "error" in body:
            detail = body["error"].get("code")
        elif isinstance(body, dict) and body.get("abstained"):
            detail = "abstain:" + str(body.get("abstain_reason"))
        else:
            detail = "ok"
        out.append({"name": case["name"], "status": resp.status_code,
                    "detail": detail, "expect": case["expect"]})
    resp = client.post("/predict", json={"narrative": "x" * 1_100_000})
    out.append({"name": "请求体过大", "status": resp.status_code,
                "detail": resp.json().get("error", {}).get("code"), "expect": "413"})
    return out


def _ci(values: np.ndarray) -> List[float]:
    return [float(round(np.percentile(values, 2.5), 4)),
            float(round(np.percentile(values, 97.5), 4))]


def _macro_f1(y, p, labels) -> float:
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def main() -> None:
    ap = argparse.ArgumentParser(description="阶段 4 A3 系统级评估")
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--n-latency", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results/phase4/system_eval.json"))
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    predictor = Predictor(joblib.load(args.bundle))
    if predictor.version != config["model_version"] or predictor.feature_mode != config["feature_mode"]:
        raise ValueError("bundle 与 model_config 的版本或特征模式不一致")
    split = load_cached_split(CACHE)
    train_df = complaints_to_frame(split["train"])
    test_df = complaints_to_frame(split["test"]).reset_index(drop=True)
    _, val_part = temporal_validation_split(split["train"], 0.15)
    labels = sorted(set(test_df["issue"]))
    y_all = test_df["issue"].to_numpy()

    X_all = predictor.builder.transform(test_df, predictor.feature_mode)
    proba_all = predictor.model.predict_proba(X_all)
    classes = list(predictor.model.classes_)
    top1 = np.array([classes[i] for i in proba_all.argmax(axis=1)], dtype=object)
    top_p = proba_all.max(axis=1)
    ood = np.array([p not in predictor.known_products and p != "UNKNOWN"
                    for p in test_df["product"]])
    low = top_p < predictor.tau
    abstain = ood | low
    answered = ~abstain
    correct = top1 == y_all

    cov = float(answered.mean())
    acc_ans = float(correct[answered].mean())
    f1_ans = _macro_f1(y_all[answered], top1[answered], labels)
    acc_forced = float(correct[abstain].mean()) if abstain.any() else 0.0
    acc_all = float(correct.mean())
    f1_all = _macro_f1(y_all, top1, labels)
    end_success = float((answered & correct).mean())

    # 1,000 次整行有放回 bootstrap（seed 42）
    rng = np.random.default_rng(args.seed)
    n = len(test_df)
    b_cov, b_acc, b_f1, b_end, b_diff = [], [], [], [], []
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, size=n)
        ans = answered[idx]
        corr = correct[idx]
        yb, pb, ab = y_all[idx], top1[idx], ans
        b_cov.append(float(ans.mean()))
        b_acc.append(float(corr[ans].mean()) if ans.any() else 0.0)
        b_f1.append(_macro_f1(yb[ab], pb[ab], labels) if ab.any() else 0.0)
        b_end.append(float((ans & corr).mean()))
        forced = float(corr[~ans].mean()) if (~ans).any() else 0.0
        b_diff.append((b_acc[-1] - forced) * 100.0)
    boot = {
        "n_boot": args.n_boot, "seed": args.seed, "method": "整行有放回重抽",
        "coverage_ci": _ci(np.asarray(b_cov)),
        "accuracy_when_answered_ci": _ci(np.asarray(b_acc)),
        "macro_f1_when_answered_ci": _ci(np.asarray(b_f1)),
        "end_to_end_success_ci": _ci(np.asarray(b_end)),
        "answered_minus_forced_pp_ci": [float(round(np.percentile(b_diff, 2.5), 2)),
                                        float(round(np.percentile(b_diff, 97.5), 2))],
    }

    by_narrative = {}
    has_narr = test_df["has_narrative"].to_numpy(dtype=bool)
    for key, mask in (("with_narrative", has_narr), ("without_narrative", ~has_narr)):
        ans = answered[mask]
        corr = correct[mask]
        by_narrative[key] = {
            "n": int(mask.sum()), "share": round(float(mask.mean()), 4),
            "n_answered": int(ans.sum()),
            "coverage": round(float(ans.mean()), 4) if mask.any() else 0.0,
            "accuracy_when_answered": round(float(corr[ans].mean()), 4) if ans.any() else 0.0,
            "macro_f1_when_answered": round(_macro_f1(y_all[mask][ans], top1[mask][ans], labels), 4) if ans.any() else 0.0,
            "mean_confidence": round(float(top_p[mask].mean()), 4) if mask.any() else 0.0,
        }

    # 延迟：抽样单条调用（含校验、特征、推理、组装）
    rng_lat = np.random.default_rng(args.seed)
    n_lat = min(args.n_latency, len(test_df))
    idx_lat = rng_lat.choice(len(test_df), size=n_lat, replace=False)
    lat = np.array([predictor.predict(_payload_from_row(test_df.iloc[i])).latency_ms for i in idx_lat])
    latency = {
        "n": int(n_lat), "mean_ms": round(float(lat.mean()), 2),
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2),
        "max_ms": round(float(lat.max()), 2),
        "throughput_per_s": round(float(1000.0 / lat.mean()), 1),
    }

    sweep = []
    for tau in np.round(np.arange(0.0, 0.55, 0.025), 3):
        keep = (~ood) & (top_p >= tau)
        sweep.append({
            "tau": float(tau), "coverage": round(float(keep.mean()), 4),
            "accuracy": round(float(correct[keep].mean()), 4) if keep.any() else 0.0,
            "macro_f1": round(_macro_f1(y_all[keep], top1[keep], labels), 4) if keep.any() else 0.0,
        })

    http_cases = _run_http_checks(BAD_INPUTS, predictor)
    for case in http_cases:
        case["pass"] = _judge(case)
    robust_passed = sum(1 for c in http_cases if c["pass"])
    baseline = _rule_baseline(train_df, test_df)

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "model_version": predictor.version,
        "feature_mode": predictor.feature_mode,
        "tau": predictor.tau,
        "model": {
            "artifact": str(Path(args.bundle).resolve().relative_to(ROOT)).replace("\\", "/"),
            "artifact_sha256": config.get("artifact_sha256"),
            "artifact_bytes": config.get("artifact_bytes"),
            "git_commit": config.get("git_commit"),
            "sklearn_version": config.get("sklearn_version"),
            "n_features": int(predictor.info()["features"]),
            "n_labels": len(classes),
            "n_train_rows": len(train_df), "n_val_rows": len(val_part),
            "validation": predictor.policy,
            "tau_candidates": [round(float(x), 3) for x in np.round(np.arange(0.0, 0.55, 0.025), 3)],
            "config_test_metrics": config.get("test_metrics"),
            "config_system_metrics": config.get("system_metrics"),
        },
        "test_set": {"n": int(len(test_df)), "n_labels": len(labels),
                     "sampled_for_latency": int(n_lat)},
        "task": {
            "coverage": round(cov, 4),
            "accuracy_when_answered": round(acc_ans, 4),
            "macro_f1_when_answered": round(f1_ans, 4),
            "accuracy_all_including_abstain": round(acc_all, 4),
            "macro_f1_all_including_abstain": round(f1_all, 4),
            "end_to_end_success": round(end_success, 4),
            "abstain_rate": round(float(abstain.mean()), 4),
            "abstain_reasons": {"out_of_domain_product": int(ood.sum()),
                                "low_confidence": int(low.sum()), "both": int((ood & low).sum())},
            "accuracy_if_forced_on_abstained": round(acc_forced, 4),
            "answered_minus_forced_pp": round((acc_ans - acc_forced) * 100.0, 2),
            "n_answered": int(answered.sum()), "n_abstained": int(abstain.sum()),
        },
        "bootstrap": boot,
        "by_narrative": by_narrative,
        "latency": latency,
        "sweep": sweep,
        "robustness": {"cases": http_cases, "passed": robust_passed, "total": len(http_cases)},
        "baseline_product_rule": baseline,
        "comparison": {
            "system_minus_rule_accuracy": round(acc_ans - baseline["accuracy"], 4),
            "system_minus_rule_macro_f1": round(f1_ans - baseline["macro_f1"], 4),
            "macro_f1_ratio_vs_rule": round(f1_ans / baseline["macro_f1"], 2),
            "note": "规则基线不可弃权、无置信度；比较的是保留集指标",
        },
    }

    demo_path = ROOT / "results/phase4/demo.json"
    if demo_path.exists():
        demo = json.loads(demo_path.read_text(encoding="utf-8"))
        if demo.get("model_version") == predictor.version:
            payload["demo"] = demo

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"覆盖率 {cov:.1%}  准确率 {acc_ans:.4f}  宏F1 {f1_ans:.4f}")
    print(f"弃权组强行回答 {acc_forced:.4f}  差值 {payload['task']['answered_minus_forced_pp']:+.2f} pp "
          f"CI {boot['answered_minus_forced_pp_ci']}")
    print(f"异常输入 {robust_passed}/{len(http_cases)}；延迟 p95 {latency['p95_ms']} ms")
    print("saved", out)


if __name__ == "__main__":
    main()
