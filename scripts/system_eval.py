# -*- coding: utf-8 -*-
"""system_eval.py — 阶段 4 的系统级评估（不是模型级）。

评估的是"整个系统对目标用户是否可靠"，所以除了准确率，还要回答：
  * 覆盖率与弃权质量：弃权的那部分是不是真的更难？
  * 延迟：单条端到端耗时（校验 + 特征 + 推理 + 组装），p50/p95/p99；
  * 异常输入：10 类坏输入是否都被干净拒绝、有没有 5xx；
  * 与规则基线的对照：阶段 1 的 product_rule 在同样测试集上的表现。

所有数字写进 results/phase4/system_eval.json，报告里的表格由它生成。

用法：
    python -m scripts.system_eval [--n-latency 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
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

from src.experiment import load_cached_split  # noqa: E402
from src.features import complaints_to_frame  # noqa: E402
from src.service import InputError, Predictor  # noqa: E402

BUNDLE = ROOT / "models/phase4/fusion_lr-v1.joblib"
CACHE = ROOT / "data/cache/split_200000_42_0.2_3fa4a185e4cc.pkl"


def _payload_from_row(row: pd.Series) -> Dict[str, Any]:
    payload = {
        "narrative": row["narrative"],
        "product": row["product"],
        "sub_product": row["sub_product"],
        "company": row["company"],
        "submitted_via": row["submitted_via"],
        "tags": row["tags"],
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
    {"name": "只有产品无叙事", "payload": {"product": "Credit card"},
     "expect": "200/(预测或弃权)"},
    {"name": "含未知字段", "payload": {"product": "Credit card", "foo_bar": "x"},
     "expect": "200/warning"},
    {"name": "tags 传数组", "payload": {"product": "Credit card", "tags": ["A", "B"]},
     "expect": "422 or 400 或 200/tags 拼接"},
]


def _rule_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, float]:
    """阶段 1 的 product_rule：每个 product 判给它最高频的 issue。"""
    top = train_df.groupby("product")["issue"].agg(lambda s: s.value_counts().index[0])
    pred = test_df["product"].map(top).fillna(train_df["issue"].value_counts().index[0])
    labels = sorted(set(test_df["issue"]))     # 与阶段 3 一致：用测试集出现的 75 类
    return {
        "accuracy": round(float(accuracy_score(test_df["issue"], pred)), 4),
        "macro_f1": round(float(f1_score(test_df["issue"], pred, labels=labels,
                                          average="macro", zero_division=0)), 4),
    }


def _judge(case: Dict[str, Any]) -> bool:
    """按 expect 字符串判定：400/code 要码对得上，422 允许 FastAPI 抢先拒绝，200 只看状态。"""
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


def _run_http_checks(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """用 FastAPI TestClient 走真实 HTTP 路径，确认状态码与错误体。"""
    from fastapi.testclient import TestClient

    from scripts.serve_api import create_app

    client = TestClient(create_app())
    out = []
    for case in cases:
        payload = case["payload"]
        if isinstance(payload, dict):
            resp = client.post("/predict", json=payload)
            body = resp.json()
            detail = (
                body.get("error", {}).get("code")
                if isinstance(body, dict) and "error" in body
                else ("abstain:" + str(body.get("abstain_reason")) if body.get("abstained")
                      else "ok")
            )
        else:
            resp = client.post("/predict", json=payload)
            detail = "not_dict"
        out.append({"name": case["name"], "status": resp.status_code, "detail": detail,
                    "expect": case["expect"]})
    # 超大请求体单独测（中间件）
    big = {"narrative": "x" * 1_100_000}
    resp = client.post("/predict", json=big)
    out.append({"name": "请求体过大", "status": resp.status_code,
                "detail": resp.json().get("error", {}).get("code"), "expect": "413"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="阶段 4 系统级评估")
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--n-latency", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    predictor = Predictor(joblib.load(args.bundle))
    payload_split = load_cached_split(CACHE)
    train_df = complaints_to_frame(payload_split["train"])
    test_df = complaints_to_frame(payload_split["test"])
    labels = sorted(set(test_df["issue"]))     # 与阶段 3 一致：用测试集出现的 75 类
    y = test_df["issue"].to_numpy()

    # ---- 1) 全测试集：覆盖率、给出答案时的准确率、弃权是否挡错 ----
    # 指标用整批算（快且稳定）；延迟另用抽样单条调用测，避免批处理的均摊失真
    test_df = test_df.reset_index(drop=True)
    X_all = predictor.builder.transform(test_df, "fusion")
    proba_all = predictor.model.predict_proba(X_all)
    classes = list(predictor.model.classes_)
    top1 = np.array([classes[i] for i in proba_all.argmax(axis=1)], dtype=object)
    top_p = proba_all.max(axis=1)

    ood = np.array([p not in predictor.known_products and p != "UNKNOWN"
                    for p in test_df["product"]])
    low = top_p < predictor.tau
    abstain = ood | low
    answered = ~abstain
    y_all = test_df["issue"].to_numpy()

    cov = float(answered.mean())
    acc_ans = float(accuracy_score(y_all[answered], top1[answered]))
    f1_ans = float(f1_score(y_all[answered], top1[answered], labels=labels,
                            average="macro", zero_division=0))
    # 弃权组的"若强行回答"准确率：比弃权组整体准确率更有意义——它说明挡掉的是不是错误
    acc_forced_on_abstained = float(accuracy_score(y_all[abstain], top1[abstain])) \
        if abstain.any() else 0.0
    acc_all = float(accuracy_score(y_all, np.where(answered, top1, "")))

    # ---- 1b) 延迟：抽样单条调用（含校验、特征、推理、组装）----
    rng = np.random.default_rng(args.seed)
    n = min(args.n_latency, len(test_df))
    idx = rng.choice(len(test_df), size=n, replace=False)
    latencies = []
    for i in idx:
        result = predictor.predict(_payload_from_row(test_df.iloc[i]))
        latencies.append(result.latency_ms)
    lat = np.array(latencies)
    latency = {
        "n": int(n),
        "mean_ms": round(float(lat.mean()), 2),
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "p99_ms": round(float(np.percentile(lat, 99)), 2),
        "max_ms": round(float(lat.max()), 2),
        "throughput_per_s": round(float(1000.0 / lat.mean()), 1),
    }

    # ---- 2) 阈值扫描（覆盖率-准确率权衡，供报告作图）----
    sweep = []
    for tau in np.round(np.arange(0.0, 0.55, 0.025), 3):
        keep = (~ood) & (top_p >= tau)
        sweep.append({
            "tau": float(tau),
            "coverage": round(float(keep.mean()), 4),
            "accuracy": round(float(accuracy_score(y_all[keep], top1[keep])), 4) if keep.any() else 0.0,
            "macro_f1": round(float(f1_score(y_all[keep], top1[keep], labels=labels,
                                             average="macro", zero_division=0)), 4)
            if keep.any() else 0.0,
        })

    # ---- 3) 异常输入 ----
    http_cases = _run_http_checks(BAD_INPUTS)
    for case in http_cases:
        case["pass"] = _judge(case)
    robust_passed = sum(1 for c in http_cases if c["pass"])

    # ---- 4) 规则基线 ----
    baseline = _rule_baseline(train_df, test_df)

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "model_version": predictor.version,
        "tau": predictor.tau,
        "test_set": {"n": int(len(test_df)), "n_labels": len(labels),
                     "sampled_for_latency": int(n)},
        "task": {
            "coverage": round(cov, 4),
            "accuracy_when_answered": round(acc_ans, 4),
            "macro_f1_when_answered": round(f1_ans, 4),
            "accuracy_all_including_abstain": round(acc_all, 4),
            "end_to_end_success": round(cov * acc_ans, 4),
            "abstain_rate": round(float(abstain.mean()), 4),
            "abstain_reasons": {"out_of_domain_product": int(ood.sum()), "low_confidence": int(low.sum())},
            "accuracy_if_forced_on_abstained": round(acc_forced_on_abstained, 4),
            "n_answered": int(answered.sum()),
            "n_abstained": int(abstain.sum()),
        },
        "latency": latency,
        "sweep": sweep,
        "robustness": {"cases": http_cases, "passed": robust_passed, "total": len(http_cases)},
        "baseline_product_rule": baseline,
        "comparison": {
            "system_minus_rule_accuracy": round(acc_ans - baseline["accuracy"], 4),
            "system_minus_rule_macro_f1": round(f1_ans - baseline["macro_f1"], 4),
            "note": "规则基线不可弃权、无置信度；比较的是保留集指标",
        },
    }

    out = ROOT / "results/phase4/system_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"覆盖率 {cov:.1%}  给出答案的准确率 {acc_ans:.4f}  宏F1 {f1_ans:.4f}")
    print(f"弃权组若强行回答的准确率 {acc_forced_on_abstained:.4f}（低于保留集说明弃权在挡错）")
    print(f"延迟 p50 {latency['p50_ms']} ms  p95 {latency['p95_ms']} ms  p99 {latency['p99_ms']} ms")
    print(f"异常输入 {robust_passed}/{len(http_cases)} 通过")
    print(f"规则基线 准确率 {baseline['accuracy']}  宏F1 {baseline['macro_f1']}")
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
