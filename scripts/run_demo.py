# -*- coding: utf-8 -*-
"""run_demo.py — 生成三个端到端演示场景（要求 6）。

三个场景各有分工：
    1. 正常成功：模型给出高置信度且正确的类别；
    2. 困难但有效：置信度贴着阈值、仍然判对的边界样本（说明系统在"没把握但有依据"
       时仍能给可用答案，而不是一律弃权）；
    3. 失败或弃权：一个是域外产品线被规则拦下，一个是被低置信弃权、且弃权前
       会判错的样本（说明弃权确实在挡错误）。

产物：
    demo/inputs/case{1,2,3}.json     可直接 curl 的请求体
    results/phase4/demo.json         请求 + 响应 + 真值 + 说明
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import load_cached_split  # noqa: E402
from src.features import complaints_to_frame  # noqa: E402
from src.service import Predictor  # noqa: E402

BUNDLE = ROOT / "models/phase4/fusion_no_h_lr-v1.joblib"
CACHE = ROOT / "data/cache/split_200000_42_0.2_3fa4a185e4cc.pkl"


def _payload(row, keep_narrative: int = 340) -> dict:
    """演示用的请求体：叙事实截断到 keep_narrative 字，其余字段照传。"""
    payload = {
        "narrative": row["narrative"][:keep_narrative],
        "product": row["product"],
        "sub_product": row["sub_product"],
        "company": row["company"],
    }
    if row["state"] != "UNKNOWN":
        payload["state"] = row["state"]
    if row["tags"] != "UNKNOWN":
        payload["tags"] = row["tags"]
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="生成阶段 4 演示场景")
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    predictor = Predictor(joblib.load(args.bundle))
    split = load_cached_split(CACHE)
    test_df = complaints_to_frame(split["test"])

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(test_df))

    cases: list[dict] = []
    used = set()

    def add(name, idx, note, gt_override=None, payload_override=None):
        row = test_df.iloc[idx]
        payload = payload_override if payload_override is not None else _payload(row)
        result = predictor.predict(payload).to_dict()
        cases.append({
            "name": name,
            "note": note,
            "request": payload,
            "response": result,
            "ground_truth": gt_override if gt_override is not None else row["issue"],
            "complaint_id": str(row.get("complaint_id", "")),
        })
        used.add(int(idx))

    # 场景 1：高置信度且正确
    for idx in order:
        row = test_df.iloc[idx]
        if not row["narrative"] or len(row["narrative"]) < 200:
            continue
        r = predictor.predict(_payload(row))
        if not r.abstained and r.label == row["issue"] and r.confidence >= 0.60:
            add("1 正常成功", int(idx), "叙事完整、置信度高于 τ 且判对，系统直接给出类别。")
            break

    # 场景 2：困难但有效（置信度刚过阈值，仍然判对）
    for idx in order:
        if int(idx) in used:
            continue
        row = test_df.iloc[idx]
        if not row["narrative"]:
            continue
        r = predictor.predict(_payload(row))
        if (not r.abstained and r.label == row["issue"]
                and predictor.tau <= r.confidence < predictor.tau + 0.06):
            add("2 困难但有效", int(idx),
                "置信度只略高于 τ，属于边界样本；系统仍给出答案且判对，说明阈值没有过度保守。")
            break

    # 场景 3a：低置信弃权，且弃权前的首选是错的
    for idx in order:
        if int(idx) in used:
            continue
        row = test_df.iloc[idx]
        if not row["narrative"]:
            continue
        r = predictor.predict(_payload(row))
        if r.abstained and r.abstain_reason == "low_confidence" and r.top_k[0]["label"] != row["issue"]:
            add("3 失败／弃权（低置信）", int(idx),
                "系统按 τ 弃权；若强行给出答案会是错的，弃权在这里挡住了错误。")
            break

    # 场景 3b：域外产品线（构造输入，不来自测试集）
    ood = {
        "narrative": "I transferred funds to a crypto wallet and the balance never arrived. "
                     "Support has not answered for three weeks.",
        "product": "Crypto wallet",
        "company": "Example Exchange LLC",
        "state": "NY",
    }
    cases.append({
        "name": "3b 域外输入（构造）",
        "note": "产品线不在训练词表内，即使文本像投诉也直接弃权——这是规则而非阈值。",
        "request": ood,
        "response": predictor.predict(ood).to_dict(),
        "ground_truth": None,
        "complaint_id": None,
    })

    # 场景 3c：域外 + 高置信，只改场景 1 的 product，单独验证规则优先于阈值
    first = cases[0]
    out_of_domain = dict(first["request"])
    out_of_domain["product"] = "Crypto wallet"
    cases.append({
        "name": "3c 域外高置信（构造）",
        "note": "沿用场景 1 的叙事与其余字段，仅把 product 改为域外；置信度高于 τ 仍被域外规则拦下。",
        "request": out_of_domain,
        "response": predictor.predict(out_of_domain).to_dict(),
        "ground_truth": first["ground_truth"],
        "complaint_id": first["complaint_id"],
    })

    out_inputs = ROOT / "demo/inputs"
    out_inputs.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(cases, start=1):
        (out_inputs / f"case{i}.json").write_text(
            json.dumps(case["request"], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    payload = {"model_version": predictor.version, "tau": predictor.tau, "cases": cases}
    out = ROOT / "results/phase4/demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for case in cases:
        r = case["response"]
        tag = "弃权" if r["abstained"] else r["label"]
        print(f"{case['name']}：{tag}  置信度 {r['confidence']}  "
              f"{'✓' if case['ground_truth'] in (None, tag) else '✗'}")
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
