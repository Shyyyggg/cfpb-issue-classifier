# -*- coding: utf-8 -*-
"""消融协议测试：同名模型、同一超参、全量测试、同一次运行、分整体和子组。"""
import pandas as pd
import pytest

from src.experiment import check_ablation_protocol, order_models, run_one
from src.features import complaints_to_frame
from src.parser import Complaint


def _c(issue, narrative, product="Credit reporting", company="ACME"):
    return Complaint(
        date_received="2024-01-01",
        product=product,
        sub_product="Credit reporting",
        issue=issue,
        narrative=narrative,
        company=company,
        state="TX",
        zip_code="75001",
        tags="",
        submitted_via="Web",
        complaint_id=f"{issue}-{narrative}-{company}",
    )


def _frames():
    rows = []
    for i in range(12):
        rows.append(_c("A", f"debt collection call number {i}"))
        rows.append(_c("B", f"credit report wrong balance {i}"))
        rows.append(_c("C", ""))
        rows.append(_c("A", ""))
    df = complaints_to_frame(rows)
    return df.iloc[:32].reset_index(drop=True), df.iloc[32:40].reset_index(drop=True), df.iloc[40:].reset_index(drop=True)


def test_order_models_puts_base_before_ablation():
    assert order_models(["fusion_no_h_lr"]) == ["fusion_lr", "fusion_no_h_lr"]
    assert order_models(["meta_lr", "fusion_no_h_lr"]) == [
        "meta_lr",
        "fusion_lr",
        "fusion_no_h_lr",
    ]
    # 基准模型本就在列表里时不重复添加
    assert order_models(["fusion_lr", "fusion_no_h_lr"]) == ["fusion_lr", "fusion_no_h_lr"]


def test_ablation_inherits_params_and_skips_tuning():
    """即使 tune=True，消融模型也必须用传进来的超参，不许自己再调。"""
    train, val, test = _frames()
    fixed = {"C": 0.5, "class_weight": "balanced"}
    res = run_one(
        "fusion_no_h_lr",
        train,
        val,
        test,
        sorted(set(test["issue"])),
        tune=True,
        n_boot=20,
        fixed_params=fixed,
    )
    assert res["params"] == fixed
    assert res["params_from"] == "fusion_lr"
    assert res["ablation_of"] == "fusion_lr"
    assert res["eval_subset"] == "full"
    # 分整体和子组：两个子组都要有报告
    groups = {s["group"] for s in res["subgroups"]}
    assert groups == {"有叙事", "无叙事"}


def _payload(**kwargs):
    """构造最小 payload 用于协议校验，默认四条全过。"""
    base = {
        "model": "fusion_lr",
        "params": {"C": 1.0, "class_weight": "balanced"},
        "params_from": "val_grid",
        "ablation_of": None,
        "eval_subset": "full",
        "test": {"n": 100, "n_labels": 10},
        "subgroups": [{"group": "有叙事", "n": 30}, {"group": "无叙事", "n": 70}],
    }
    abl = {
        "model": "fusion_no_h_lr",
        "params": {"C": 1.0, "class_weight": "balanced"},
        "params_from": "fusion_lr",
        "ablation_of": "fusion_lr",
        "eval_subset": "full",
        "test": {"n": 100, "n_labels": 10},
        "subgroups": [{"group": "有叙事", "n": 30}, {"group": "无叙事", "n": 70}],
    }
    for key, value in kwargs.items():
        target = abl if key.startswith("abl_") else base
        target[key.replace("abl_", "")] = value
    return {"results": [base, abl]}


def test_protocol_passes_on_compliant_payload():
    checks = check_ablation_protocol(_payload())
    assert len(checks) == 1
    assert checks[0]["same_params"] is True
    assert checks[0]["same_eval_subset_full"] is True


def test_protocol_rejects_different_hyperparams():
    with pytest.raises(AssertionError, match="same_params"):
        check_ablation_protocol(_payload(params={"C": 2.0, "class_weight": "balanced"}))


def test_protocol_rejects_self_tuned_ablation():
    with pytest.raises(AssertionError, match="ablation_not_self_tuned"):
        check_ablation_protocol(_payload(abl_params_from="val_grid"))


def test_protocol_rejects_text_subset():
    with pytest.raises(AssertionError, match="same_eval_subset_full"):
        check_ablation_protocol(_payload(eval_subset="text"))


def test_protocol_rejects_different_test_labelset():
    with pytest.raises(AssertionError, match="same_test_labels"):
        check_ablation_protocol(_payload(test={"n": 100, "n_labels": 9}))
