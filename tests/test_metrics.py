# -*- coding: utf-8 -*-
from src.metrics import (
    evaluate_predictions,
    macro_f1_fixed,
    paired_bootstrap_diff,
    top_confusions,
)


def test_perfect_macro_f1_is_one():
    y = ["a", "a", "b", "b", "c"]
    assert macro_f1_fixed(y, y, ["a", "b", "c"]) == 1.0


def test_fixed_labels_penalise_missing_class():
    y_true = ["a", "b"]
    y_pred = ["a", "b"]
    # 固定标签集包含 c；c 没被预测到，宏 F1 应小于 1
    assert macro_f1_fixed(y_true, y_pred, ["a", "b", "c"]) < 1.0


def test_bootstrap_ci_contains_point():
    y_true = ["a"] * 30 + ["b"] * 20 + ["c"] * 10
    y_pred = (
        ["a"] * 25 + ["b"] * 5
        + ["b"] * 12 + ["c"] * 8
        + ["c"] * 6 + ["a"] * 4
    )
    result = evaluate_predictions(y_true, y_pred, ["a", "b", "c"], n_boot=100)
    lo, hi = result["macro_f1_ci95"]
    assert lo <= result["macro_f1"] <= hi


def test_paired_bootstrap_identical_models():
    y = ["a"] * 20 + ["b"] * 20
    pred = ["a"] * 20 + ["b"] * 20
    result = paired_bootstrap_diff(y, pred, pred, ["a", "b"], n_boot=100)
    assert result["diff"] == 0
    assert result["significant"] is False


def test_top_confusions_excludes_diagonal():
    y_true = ["a", "a", "b"]
    y_pred = ["a", "b", "b"]
    pairs = top_confusions(y_true, y_pred, ["a", "b"])
    assert pairs[0]["true"] == "a" and pairs[0]["pred"] == "b"