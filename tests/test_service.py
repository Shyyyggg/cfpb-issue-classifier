# -*- coding: utf-8 -*-
"""阶段 4 服务层单元测试：校验、弃权、输出结构。

这些测试不依赖训练产物——用 StubModel/StubBuilder 把"模型"固定下来，
被测对象只有 service.py 的契约：什么输入被拒、什么情况弃权、输出长什么样。
真实模型的端到端行为由 tests/test_api.py 与 scripts/system_eval.py 覆盖。
"""
from __future__ import annotations

import numpy as np
import pytest

from src.service import InputError, Predictor, normalize

PRODUCTS = ["Credit card", "Checking or savings account", "Money transfer"]


class StubBuilder:
    """只实现 Predictor 用到的两个成员。"""

    meta_cols = ["product", "sub_product", "state", "zip3", "company", "submitted_via", "tags"]

    def __init__(self):
        class _Enc:
            categories_ = [PRODUCTS]

        self.encoder_ = _Enc()

    def transform(self, df, mode="fusion"):
        return np.zeros((len(df), 3), dtype=float)


class StubModel:
    classes_ = np.array(["Incorrect information on your report", "Improper use of your report"])

    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, _X):
        return np.vstack([self._probs] * len(_X))


def make_predictor(probs=(0.8, 0.2), tau=0.5) -> Predictor:
    return Predictor(
        {"builder": StubBuilder(), "model": StubModel(probs), "labels": list(StubModel.classes_),
         "tau": tau, "version": "test-v0", "policy": {}},
    )


# --------------------------------------------------------------- normalize
def test_rejects_non_object():
    with pytest.raises(InputError) as err:
        normalize([1, 2, 3])
    assert err.value.field == "payload"


def test_rejects_empty_payload():
    with pytest.raises(InputError) as err:
        normalize({})
    assert err.value.code == "no_signal"


def test_rejects_blank_narrative_only():
    with pytest.raises(InputError):
        normalize({"narrative": "   ", "product": ""})


def test_rejects_over_long_narrative():
    with pytest.raises(InputError) as err:
        normalize({"narrative": "x" * 20_001})
    assert err.value.code == "too_long"


def test_rejects_bad_state():
    with pytest.raises(InputError) as err:
        normalize({"product": "Credit card", "state": "California"})
    assert err.value.field == "state"


def test_normalizes_list_tags_and_zip():
    row = normalize({"product": "Credit card", "tags": ["A", "B"], "zip_code": "94107"})
    assert row["tags"] == "A; B"
    assert row["zip3"] == "941" and row["has_narrative"] is False


def test_unknown_fields_become_warnings():
    row = normalize({"product": "Credit card", "foo": "bar"})
    assert "ignored_field:foo" in row["warnings"]


# ---------------------------------------------------------------- predict
def test_predicts_label_above_threshold():
    result = make_predictor().predict({"product": "Credit card", "narrative": "chargeback"})
    assert result.abstained is False
    assert result.label == "Incorrect information on your report"
    assert result.top_k[0]["probability"] >= result.top_k[1]["probability"]
    assert result.latency_ms >= 0


def test_abstains_below_threshold():
    result = make_predictor(probs=(0.31, 0.29), tau=0.5).predict(
        {"product": "Credit card", "narrative": "x"}
    )
    assert result.abstained is True
    assert result.abstain_reason == "low_confidence"
    assert result.label is None


def test_abstains_on_out_of_domain_product_even_if_confident():
    result = make_predictor(probs=(0.99, 0.01)).predict({"product": "Crypto wallet"})
    assert result.abstained is True
    assert result.abstain_reason == "out_of_domain_product"


def test_output_is_json_serialisable_and_rounded():
    payload = make_predictor().predict({"product": "Credit card"}).to_dict()
    assert set(payload) == {
        "label", "confidence", "abstained", "abstain_reason", "top_k",
        "warnings", "model_version", "latency_ms",
    }
    assert round(payload["confidence"], 4) == payload["confidence"]


def test_same_input_same_output():
    predictor = make_predictor()
    a = predictor.predict({"product": "Credit card", "narrative": "same"}).to_dict()
    b = predictor.predict({"product": "Credit card", "narrative": "same"}).to_dict()
    a.pop("latency_ms"), b.pop("latency_ms")
    assert a == b
