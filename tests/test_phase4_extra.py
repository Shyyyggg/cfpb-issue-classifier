# -*- coding: utf-8 -*-
"""阶段 4 回归测试：A3 特征模式贯通、tags 数组契约、域外 CLI 提示。"""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from scripts import predict_cli
from scripts.serve_api import create_app
from src.service import Predictor
from tests.test_service import StubModel, make_predictor


class TrackingBuilder:
    meta_cols = ["product", "sub_product", "state", "zip3", "company", "submitted_via", "tags"]

    def __init__(self):
        class _Enc:
            categories_ = [["Credit card", "Checking or savings account", "Money transfer"]]
        self.encoder_ = _Enc()
        self.seen = []

    def transform(self, df, mode="fusion"):
        self.seen.append(mode)
        return np.zeros((len(df), 3), dtype=float)


def test_predictor_uses_bundle_feature_mode():
    builder = TrackingBuilder()
    predictor = Predictor({
        "builder": builder, "model": StubModel((0.8, 0.2)),
        "labels": list(StubModel.classes_), "tau": 0.2,
        "version": "a3-test", "feature_mode": "fusion_no_indicator", "policy": {},
    })
    predictor.predict({"product": "Credit card", "narrative": "chargeback"})
    assert builder.seen and builder.seen[-1] == "fusion_no_indicator"


def test_http_accepts_tags_array():
    client = TestClient(create_app(predictor=make_predictor()))
    resp = client.post("/predict", json={"product": "Credit card", "tags": ["A", "B"]})
    assert resp.status_code == 200
    assert resp.json()["abstain_reason"] != "invalid_field"


def test_cli_domain_abstain_message_is_not_threshold(monkeypatch, capsys):
    monkeypatch.setattr(predict_cli.Predictor, "load", classmethod(lambda cls, path: make_predictor()))
    monkeypatch.setattr("sys.argv", ["predict_cli", "--product", "Crypto wallet"])
    assert predict_cli.main() == 0
    out = capsys.readouterr().out
    assert "out_of_domain_product" in out
    assert "< τ" not in out
