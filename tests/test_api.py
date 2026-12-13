# -*- coding: utf-8 -*-
"""阶段 4 接口集成测试：走真实 HTTP 栈（FastAPI TestClient），不依赖训练产物。

与 test_service.py 的分工：
    test_service 测"校验与弃权的语义"；
    test_api      测"HTTP 契约"——状态码、错误体形状、中间件、Content-Type。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from scripts.serve_api import create_app
from tests.test_service import make_predictor


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(predictor=make_predictor()))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == "test-v0"
    assert body["n_labels"] == 2


def test_labels(client):
    body = client.get("/labels").json()
    assert body["n"] == len(body["labels"]) == 2


def test_predict_ok(client):
    resp = client.post("/predict", json={"product": "Credit card", "narrative": "chargeback"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["abstained"] is False
    assert body["label"]


def test_predict_empty_payload_400(client):
    resp = client.post("/predict", json={})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "no_signal"


def test_predict_wrong_type_422(client):
    resp = client.post("/predict", json={"narrative": 12345})
    assert resp.status_code in (400, 422)


def test_predict_bad_state_400(client):
    resp = client.post("/predict", json={"product": "Credit card", "state": "California"})
    assert resp.status_code == 400
    assert resp.json()["error"]["field"] == "state"


def test_predict_out_of_domain_abstains_200(client):
    resp = client.post("/predict", json={"product": "Crypto wallet"})
    assert resp.status_code == 200
    assert resp.json()["abstain_reason"] == "out_of_domain_product"


def test_predict_ignores_unknown_field(client):
    resp = client.post("/predict", json={"product": "Credit card", "foo": "bar"})
    assert resp.status_code == 200
    assert any(w.startswith("ignored_field") for w in resp.json()["warnings"])


def test_predict_rejects_oversized_body(client):
    resp = client.post("/predict", json={"narrative": "x" * 1_100_000})
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "payload_too_large"


def test_openapi_schema_exists(client):
    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
