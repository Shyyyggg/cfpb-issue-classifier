# -*- coding: utf-8 -*-
"""阶段 5 回归测试：ECE/Brier、Platt 与保序校准、策略文件一致性。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    expected_calibration_error,
    reliability_bins,
)

ROOT = Path(__file__).resolve().parents[1]


def test_ece_zero_when_confidence_matches_accuracy():
    conf = np.full(100, 0.5)
    correct = np.array([1, 0] * 50)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.0, abs=1e-9)
    assert brier_score(conf, correct) == pytest.approx(0.25, abs=1e-9)


def test_ece_and_brier_known_values():
    conf = np.array([0.9, 0.9, 0.1, 0.1])
    correct = np.array([1, 0, 0, 1], dtype=float)
    assert expected_calibration_error(conf, correct, n_bins=10) == pytest.approx(0.4, abs=1e-9)
    assert brier_score(conf, correct) == pytest.approx(0.41, abs=1e-9)


def test_reliability_bins_cover_all_samples():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, size=500)
    correct = (rng.uniform(0, 1, size=500) < conf).astype(float)
    bins = reliability_bins(conf, correct, n_bins=15)
    assert sum(b["n"] for b in bins) == 500
    for b in bins:
        assert 0.0 <= b["lo"] < b["hi"] <= 1.0
        assert 0.0 <= b["accuracy"] <= 1.0


def test_platt_is_strictly_increasing_and_roundtrips(tmp_path):
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.05, 0.95, size=2000)
    prob = 1.0 / (1.0 + np.exp(-(2.0 * np.log(conf / (1 - conf)) - 1.0)))
    correct = (rng.uniform(0, 1, size=2000) < prob).astype(int)
    cal = PlattCalibrator().fit(conf, correct)
    assert cal.slope > 0
    assert cal.n_fit == 2000

    grid = np.linspace(0.01, 0.99, 50)
    out = cal.predict(grid)
    assert np.all(np.diff(out) > 0)

    path = tmp_path / "platt.json"
    cal.save(path)
    loaded = PlattCalibrator.load(path)
    assert loaded.slope == pytest.approx(cal.slope)
    assert loaded.intercept == pytest.approx(cal.intercept)
    assert np.allclose(loaded.predict(conf), cal.predict(conf))


def test_platt_handles_extreme_probabilities():
    cal = PlattCalibrator(slope=0.5, intercept=-0.5)
    out = cal.predict(np.array([0.0, 1.0]))
    assert np.all(np.isfinite(out))
    assert 0.0 < out[0] < out[1] < 1.0


def test_isotonic_is_monotone_and_roundtrips():
    conf = np.linspace(0.01, 0.99, 200)
    correct = (np.sin(conf * 10) > 0).astype(int)
    iso = IsotonicCalibrator().fit(conf, correct)
    out = iso.predict(conf)
    assert np.all(np.diff(out) >= -1e-12)
    payload = iso.to_dict()
    again = IsotonicCalibrator.from_dict(json.loads(json.dumps(payload)))
    assert np.allclose(again.predict(conf), out)
    assert again.n_fit == 200


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        PlattCalibrator().fit(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        IsotonicCalibrator().fit(np.array([0.5]), np.array([1, 0]))


def test_phase5_policy_is_consistent_with_platt_mapping():
    policy = json.loads((ROOT / "models/phase5/calibration_policy.json").read_text(encoding="utf-8"))
    assert policy["recommended"] == "E1_platt"
    platt = PlattCalibrator.from_dict(policy["platt"])
    mapped = float(platt.predict(np.array([policy["tau_base"]]))[0])
    assert mapped == pytest.approx(policy["tau_platt"], abs=1e-3)
    assert policy["tau_platt"] > policy["tau_base"]
    assert policy["calibration_rows"] > 0


def test_phase5_eval_results_meet_fixed_contracts():
    res = json.loads((ROOT / "results/phase5/calibration_eval.json").read_text(encoding="utf-8"))
    r = res["results"]
    # E1 与 B0 必须保持同一 operating point
    assert r["E1_platt"]["coverage"] == r["B0_raw_a3"]["coverage"]
    assert r["E1_platt"]["n_answered"] == r["B0_raw_a3"]["n_answered"]
    assert r["E1_platt"]["accuracy_when_answered"] == r["B0_raw_a3"]["accuracy_when_answered"]
    # 校准必须降低 ECE 与 Brier，且 bootstrap 差值区间不跨 0
    assert r["E1_platt"]["ece_15bin"] < r["B0_raw_a3"]["ece_15bin"]
    assert r["E1_platt"]["brier"] < r["B0_raw_a3"]["brier"]
    diff = res["bootstrap"]["diff_vs_B0"]["E1_platt"]
    assert diff["ece_15bin"]["ci"][1] < 0
    assert diff["brier"]["ci"][1] < 0
    # isotonic 平台化：唯一分数远少于 Platt
    diag = res["score_diagnostics"]
    assert diag["E2_isotonic"]["n_unique_scores"] < diag["E1_platt"]["n_unique_scores"]
    assert diag["E2_isotonic"]["largest_tie_share"] > 0.3


def _bundle():
    from tests.test_service import StubBuilder, StubModel
    return {"builder": StubBuilder(), "model": StubModel((0.8, 0.2)),
            "labels": list(StubModel.classes_), "tau": 0.5, "version": "test-cal",
            "feature_mode": "fusion_no_indicator", "policy": {}}


def test_predictor_without_calibrator_keeps_phase4_contract():
    from src.service import Predictor
    payload = Predictor(_bundle()).predict({"product": "Credit card"}).to_dict()
    assert "calibrated_confidence" not in payload
    assert payload["confidence"] == 0.8


def test_predictor_with_platt_calibrator_adds_field_without_changing_raw():
    from src.service import Predictor
    cal = PlattCalibrator(slope=0.5, intercept=-0.2)
    result = Predictor(_bundle(), calibrator=cal).predict({"product": "Credit card"})
    expected = float(cal.predict(np.array([0.8]))[0])
    assert result.confidence == pytest.approx(0.8)
    assert result.calibrated_confidence == pytest.approx(expected)
    payload = result.to_dict()
    assert payload["calibrated_confidence"] == pytest.approx(round(expected, 4))
    assert payload["abstained"] is False


def test_load_with_calibration_policy(tmp_path, monkeypatch):
    import src.service as service_mod
    from src.service import Predictor
    bundle_path = tmp_path / "bundle.joblib"
    monkeypatch.setattr(service_mod.joblib, "load", lambda _p: _bundle())
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({
        "platt": {"type": "platt_top1_calibrator", "n_fit": 100,
                  "slope": 0.4, "intercept": -0.1}
    }), encoding="utf-8")
    predictor = Predictor.load(bundle_path, policy_path)
    out = predictor.predict({"product": "Credit card"})
    assert out.calibrated_confidence is not None
    assert 0.0 < out.calibrated_confidence < 1.0


def test_api_returns_calibrated_confidence_when_enabled():
    from fastapi.testclient import TestClient
    from scripts.serve_api import create_app
    from src.service import Predictor
    predictor = Predictor(_bundle(), calibrator=PlattCalibrator(slope=0.5, intercept=0.0))
    client = TestClient(create_app(predictor=predictor))
    body = client.post("/predict", json={"product": "Credit card"}).json()
    assert "calibrated_confidence" in body
    assert body["confidence"] == 0.8
    assert client.get("/health").json()["calibrated"] is True
