# -*- coding: utf-8 -*-
"""calibration.py — 阶段 5 扩展：top-1 置信度的保序风险校准。

把模型的原始 top-1 概率视为“分数”，用验证集上拟合的单调保序回归映射为
“该预测正确的估计概率”。映射保序，因此不改变同一模型内部的排序；它改变的
是置信度的含义（从类概率变为可解释的风险估计），用于：

    1. 向人工复核展示“这一条判对的把握”；
    2. 按目标风险选择弃权阈值（risk-controlled abstention）；
    3. 分叙事/无叙事子组检查置信度是否可比。

只依赖 numpy 与 scikit-learn，可直接序列化为 JSON。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.isotonic import IsotonicRegression

DEFAULT_N_BINS = 15


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray,
                               n_bins: int = DEFAULT_N_BINS) -> float:
    """等宽分箱的 top-1 ECE：sum_b (n_b/N) * |acc_b - mean_conf_b|。"""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if conf.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            m = (conf >= edges[i]) & (conf < edges[i + 1])
        if m.any():
            ece += (m.sum() / conf.size) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier_score(conf: np.ndarray, correct: np.ndarray) -> float:
    """top-1 正确与否的 Brier 分数（越小越好）。"""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    return float(np.mean((conf - correct) ** 2))


def reliability_bins(conf: np.ndarray, correct: np.ndarray,
                     n_bins: int = DEFAULT_N_BINS) -> List[Dict[str, float]]:
    """返回每个等宽置信度箱的样本数、平均置信度与经验准确率。"""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: List[Dict[str, float]] = []
    for i in range(n_bins):
        m = ((conf >= edges[i]) & (conf < edges[i + 1])) if i < n_bins - 1 else (
            (conf >= edges[i]) & (conf <= edges[i + 1]))
        if m.any():
            out.append({
                "lo": round(float(edges[i]), 3), "hi": round(float(edges[i + 1]), 3),
                "n": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 4),
                "accuracy": round(float(correct[m].mean()), 4),
            })
    return out


@dataclass
class IsotonicCalibrator:
    """把原始 top-1 概率映射为“判对概率”的保序校准器。"""

    n_fit: int = 0

    def __post_init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, confidence: np.ndarray, correct: np.ndarray) -> "IsotonicCalibrator":
        x = np.asarray(confidence, dtype=float)
        y = np.asarray(correct, dtype=float)
        if x.size == 0 or x.shape != y.shape:
            raise ValueError("confidence 与 correct 必须等长且非空")
        self._iso.fit(x, y)
        self.n_fit = int(x.size)
        return self

    def predict(self, confidence: np.ndarray) -> np.ndarray:
        # 用 numpy 线性插值复现 sklearn 的保序预测，避免依赖 sklearn 内部函数对象，
        # 这样 from_dict() 只凭阈值数组就能恢复完全一致的预测。
        x = np.asarray(confidence, dtype=float)
        out = np.interp(x, np.asarray(self._iso.X_thresholds_, dtype=float),
                        np.asarray(self._iso.y_thresholds_, dtype=float))
        return np.clip(out, 0.0, 1.0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "type": "isotonic_top1_calibrator",
            "n_fit": self.n_fit,
            "x": [float(v) for v in self._iso.X_thresholds_],
            "y": [float(v) for v in self._iso.y_thresholds_],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "IsotonicCalibrator":
        obj = cls()
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.X_thresholds_ = np.asarray(payload["x"], dtype=float)
        iso.y_thresholds_ = np.asarray(payload["y"], dtype=float)
        iso.X_min_ = float(iso.X_thresholds_.min())
        iso.X_max_ = float(iso.X_thresholds_.max())
        obj._iso = iso
        obj.n_fit = int(payload.get("n_fit", 0))
        return obj

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "IsotonicCalibrator":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class PlattCalibrator:
    """单参数 logistic 校准（Platt scaling）：p_cal = sigmoid(a * logit(p) + b)。

    与保序校准不同，a > 0 时映射严格递增，因此不会把不同的原始置信度压成
    平台，能保留原始排序与全部 operating point，适合直接替换线上阈值分数。
    """

    slope: float = 1.0
    intercept: float = 0.0
    n_fit: int = 0

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    def fit(self, confidence: np.ndarray, correct: np.ndarray) -> "PlattCalibrator":
        from sklearn.linear_model import LogisticRegression

        x = self._logit(confidence)
        y = np.asarray(correct, dtype=int)
        if x.size == 0 or x.shape != y.shape:
            raise ValueError("confidence 与 correct 必须等长且非空")
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(x[:, None], y)
        self.slope = float(lr.coef_[0, 0])
        self.intercept = float(lr.intercept_[0])
        self.n_fit = int(x.size)
        return self

    def predict(self, confidence: np.ndarray) -> np.ndarray:
        z = self.slope * self._logit(confidence) + self.intercept
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> Dict[str, object]:
        return {
            "type": "platt_top1_calibrator",
            "n_fit": self.n_fit,
            "slope": self.slope,
            "intercept": self.intercept,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "PlattCalibrator":
        return cls(slope=float(payload["slope"]), intercept=float(payload["intercept"]),
                   n_fit=int(payload.get("n_fit", 0)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PlattCalibrator":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
