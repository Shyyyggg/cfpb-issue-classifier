# -*- coding: utf-8 -*-
"""service.py — 阶段 4 的推理服务核心。

职责边界（一个函数只做一件事）：
    normalize()  输入校验与规范化   —— 任何非法输入都在这里被拒，模型永远看不到脏数据
    Predictor    加载模型、算概率、按规则弃权、组装面向用户的输出

为什么不把校验散在各处：接口（HTTP/CLI）共用同一套校验，才能保证"HTTP 拒绝的
输入"与"CLI 拒绝的输入"完全一致，这是系统级评估里异常输入测试能复用的前提。

弃权（abstention）有两条独立触发条件：
    1. 域外输入：product 不在训练集词表内 —— 模型没有见过这个产品线，
       再高的置信度也不可信；
    2. 低置信：max prob < τ —— τ 在验证集上按目标覆盖率选出（见 train_final.py）。
第一条优先：域外输入即使置信度很高也必须弃权。
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .calibration import PlattCalibrator
from .features import META_COLS, UNKNOWN, complaints_to_frame

logger = logging.getLogger("phase4.service")

MAX_NARRATIVE_CHARS = 20_000
STATE_LEN = 2
ALLOWED_FIELDS = {
    "narrative", "product", "sub_product", "company", "state",
    "submitted_via", "tags", "zip_code", "zip3",
}


class InputError(ValueError):
    """输入不合法。field 指出是哪一个字段，code 给机器读。"""

    def __init__(self, field: str, message: str, code: str = "invalid_field") -> None:
        super().__init__(message)
        self.field = field
        self.message = message
        self.code = code

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "field": self.field, "message": self.message}


def _as_str(payload: Dict[str, Any], key: str) -> str:
    value = payload.get(key, "")
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value if str(v).strip())
    if not isinstance(value, (str, int, float)):
        raise InputError(key, f"{key} 必须是字符串，收到 {type(value).__name__}")
    return str(value)


def normalize(payload: Dict[str, Any]) -> Dict[str, Any]:
    """校验并规范化一条输入。返回可直接喂给 FeatureBuilder 的单行 DataFrame。

    抛 InputError 的三种情况：不是对象、字段类型不对、叙事超长。
    未知字段不报错（向前兼容），但会记 warning 由调用方回传。
    """
    if not isinstance(payload, dict):
        raise InputError("payload", "请求体必须是一个 JSON 对象")

    unknown_fields = sorted(set(payload) - ALLOWED_FIELDS)
    warnings: List[str] = [f"ignored_field:{f}" for f in unknown_fields]

    narrative = _as_str(payload, "narrative").strip()
    if len(narrative) > MAX_NARRATIVE_CHARS:
        raise InputError(
            "narrative",
            f"叙事超过 {MAX_NARRATIVE_CHARS:,} 字符（收到 {len(narrative):,}），请先截断",
            code="too_long",
        )

    product = _as_str(payload, "product").strip()
    state = _as_str(payload, "state").strip().upper()
    if state and (len(state) != STATE_LEN or not state.isalpha()):
        raise InputError("state", "state 必须是两位字母缩写（如 CA），或留空")
    zip_code = _as_str(payload, "zip_code").strip() or _as_str(payload, "zip3").strip()

    if not narrative and not product:
        raise InputError(
            "payload",
            "至少需要 narrative 或 product 之一，否则系统没有可用信号",
            code="no_signal",
        )

    row = {
        "product": product or UNKNOWN,
        "sub_product": _as_str(payload, "sub_product").strip() or UNKNOWN,
        "state": state or UNKNOWN,
        "zip3": (zip_code[:3] if zip_code else UNKNOWN),
        "company": _as_str(payload, "company").strip() or UNKNOWN,
        "submitted_via": _as_str(payload, "submitted_via").strip() or UNKNOWN,
        "tags": _as_str(payload, "tags").strip() or UNKNOWN,
        "narrative": narrative,
        "has_narrative": len(narrative) > 0,
        "issue": UNKNOWN,  # 占位：推理时没有真值
        "warnings": warnings,
    }
    return row


@dataclass
class Prediction:
    label: Optional[str]
    confidence: float
    abstained: bool
    abstain_reason: Optional[str]
    top_k: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)
    model_version: str = ""
    latency_ms: float = 0.0
    calibrated_confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "label": None if self.label is None else str(self.label),
            "confidence": float(round(self.confidence, 4)),
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "top_k": [
                {"label": str(t["label"]), "probability": float(round(t["probability"], 4))}
                for t in self.top_k
            ],
            "warnings": self.warnings,
            "model_version": self.model_version,
            "latency_ms": float(round(self.latency_ms, 1)),
        }
        if self.calibrated_confidence is not None:
            payload["calibrated_confidence"] = float(round(self.calibrated_confidence, 4))
        return payload


class Predictor:
    """把 bundle 包成可复用的单条推理器。线程内共享是安全的（LR 只读）。"""

    def __init__(self, bundle: Dict[str, Any], tau: Optional[float] = None,
                 calibrator: Optional[PlattCalibrator] = None) -> None:
        self.builder = bundle["builder"]
        self.model = bundle["model"]
        self.labels: List[str] = list(bundle["labels"])
        self.tau = float(bundle["tau"] if tau is None else tau)
        self.version = bundle.get("version", "unknown")
        self.feature_mode = bundle.get("feature_mode", "fusion")
        self.policy = bundle.get("policy", {})
        # 训练集见过的产品线：用于"域外输入"判断
        self.known_products = set(self.builder.encoder_.categories_[0])
        # 阶段 5：可选置信度校准层；不传则输出与阶段 4 完全一致
        self.calibrator = calibrator

    # ------------------------------------------------------------- 构造
    @classmethod
    def load(cls, path: str | Path,
             calibration_path: str | Path | None = None) -> "Predictor":
        bundle = joblib.load(Path(path))
        calibrator = None
        if calibration_path:
            policy = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
            calibrator = PlattCalibrator.from_dict(policy["platt"])
        return cls(bundle, calibrator=calibrator)

    # ------------------------------------------------------------- 推理
    def _frame(self, row: Dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame([{k: row[k] for k in META_COLS + ["narrative", "has_narrative", "issue"]}])
        for col in META_COLS:
            df[col] = df[col].astype(str)
        df["narrative"] = df["narrative"].astype(str)
        df["has_narrative"] = df["has_narrative"].astype(bool)
        return df

    def predict(self, payload: Dict[str, Any]) -> Prediction:
        started = time.perf_counter()
        row = normalize(payload)
        warnings = list(row.pop("warnings", []))

        df = self._frame(row)
        proba = self.model.predict_proba(self.builder.transform(df, self.feature_mode))[0]
        classes = list(self.model.classes_)
        order = np.argsort(proba)[::-1]
        top_k = [{"label": classes[i], "probability": float(proba[i])} for i in order[:3]]
        confidence = float(proba[order[0]])

        abstained, reason = False, None
        product = row["product"]
        if product != UNKNOWN and product not in self.known_products:
            abstained, reason = True, "out_of_domain_product"
            warnings.append("product_not_in_training_vocabulary")
        elif confidence < self.tau:
            abstained, reason = True, "low_confidence"

        calibrated = None
        if self.calibrator is not None:
            calibrated = float(self.calibrator.predict(np.array([confidence]))[0])

        return Prediction(
            label=None if abstained else classes[order[0]],
            confidence=confidence,
            abstained=abstained,
            abstain_reason=reason,
            top_k=top_k,
            warnings=warnings,
            model_version=self.version,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            calibrated_confidence=calibrated,
        )

    # ------------------------------------------------------------- 元信息
    def info(self) -> Dict[str, Any]:
        return {
            "model_version": self.version,
            "tau": self.tau,
            "policy": self.policy,
            "feature_mode": self.feature_mode,
            "n_labels": len(self.labels),
            "n_products": len(self.known_products),
            "features": int(self.builder.transform(self._empty_frame(), self.feature_mode).shape[1]),
        }

    def _empty_frame(self) -> pd.DataFrame:
        row = {c: UNKNOWN for c in META_COLS}
        row.update({"narrative": "", "has_narrative": False, "issue": UNKNOWN})
        return self._frame({**row, "warnings": []})

    def log(self, prediction: Prediction, request_id: Optional[str] = None) -> None:
        """结构化日志：一行一条，便于事后统计弃权率与延迟。"""
        logger.info(
            json.dumps(
                {
                    "event": "predict",
                    "request_id": request_id,
                    "model_version": prediction.model_version,
                    "label": prediction.label,
                    "confidence": round(prediction.confidence, 4),
                    "abstained": prediction.abstained,
                    "abstain_reason": prediction.abstain_reason,
                    "latency_ms": round(prediction.latency_ms, 1),
                },
                ensure_ascii=False,
            )
        )
