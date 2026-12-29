# -*- coding: utf-8 -*-
"""serve_api.py — 阶段 4 的 HTTP 接口（FastAPI）。

启动：
    uvicorn scripts.serve_api:app --host 127.0.0.1 --port 8000
或：
    python -m scripts.serve_api --bundle models/phase4/fusion_no_h_lr-v1.joblib --port 8000

接口（OpenAPI 文档自动挂在 /docs）：
    GET  /health      健康检查：模型版本、τ、标签数、启动时间
    GET  /model       模型卡：版本、sha256、训练信息、测试指标
    GET  /labels      166 个输出标签
    POST /predict     单条预测（成功 200 / 输入不合法 400 / 请求体过大 413）
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.service import InputError, Predictor  # noqa: E402

MAX_BODY_BYTES = 1_000_000
DEFAULT_BUNDLE = ROOT / "models/phase4/fusion_no_h_lr-v1.joblib"
MODEL_CONFIG = ROOT / "models/phase4/model_config.json"


class ComplaintIn(BaseModel):
    """一条待分类的投诉。除 narrative / product 外都可缺省。"""

    model_config = ConfigDict(extra="allow", json_schema_extra={
        "examples": [{
            "narrative": "I disputed a charge on my credit card but the company never investigated...",
            "product": "Credit card",
            "sub_product": "General-purpose credit card or charge card",
            "company": "CITIBANK, N.A.",
            "state": "CA",
            "tags": "Servicemember",
        }]
    })

    narrative: Optional[str] = Field(default=None, description="投诉叙事原文，最长 20,000 字符")
    product: Optional[str] = Field(default=None, description="产品大类，如 Credit card")
    sub_product: Optional[str] = Field(default=None, description="子产品")
    company: Optional[str] = Field(default=None, description="被投诉公司")
    state: Optional[str] = Field(default=None, description="两位州缩写")
    submitted_via: Optional[str] = Field(default=None, description="提交渠道")
    tags: Optional[Union[str, List[str]]] = Field(default=None, description="受理时标签：字符串（分号分隔）或字符串数组")
    zip_code: Optional[str] = Field(default=None, description="邮编；只取前三位使用")


def create_app(bundle_path: str | Path = DEFAULT_BUNDLE, predictor: Predictor | None = None) -> FastAPI:
    """pytest 里可直接注入 Predictor，避免测试依赖训练产物。"""
    predictor = predictor or Predictor.load(bundle_path)
    started = time.time()
    config: Dict[str, Any] = {}
    if MODEL_CONFIG.exists():
        config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))

    app = FastAPI(
        title="CFPB 投诉问题分类服务",
        version=predictor.version,
        description="阶段 4 集成系统：输入校验 → 特征 → A3（fusion_no_h_lr）→ 弃权 → 结构化输出",
    )

    @app.exception_handler(InputError)
    async def _input_error(_: Request, exc: InputError) -> JSONResponse:
        # 语义错误统一 400，字段级信息放在 error 里，前端可定位到具体输入框
        return JSONResponse(status_code=400, content={"error": exc.to_dict()})

    @app.middleware("http")
    async def _limit_body(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={"error": {"code": "payload_too_large", "field": "body",
                                   "message": f"请求体超过 {MAX_BODY_BYTES} 字节"}},
            )
        return await call_next(request)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_version": predictor.version,
            "tau": predictor.tau,
            "n_labels": len(predictor.labels),
            "calibrated": predictor.calibrator is not None,
            "uptime_s": round(time.time() - started, 1),
        }

    @app.get("/model")
    def model_card() -> Dict[str, Any]:
        return {
            "model_version": predictor.version,
            "policy": predictor.policy,
            "artifact_sha256": config.get("artifact_sha256"),
            "git_commit": config.get("git_commit"),
            "sklearn_version": config.get("sklearn_version"),
            "test_metrics": config.get("test_metrics"),
            "calibration": (predictor.calibrator.to_dict()
                            if predictor.calibrator is not None else None),
        }

    @app.get("/labels")
    def labels() -> Dict[str, Any]:
        return {"n": len(predictor.labels), "labels": predictor.labels}

    @app.post("/predict")
    def predict(item: ComplaintIn) -> Dict[str, Any]:
        payload = item.model_dump(exclude_none=True)
        result = predictor.predict(payload)
        predictor.log(result)
        return result.to_dict()

    return app


app = create_app()


def main() -> None:
    ap = argparse.ArgumentParser(description="启动阶段 4 HTTP 服务")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--calibration", default=None,
                    help="可选：阶段 5 校准策略 JSON（不传则输出与阶段 4 一致）")
    args = ap.parse_args()

    import uvicorn

    uvicorn.run(create_app(args.bundle, calibration_path=args.calibration), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
