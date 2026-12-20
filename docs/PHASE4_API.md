# 阶段 4 接口文档（HTTP + CLI）

本文件是 `scripts/serve_api.py` 与 `scripts/predict_cli.py` 的契约说明。两个入口
共用 `src/service.py` 的同一套校验与弃权逻辑，因此下面的错误码在两侧完全一致。

## 1. 启动

```bash
# HTTP（OpenAPI 文档在 http://127.0.0.1:8000/docs）
python -m scripts.serve_api --bundle models/phase4/fusion_no_h_lr-v1.joblib --port 8000

# CLI
python -m scripts.predict_cli --product "Credit card" --narrative "I disputed a charge ..."
```

依赖：`fastapi`、`uvicorn`、`pydantic`（见 `requirements.txt` 的 phase4 段）。

## 2. 端点

| 方法 | 路径 | 说明 | 成功码 |
|---|---|---|---|
| GET | `/health` | 存活检查：模型版本、τ、标签数、已运行秒数 | 200 |
| GET | `/model` | 模型卡：版本、产物 sha256、git commit、sklearn 版本、测试指标 | 200 |
| GET | `/labels` | 166 个训练标签（测试集按 75 类口径计分） | 200 |
| POST | `/predict` | 单条预测 | 200 |

### POST /predict

请求体（除 `narrative` / `product` 至少给一个外，其余可缺省）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `narrative` | string | 投诉叙事，最长 20,000 字符 |
| `product` | string | 产品大类，如 `Credit card` |
| `sub_product` | string | 子产品 |
| `company` | string | 被投诉公司 |
| `state` | string | 两位州缩写 |
| `submitted_via` | string | 提交渠道 |
| `tags` | string \| string[] | 受理标签，多值用分号或数组 |
| `zip_code` | string | 邮编，只取前三位 |

响应：

```json
{
  "label": "Written notification about debt",
  "confidence": 0.7386,
  "abstained": false,
  "abstain_reason": null,
  "top_k": [
    {"label": "Written notification about debt", "probability": 0.7386},
    {"label": "Disclosure verification of debt", "probability": 0.0657},
    {"label": "Cont'd attempts collect debt not owed", "probability": 0.0386}
  ],
  "warnings": [],
  "model_version": "fusion_no_h_lr-v1",
  "latency_ms": 10.5
}
```

弃权时 `label` 为 `null`、`abstained` 为 `true`，`abstain_reason` 取：

| 原因 | 触发条件 | 处理建议 |
|---|---|---|
| `out_of_domain_product` | `product` 不在训练词表内 | 转人工或标注为新品类后重训 |
| `low_confidence` | 最高概率 < τ（τ 见 `/health`） | 转人工复核 |

## 3. 错误码

| 状态码 | `error.code` | 触发条件 |
|---|---|---|
| 400 | `no_signal` | `narrative` 与 `product` 都为空 |
| 400 | `too_long` | 叙事超过 20,000 字符 |
| 400 | `invalid_field` | 字段类型/取值不合法（如 `state` 写成州全名） |
| 413 | `payload_too_large` | 请求体超过 1 MB |
| 422 | — | 请求体不是 JSON 对象，或字段类型被 Pydantic 抢先拒绝 |

错误体统一为：

```json
{"error": {"code": "invalid_field", "field": "state", "message": "state 必须是两位字母缩写（如 CA），或留空"}}
```

## 4. 版本与可追溯

- 模型产物：`models/phase4/fusion_no_h_lr-v1.joblib`（A3：`feature_mode=fusion_no_indicator`，166 类、20,790 维，τ=0.200）
- 模型卡：`models/phase4/model_config.json`，记录 sha256、模型训练 commit、sklearn 版本、训练行数、
  τ 的选法、测试集指标
- `/model` 返回模型卡的关键字段，便于线上核对"跑的是不是这个版本"

## 5. CLI 与 HTTP 的等价性

| 行为 | HTTP | CLI |
|---|---|---|
| 合法输入 | 200 + JSON | 退出码 0 + 人类可读或 `--json` |
| 非法输入 | 400 + `error.code` | 退出码 2 + stderr 提示 |
| 弃权 | 200 + `abstained:true` | 打印弃权原因 |

`--json` 输出与 HTTP 响应体字段完全一致，可直接做批处理脚本的输入。
