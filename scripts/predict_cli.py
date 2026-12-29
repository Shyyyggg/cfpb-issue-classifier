# -*- coding: utf-8 -*-
"""predict_cli.py — 命令行入口，与 HTTP 接口共用同一套校验与弃权逻辑。

用法：
    python -m scripts.predict_cli --product "Credit card" \
        --narrative "I disputed a charge ..." [--json] [--calibration policy.json]

    echo '{"product":"Credit card","narrative":"..."}' | python -m scripts.predict_cli --stdin

退出码：0 正常（含弃权）、2 输入不合法——便于脚本串联时区分"算不出"与"算错了"。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.service import InputError, Predictor  # noqa: E402

DEFAULT_BUNDLE = ROOT / "models/phase4/fusion_no_h_lr-v1.joblib"


def _payload(args) -> dict:
    if args.stdin:
        return json.loads(sys.stdin.read())
    payload = {
        "narrative": args.narrative or "",
        "product": args.product or "",
    }
    for key in ("sub_product", "company", "state", "submitted_via", "tags", "zip_code"):
        value = getattr(args, key)
        if value:
            payload[key] = value
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="CFPB 投诉问题分类（命令行）")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--calibration", default=None,
                    help="可选：阶段 5 校准策略 JSON（不传则输出与阶段 4 一致）")
    ap.add_argument("--narrative", help="投诉叙事原文")
    ap.add_argument("--product", help="产品大类")
    ap.add_argument("--sub_product")
    ap.add_argument("--company")
    ap.add_argument("--state")
    ap.add_argument("--submitted_via")
    ap.add_argument("--tags")
    ap.add_argument("--zip_code")
    ap.add_argument("--stdin", action="store_true", help="从标准输入读 JSON")
    ap.add_argument("--json", action="store_true", help="输出原始 JSON")
    args = ap.parse_args()

    predictor = (Predictor.load(args.bundle, args.calibration) if args.calibration
                 else Predictor.load(args.bundle))
    try:
        result = predictor.predict(_payload(args))
    except InputError as exc:
        if args.json:
            print(json.dumps({"error": exc.to_dict()}, ensure_ascii=False))
        else:
            print(f"输入不合法 [{exc.field}] {exc.message}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False))
        return 0

    if result.abstained:
        if result.abstain_reason == "out_of_domain_product":
            print(f"弃权（out_of_domain_product）  产品线不在训练词表内（最高置信度 {result.confidence:.3f}）")
        else:
            print(f"弃权（low_confidence）  最高置信度 {result.confidence:.3f} < τ")
        print("建议：转人工复核，或补充叙事后再试。")
    else:
        print(f"预测类别：{result.label}")
        print(f"置信度：{result.confidence:.3f}    模型：{result.model_version}")
        if result.calibrated_confidence is not None:
            print(f"校准置信度：{result.calibrated_confidence:.3f}（估计判对概率，全局映射）")
        print("备选：")
        for item in result.top_k[1:]:
            print(f"  {item['label']}  {item['probability']:.3f}")
    print(f"耗时 {result.latency_ms:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
