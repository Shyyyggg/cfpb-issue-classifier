# -*- coding: utf-8 -*-
"""
models.py — 阶段 3 的模型工厂。

四个层次（对应指导文件“至少三种有意义的方法”）：
  majority      : 全局多数类，最笨基线
  product_rule  : Product -> 该类最常见 Issue，阶段 1 的可解释规则基线
  meta_lr       : 元数据 one-hot + 逻辑回归，可解释的元数据单线
  text_lr       : TF-IDF + 逻辑回归，阶段 2 文本基线
  fusion_lr     : 元数据 + 文本 + has_narrative，可解释的融合模型
  fusion_no_h_lr: 元数据 + 文本，去掉 has_narrative，消融 A3 用
  fusion_lgbm   : 元数据 + 文本 SVD + has_narrative，非线性融合模型
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# 模型 -> FeatureBuilder.transform 的 mode
MODEL_MODES: Dict[str, str] = {
    "meta_lr": "meta",
    "text_lr": "text",
    "fusion_lr": "fusion",
    "fusion_no_h_lr": "fusion_no_indicator",
    "fusion_lgbm": "fusion_svd",
}

# 使用逻辑回归的模型名。experiment.py 的选参网格复用这一集合，
# 保证 fusion_no_h_lr 与 fusion_lr 走完全相同的选参协议（A3 可比的前提）。
LR_MODELS = frozenset({"meta_lr", "text_lr", "fusion_lr", "fusion_no_h_lr"})

# 消融模型 -> 基准模型。
# 消融模型**不单独选参**，直接继承基准模型在同一次运行里选出的超参：
# 只有这样，A0 与 A3 的差值才只反映“特征少了指示变量”这一件事，
# 而不会混入“两者各自调参调到了不同 C”的差异。
ABLATION_OF: Dict[str, str] = {
    "fusion_no_h_lr": "fusion_lr",
}


class MajorityModel:
    """全局多数类基线。"""

    def fit(self, df: pd.DataFrame) -> "MajorityModel":
        self.label_ = df["issue"].value_counts().idxmax()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.label_, dtype=object)


class ProductRuleModel:
    """Product -> 训练集中该产品下最高频的 Issue；未见产品回退到全局多数类。"""

    def fit(self, df: pd.DataFrame) -> "ProductRuleModel":
        self.fallback_ = df["issue"].value_counts().idxmax()
        self.mapping_ = (
            df.groupby("product")["issue"]
            .agg(lambda s: s.value_counts().idxmax())
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (
            df["product"]
            .map(self.mapping_)
            .fillna(self.fallback_)
            .to_numpy(dtype=object)
        )


def make_model(name: str, seed: int = 42, **kwargs):
    """返回未训练的模型。超参数通过 kwargs 覆盖。"""
    if name == "majority":
        return MajorityModel()
    if name == "product_rule":
        return ProductRuleModel()

    if name in LR_MODELS:
        params = dict(
            C=1.0,
            max_iter=300,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        )
        params.update(kwargs)
        return LogisticRegression(**params)

    if name == "fusion_lgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "fusion_lgbm 需要 lightgbm：pip install lightgbm"
            ) from exc
        params = dict(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        params.update(kwargs)
        return LGBMClassifier(**params)

    raise ValueError(f"未知模型: {name}")