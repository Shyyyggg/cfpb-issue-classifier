# -*- coding: utf-8 -*-
"""
features.py — 阶段 3 特征构建：元数据、文本、融合。

设计原则
--------
1. 所有编码器只在训练集上 fit，验证/测试集只 transform，避免泄漏。
2. 明确排除标签派生字段与处理后字段：sub_issue、company_response、
   timely_response、company_public_response、date_sent_to_company。
3. 文本缺失（77% 左右）不是异常：空叙事得到全零 TF-IDF，另加
   has_narrative 指示变量，让模型自己学“有没有文本”的差异。
4. 高基数 company 只保留训练集出现 >= min_company_count 的取值，其余归 OTHER。
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from .parser import Complaint, UNKNOWN

# 只使用“投诉提交时即可获得”的字段。
# tags 是 CFPB 在受理时打的标签，不是 issue 的派生字段；可以使用。
META_COLS: List[str] = [
    "product",
    "sub_product",
    "state",
    "zip3",
    "company",
    "submitted_via",
    "tags",
]

EXCLUDED_COLS: List[str] = [
    "sub_issue",                 # issue 的子类，标签泄漏
    "company_response",          # 处理结果
    "timely_response",           # 处理结果
    "company_public_response",   # 投诉之后产生
    "date_sent_to_company",      # 投诉之后产生
    "complaint_id",              # 标识，不作为特征
]


def complaints_to_frame(complaints: Iterable[Complaint]) -> pd.DataFrame:
    """把 Complaint 列表转成实验用 DataFrame。"""
    rows = []
    for c in complaints:
        zip_code = (c.zip_code or "").strip()
        zip3 = zip_code[:3] if zip_code and zip_code != UNKNOWN else UNKNOWN
        rows.append(
            {
                "date_received": c.date_received or UNKNOWN,
                "product": c.product or UNKNOWN,
                "sub_product": c.sub_product or UNKNOWN,
                "state": c.state or UNKNOWN,
                "zip3": zip3,
                "company": c.company or UNKNOWN,
                "submitted_via": c.submitted_via or UNKNOWN,
                "tags": getattr(c, "tags", UNKNOWN) or UNKNOWN,
                "narrative": (c.narrative or "").strip(),
                "issue": c.issue or UNKNOWN,
            }
        )
    df = pd.DataFrame(rows)
    for col in META_COLS:
        df[col] = df[col].fillna(UNKNOWN).astype(str)
    df["narrative"] = df["narrative"].fillna("").astype(str)
    df["has_narrative"] = df["narrative"].str.len() > 0
    return df


class FeatureBuilder:
    """在训练集上 fit，在任意 split 上 transform。

    mode:
      meta                 -> 仅元数据 one-hot（= 消融 A1 的特征面）
      text                 -> 仅 TF-IDF（= 消融 A2 的特征面）
      fusion               -> 元数据 + TF-IDF + has_narrative（= 完整模型 A0）
      fusion_no_indicator  -> 元数据 + TF-IDF，去掉 has_narrative（= 消融 A3）
      text_svd             -> TF-IDF 的 SVD 稠密表示（给 LightGBM 用）
      fusion_svd           -> 元数据 + SVD + has_narrative

    消融关系：fusion_no_indicator 与 fusion 的差别**只有最后一列指示变量**，
    其余列顺序与数值完全一致，因此两者指标之差可直接归因于“是否告诉模型
    这条投诉有没有叙事”。这是 A3 能成立的前提，由
    tests/test_features.py::test_fusion_no_indicator_drops_only_the_indicator 守住。
    """

    def __init__(
        self,
        meta_cols: Sequence[str] = META_COLS,
        min_frequency: int = 20,
        min_company_count: int = 50,
        max_features: int = 20000,
        ngram_range: tuple = (1, 2),
        min_df: int = 2,
        svd_components: int = 200,
        seed: int = 42,
        fit_text: bool = True,
    ) -> None:
        self.meta_cols = list(meta_cols)
        self.min_frequency = min_frequency
        self.min_company_count = min_company_count
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.svd_components = svd_components
        self.seed = seed
        self.fit_text = fit_text

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.company_keep_ = set(
            df["company"].value_counts().loc[lambda s: s >= self.min_company_count].index
        )
        meta = self._meta_frame(df)

        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=self.min_frequency,
            sparse_output=True,
        )
        self.encoder_.fit(meta)

        if not self.fit_text:
            self.tfidf_ = None
            self.svd_ = None
            return self

        narratives = df.loc[df["has_narrative"], "narrative"]
        if len(narratives) == 0:
            raise ValueError("训练集没有任何叙事文本，无法 fit TF-IDF")

        self.tfidf_ = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=True,
            stop_words="english",
            dtype=np.float32,
        )
        self.tfidf_.fit(narratives)

        if self.svd_components:
            text_train = self.tfidf_.transform(narratives)
            n_components = min(
                self.svd_components, text_train.shape[1] - 1, text_train.shape[0] - 1
            )
            if n_components >= 2:
                self.svd_ = TruncatedSVD(n_components=n_components, random_state=self.seed)
                self.svd_.fit(text_train)
            else:
                self.svd_ = None
        else:
            self.svd_ = None
        return self

    # -------------------------------------------------------------- transform
    def transform(self, df: pd.DataFrame, mode: str = "fusion") -> csr_matrix:
        meta = self.encoder_.transform(self._meta_frame(df)).tocsr()

        if mode == "meta":
            return meta

        if self.tfidf_ is None:
            raise ValueError(f"mode={mode} 需要文本特征，但 FeatureBuilder 未 fit 文本")

        text = self.tfidf_.transform(df["narrative"].fillna("")).tocsr()

        if mode == "text":
            return text

        # 消融 A3：融合但去掉 has_narrative 指示变量。
        # 必须在构造 indicator 之前返回——这条分支的本意就是“不碰指示变量”。
        if mode == "fusion_no_indicator":
            return hstack([meta, text], format="csr")

        indicator = csr_matrix(
            df[["has_narrative"]].to_numpy(dtype=np.float32)
        )

        if mode == "fusion":
            return hstack([meta, text, indicator], format="csr")

        if mode == "text_svd":
            if self.svd_ is None:
                raise ValueError("SVD 未初始化")
            return csr_matrix(self.svd_.transform(text))

        if mode == "fusion_svd":
            if self.svd_ is None:
                raise ValueError("SVD 未初始化")
            return hstack(
                [meta, csr_matrix(self.svd_.transform(text)), indicator], format="csr"
            )

        raise ValueError(f"未知 mode: {mode}")

    # ---------------------------------------------------------------- helpers
    def _meta_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.meta_cols].copy()
        out["company"] = out["company"].where(
            out["company"].isin(self.company_keep_), "OTHER"
        )
        return out.astype(str)