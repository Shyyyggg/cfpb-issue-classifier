# -*- coding: utf-8 -*-
import numpy as np

from src.features import FeatureBuilder, complaints_to_frame
from src.parser import Complaint


def _c(issue, product="Credit reporting", narrative="", company="ACME", zip_code="75001"):
    return Complaint(
        date_received="2024-01-01",
        product=product,
        sub_product="Credit reporting",
        issue=issue,
        narrative=narrative,
        company=company,
        state="TX",
        zip_code=zip_code,
        tags="",
        submitted_via="Web",
        complaint_id=str(abs(hash((issue, narrative, company)))),
    )


def _frame():
    rows = [
        _c("A", narrative="debt collection call about a loan"),
        _c("A", narrative="debt collection call about a loan again"),
        _c("B", narrative="credit report has a wrong balance"),
        _c("B", narrative=""),
        _c("C", narrative="", product="Checking or savings account"),
        _c("A", narrative="debt collection letter", company="OTHER CO"),
    ]
    return complaints_to_frame(rows)


def test_frame_has_required_columns():
    df = _frame()
    assert {"product", "narrative", "issue", "has_narrative", "zip3"} <= set(df.columns)
    assert df["has_narrative"].sum() == 4


def test_fusion_transform_shapes_and_missing_text():
    df = _frame()
    builder = FeatureBuilder(min_frequency=1, min_company_count=1, svd_components=5).fit(df)
    X = builder.transform(df, "fusion")
    assert X.shape[0] == len(df)
    # 无叙事样本的 TF-IDF 块为全零
    text = builder.transform(df[~df["has_narrative"]], "text")
    assert text.nnz == 0
    # 元数据块 + 文本块 + 1 列指示变量
    assert X.shape[1] > builder.transform(df, "meta").shape[1]


def test_svd_modes_run():
    df = _frame()
    builder = FeatureBuilder(min_frequency=1, min_company_count=1, svd_components=3).fit(df)
    assert builder.transform(df, "text_svd").shape[1] >= 2
    assert builder.transform(df, "fusion_svd").shape[0] == len(df)


def test_unknown_category_is_ignored():
    train = _frame()
    builder = FeatureBuilder(min_frequency=1, min_company_count=1).fit(train)
    unseen = complaints_to_frame([_c("A", product="Never seen product", company="NEW CO")])
    X = builder.transform(unseen, "meta")
    assert X.shape[0] == 1
    assert np.isfinite(X.sum())