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


def test_fusion_no_indicator_drops_only_the_indicator():
    """A3 成立的前提：去指示变量的融合矩阵 = 融合矩阵去掉最后一列。

    两者只要有任何别的差异，A3 的 Δ 就不能归因于指示变量。
    """
    df = _frame()
    builder = FeatureBuilder(min_frequency=1, min_company_count=1).fit(df)
    full = builder.transform(df, "fusion")
    no_ind = builder.transform(df, "fusion_no_indicator")

    assert no_ind.shape[0] == full.shape[0]
    assert no_ind.shape[1] + 1 == full.shape[1]

    # 列数 = 元数据块 + 文本块，没有多余列
    expected_cols = (
        builder.transform(df, "meta").shape[1] + builder.transform(df, "text").shape[1]
    )
    assert no_ind.shape[1] == expected_cols

    # 前 no_ind.shape[1] 列与融合矩阵逐元素相同
    assert (full.tocsc()[:, : no_ind.shape[1]] != no_ind.tocsc()).nnz == 0

    # 被去掉的那一列正是 has_narrative
    indicator = np.asarray(full.tocsc()[:, -1].todense()).ravel()
    assert np.array_equal(indicator, df["has_narrative"].to_numpy(dtype=float))


def test_fusion_no_h_lr_is_registered_as_lr_model():
    """消融 A3 的模型必须与 fusion_lr 同族（同一选参协议），否则不可比。"""
    from sklearn.linear_model import LogisticRegression

    from src.models import LR_MODELS, MODEL_MODES, make_model

    assert MODEL_MODES["fusion_no_h_lr"] == "fusion_no_indicator"
    assert "fusion_no_h_lr" in LR_MODELS
    assert isinstance(make_model("fusion_no_h_lr"), LogisticRegression)


def test_unknown_category_is_ignored():
    train = _frame()
    builder = FeatureBuilder(min_frequency=1, min_company_count=1).fit(train)
    unseen = complaints_to_frame([_c("A", product="Never seen product", company="NEW CO")])
    X = builder.transform(unseen, "meta")
    assert X.shape[0] == 1
    assert np.isfinite(X.sum())