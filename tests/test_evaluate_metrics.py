# -*- coding: utf-8 -*-
"""weighted F1 的手工复算测试。"""
from src.evaluate import weighted_f1


def test_weighted_f1_uses_support_weights():
    # A: TP=2, FP=1, FN=0，所以 F1=0.8；B: F1=0。
    # weighted F1 = (0.8*2 + 0*1) / 3。
    assert weighted_f1(["A", "A", "B"], ["A", "A", "A"]) == 1.6 / 3


def test_weighted_f1_empty_input_is_zero():
    assert weighted_f1([], []) == 0.0
