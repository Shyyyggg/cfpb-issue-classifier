# -*- coding: utf-8 -*-
"""用正式结果画两张图：核心比较（带 95% CI）与 Top 10 混淆对。

图 1 采用双面板：左面板只放全量 16,931 条的模型，右面板单独放
只覆盖 1,469 条有叙事子集的 text_lr。这样避免"文本单线看起来最高"
造成的误读——两栏共用刻度，但用分隔与标题明确标注总体不同。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "output" / "phase3-report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

a3 = json.load(open(ROOT / "results/phase3/a3_200k.json"))
core = json.load(open(ROOT / "results/phase3/core_5.json"))
lgbm = json.load(open(ROOT / "results/phase3/lgbm_pair.json"))

rows = {}
for src in (core, lgbm):
    for r in src["results"]:
        rows[r["model"]] = r
for r in a3["results"]:
    rows.setdefault(r["model"], r)

order = [
    ("fusion_lr", "融合 LR (A0)"),
    ("fusion_no_h_lr", "融合 LR 去指示 (A3)"),
    ("fusion_lgbm", "LightGBM (M4)"),
    ("meta_lr", "元数据 LR"),
    ("product_rule", "Product 规则"),
    ("majority", "多数类"),
]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(6.2, 2.8), dpi=260,
    gridspec_kw={"width_ratios": [4.2, 1.7], "wspace": 0.08},
)

vals, los, his, labels = [], [], [], []
for key, name in order:
    t = rows[key]["test"]
    vals.append(t["macro_f1"])
    los.append(t["macro_f1_ci95"][0])
    his.append(t["macro_f1_ci95"][1])
    labels.append(name)

y = np.arange(len(vals))[::-1]
colors = ["#c0504d", "#c0504d", "#4f81bd", "#8064a2", "#7f7f7f", "#a6a6a6"]
ax1.barh(y, vals, color=colors, height=0.62, alpha=0.9)
ax1.errorbar(vals, y, xerr=[np.array(vals) - los, np.array(his) - vals],
             fmt="none", ecolor="#333333", elinewidth=1.1, capsize=3)
for yi, v, hi in zip(y, vals, his):
    ax1.text(hi + 0.004, yi, f"{v:.4f}", va="center", fontsize=8.6, color="#222222")

ax1.set_yticks(y)
ax1.set_yticklabels(labels, fontsize=8.8)
ax1.set_xlabel("宏 F1（全量测试集 n=16,931）", fontsize=8.6)
ax1.tick_params(axis="x", labelsize=8)
ax1.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.5)
ax1.set_axisbelow(True)
ax1.set_xlim(0, 0.26)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)

# —— 右面板：文本单线单独一格（共用同一刻度，但明确标注总体不同）——
tl = rows["text_lr"]["test"]
yv = [len(vals) / 2 - 1.0]
ax2.barh(yv, [tl["macro_f1"]], color="#2e75b6", height=0.5, alpha=0.45,
         hatch="//", edgecolor="#2e75b6")
ax2.errorbar([tl["macro_f1"]], yv,
             xerr=[[tl["macro_f1"] - tl["macro_f1_ci95"][0]],
                   [tl["macro_f1_ci95"][1] - tl["macro_f1"]]],
             fmt="none", ecolor="#1f4e79", elinewidth=1.1, capsize=3)
ax2.text(tl["macro_f1_ci95"][1] + 0.008, yv[0], "0.2547", va="center",
         fontsize=8.6, color="#1f4e79", fontweight="bold")
ax2.set_ylim(-0.9, len(vals) - 0.1)
ax2.set_yticks([])
ax2.set_xlabel("同一刻度", fontsize=8)
ax2.set_xlim(0, 0.26)
ax2.tick_params(axis="x", labelbottom=False)
ax2.tick_params(axis="x", labelsize=7.8)
ax2.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.5)
ax2.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.set_title("text_lr\n仅 1,469 条有叙事\n68 类，不可比", fontsize=7.8,
              color="#1f4e79", pad=3)

plt.savefig(OUT / "fig1.png", bbox_inches="tight")
plt.close(fig)

# ---- 图 2：Top10 混淆对 ----
r = [x for x in a3["results"] if x["model"] == "fusion_lr"][0]
pc = {p["label"]: p for p in r["per_class"]}
top = r["top_confusions"][:10]
short = {
    "Incorrect information on your report": "报告信息错误",
    "Improper use of your report": "报告被不当使用",
    "Problem with a company's investigation into an existing problem": "调查处理不当",
    "Problem with fraud alerts or security freezes": "欺诈警报/安全冻结",
    "Credit monitoring or identity theft protection services": "信用监测/身份保护",
    "Unable to get your credit report or credit score": "无法获取信用报告",
    "Attempts to collect debt not owed": "催收不欠之债",
    "Took or threatened to take negative or legal action": "威胁采取负面/法律行动",
}
lbl = [f"{short.get(c['true'], c['true'][:14])} → {short.get(c['pred'], c['pred'][:14])}" for c in top]
cnt = [c["count"] for c in top]
share = [100 * c["count"] / pc[c["true"]]["support"] for c in top]

fig, ax = plt.subplots(figsize=(5.9, 3.05), dpi=260)
y2 = np.arange(len(cnt))[::-1]
ax.barh(y2, cnt, color="#4f81bd", height=0.66, alpha=0.9)
for yi, v, sh in zip(y2, cnt, share):
    ax.text(v + 30, yi, f"{v:,}（{sh:.1f}%）", va="center", fontsize=7.8)
ax.set_yticks(y2)
ax.set_yticklabels(lbl, fontsize=8)
ax.set_xlabel("错分样本数（括号内为占该真实类的比例）", fontsize=9)
ax.set_xlim(0, max(cnt) * 1.28)
ax.tick_params(axis="x", labelsize=8.5)
ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "fig2.png", bbox_inches="tight")
plt.close(fig)
print("saved", OUT / "fig1.png", OUT / "fig2.png")

# ---- 图 3（附录）：support 规模与单类 F1 ----
# 直接由逐条预测复算，与正文 §5.2 的分箱口径一致
import collections

_z = np.load(ROOT / "results/phase3/preds_200k.npz", allow_pickle=True)
_y, _pred = _z["y"], _z["pred_fusion_lr"]
_cnt = collections.Counter(_y)


def _f1(lab):
    tp = int(((_pred == lab) & (_y == lab)).sum())
    fp = int(((_pred == lab) & (_y != lab)).sum())
    fn = int(((_pred != lab) & (_y == lab)).sum())
    p_ = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if p_ + r_ == 0 else 2 * p_ * r_ / (p_ + r_)


_bins = [("1–9 条", 1, 9), ("10–99 条", 10, 99), ("100–999 条", 100, 999),
         ("≥1000 条", 1000, 10 ** 9)]
_labs = sorted(set(_y))
_names, _means, _ncls, _zero = [], [], [], []
for name, lo, hi in _bins:
    ls = [l for l in _labs if lo <= _cnt[l] <= hi]
    fs = [_f1(l) for l in ls]
    _names.append(f"{name}（{len(ls)} 类）")
    _means.append(sum(fs) / len(fs))
    _ncls.append(len(ls))
    _zero.append(sum(1 for f in fs if f == 0))

fig, ax = plt.subplots(figsize=(4.3, 1.55), dpi=300)
_y3 = np.arange(len(_means))[::-1]
ax.barh(_y3, _means, color="#4f81bd", height=0.58, alpha=0.9)
for yi, v, z, n in zip(_y3, _means, _zero, _ncls):
    tag = f"{v:.4f}" + (f"（{z} 类为 0）" if z else "")
    ax.text(v + 0.006, yi, tag, va="center", fontsize=8.0, color="#222222")
ax.set_yticks(_y3)
ax.set_yticklabels(_names, fontsize=8.0)
ax.set_xlim(0, 0.415)
ax.set_xlabel("箱内各类 F1 的均值（fusion_lr）", fontsize=7.8)
ax.tick_params(axis="x", labelsize=7.6)
ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "fig3.png", bbox_inches="tight")
plt.close(fig)
print("saved fig3", OUT / "fig3.png")
