# -*- coding: utf-8 -*-
"""阶段 4 报告用图：架构图 + 系统评估图。

图 1 架构图是纯绘图（不依赖数据），把接口边界画清楚：
    客户端 → 输入校验 → 特征 → 模型 → 弃权 → 输出，旁挂模型产物与日志。
图 2 读 results/phase4/system_eval.json：左panel 阈值-覆盖率-准确率，右panel 延迟分位。

用法：python -m scripts.make_figures_phase4
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "phase4"
OUT.mkdir(parents=True, exist_ok=True)



def _round1(x: float) -> float:
    """四舍五入到一位小数（Python 默认是银行家舍入，6.35 → 6.3，与正文口径不一致）。"""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _trim_white(path: Path, pad: int = 8) -> None:
    """裁掉图像四周的纯白留白。

    `bbox_inches="tight"` 对 `axis("off")` 的坐标系不起作用（底板的 bbox 仍被算进
    画布），架构图下方会留一条十几毫米的白带，排版时表现为图与图注之间的大空隙。
    """
    from PIL import Image, ImageChops

    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if not box:
        return
    x0, y0, x1, y1 = box
    im.crop((max(0, x0 - pad), max(0, y0 - pad),
             min(im.size[0], x1 + pad), min(im.size[1], y1 + pad))).save(path)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1a1a1a"
BLUE = "#4f81bd"
GREY = "#7f7f7f"
WARM = "#c0504d"


def _box(ax, x, y, w, h, title, sub="", color=BLUE, alpha=0.12, fontsize=8.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.0, edgecolor=color, facecolor=color, alpha=alpha))
    ax.text(x + w / 2, y + h / 2 + (0.035 if sub else 0), title, ha="center", va="center",
            fontsize=fontsize, color=INK, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.045, sub, ha="center", va="center",
                fontsize=fontsize - 1.2, color="#333333")


def _arrow(ax, x1, y1, x2, y2, style="-|>", color=GREY, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                                 linewidth=0.9, color=color, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def fig_arch() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    w, h, gap = 0.132, 0.20, 0.024
    y = 0.50
    xs = [0.02 + i * (w + gap) for i in range(6)]
    boxes = [
        ("客户端", "HTTP / CLI", GREY),
        ("输入校验", "normalize()", BLUE),
        ("特征构造", "FeatureBuilder", BLUE),
        ("分类模型 A3", "fusion_no_h_lr", WARM),
        ("弃权决策", "τ + 域外规则", WARM),
        ("结构化输出", "label / top-k", BLUE),
    ]
    for i, (title, sub, color) in enumerate(boxes):
        _box(ax, xs[i], y, w, h, title, sub, color=color,
             fontsize=(7.2 if i == 3 else 8.0))
    for i in range(5):
        _arrow(ax, xs[i] + w + 0.004, y + h / 2, xs[i + 1] - 0.006, y + h / 2)

    # 上方：模型产物与模型卡（横向合并成一个框，避免小字溢出）
    _box(ax, xs[2] + 0.01, 0.795, w + gap + w + 0.02, 0.155,
         "模型产物 + 模型卡", "fusion_no_h_lr-v1.joblib + config",
         color=WARM, fontsize=8.0)
    _arrow(ax, xs[3] + w / 2, 0.79, xs[3] + w / 2, y + h + 0.008, ls=":")

    # 下方：被拒绝的输入 / 日志
    _box(ax, xs[1], 0.155, w, 0.16, "400 / 413", "字段错、超长", color=WARM, fontsize=8.0)
    _arrow(ax, xs[1] + w / 2, y - 0.008, xs[1] + w / 2, 0.32, ls="--", color=WARM)
    _box(ax, xs[4], 0.155, w, 0.16, "结构化日志", "弃权原因 / 延迟", color=GREY, fontsize=8.0)
    _arrow(ax, xs[4] + w / 2, y - 0.008, xs[4] + w / 2, 0.32, ls=":")

    # 线型说明不放图内：图注里已经写了一遍，两处重复反而显得没对齐版式
    dst = OUT / "fig_arch.png"
    plt.savefig(dst, bbox_inches="tight")
    plt.close(fig)
    _trim_white(dst)


def fig_eval(ev: dict) -> None:
    sweep = [s for s in ev["sweep"] if s["coverage"] >= 0.05]
    cov = [s["coverage"] for s in sweep]
    acc = [s["accuracy"] for s in sweep]
    f1 = [s["macro_f1"] for s in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.55), dpi=300,
                                   gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.28})
    ax1.plot(cov, acc, "-o", ms=2.6, lw=1.1, color=BLUE, label="给出答案的准确率")
    ax1.plot(cov, f1, "-s", ms=2.4, lw=1.1, color=WARM, label="给出答案的宏 F1")
    t = ev["task"]
    ax1.axvline(t["coverage"], color=GREY, ls="--", lw=0.9)
    # 注释只标“部署点在哪”：覆盖率与准确率在表 3 与图注里都有，写进图内会压住虚线
    ax1.annotate(f"部署点 τ={ev['tau']:.2f}",
                 xy=(t["coverage"], t["accuracy_when_answered"]),
                 xytext=(0.83, 0.305), ha="right", fontsize=7.2, color="#333333",
                 arrowprops=dict(arrowstyle="-", lw=0.7, color=GREY,
                                 shrinkA=2, shrinkB=2))
    ax1.set_xlabel("覆盖率（给出答案的比例）", fontsize=8)
    ax1.set_ylabel("给出答案的准确率 / 宏 F1", fontsize=7.8)
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0.16, 0.335)
    ax1.tick_params(labelsize=7.4)
    ax1.grid(linestyle=":", lw=0.5, alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=6.8, frameon=False, loc="upper center",
               bbox_to_anchor=(0.52, 1.20), ncol=2, handlelength=1.6)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    lat = ev["latency"]
    names = ["p50", "p95", "p99"]
    vals = [lat["p50_ms"], lat["p95_ms"], lat["p99_ms"]]
    bars = ax2.bar(names, vals, color=[BLUE, BLUE, WARM], width=0.55, alpha=0.9)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.04, f"{_round1(v):.1f}", ha="center",
                 va="bottom", fontsize=7.6)
    ax2.set_ylabel("API 进程内单条耗时 / ms", fontsize=8)
    ax2.set_ylim(0, max(vals) * 1.22)
    ax2.tick_params(labelsize=7.6)
    ax2.grid(axis="y", linestyle=":", lw=0.5, alpha=0.5)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.set_title(f"n={lat['n']:,}，吞吐 {lat['throughput_per_s']:.0f} 条/秒", fontsize=7.6,
                  color="#333333")
    dst = OUT / "fig_eval.png"
    plt.savefig(dst, bbox_inches="tight")
    plt.close(fig)
    _trim_white(dst)


def main() -> None:
    fig_arch()
    ev_path = ROOT / "results/phase4/system_eval.json"
    if ev_path.exists():
        fig_eval(json.loads(ev_path.read_text(encoding="utf-8")))
        print("saved", OUT / "fig_arch.png", OUT / "fig_eval.png")
    else:
        print("saved", OUT / "fig_arch.png", "(system_eval.json 不存在，跳过 fig_eval)")


if __name__ == "__main__":
    main()
