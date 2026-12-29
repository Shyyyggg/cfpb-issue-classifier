# -*- coding: utf-8 -*-
"""阶段 5 图：可靠性曲线 + 风险目标验收。数据只读 calibration_eval.json。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/phase5/fig_calibration.png"


def main() -> None:
    res = json.loads((ROOT / "results/phase5/calibration_eval.json").read_text(encoding="utf-8"))
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9))

    # ---- 左：可靠性曲线 ----
    styles = {
        "B0_raw_a3": ("B0 原始 A3", "#7f7f7f", "o"),
        "E1_platt": ("E1 Platt", "#1f77b4", "s"),
    }
    for key, (label, color, marker) in styles.items():
        bins = res["reliability"][key]
        kept = [b for b in bins if b["n"] >= 10]
        xs = [b["mean_conf"] for b in kept]
        ys = [b["accuracy"] for b in kept]
        sizes = [max(12, min(110, b["n"] / 60)) for b in kept]
        ax1.plot(xs, ys, color=color, marker=marker, markersize=4, linewidth=1.4, label=label)
        ax1.scatter(xs, ys, s=sizes, color=color, alpha=0.25, edgecolors="none")
        ece = res["results"][key]["ece_15bin"]
        ax1.annotate(f"{label}  ECE={ece:.3f}", xy=(0.03, 0.92 if key == "B0_raw_a3" else 0.84),
                     color=color, fontsize=9)
    ax1.plot([0, 1], [0, 1], "--", color="#444", linewidth=1, label="完全校准")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("平均置信度（分箱）")
    ax1.set_ylabel("经验准确率")
    ax1.set_title("(a) 可靠性曲线（域内测试集，15 箱）", fontsize=10.5)
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(loc="lower right", fontsize=8, frameon=False)

    # ---- 右：目标错误率验收 ----
    rows = res["risk_control"]["B0_raw_a3"]
    targets = [r["target_max_error"] for r in rows]
    observed = [r["test_error_when_answered"] for r in rows]
    x = range(len(targets))
    w = 0.36
    ax2.bar([i - w / 2 for i in x], targets, width=w, color="#9ecae1", label="目标错误率（校准段选）")
    ax2.bar([i + w / 2 for i in x], observed, width=w, color="#e6550d", label="测试集实际错误率")
    for i, (t, o) in enumerate(zip(targets, observed)):
        ax2.text(i + w / 2, o + 0.008, f"{o:.3f}", ha="center", fontsize=8.2, color="#7a2700")
        ax2.text(i - w / 2, t + 0.008, f"{t:.2f}", ha="center", fontsize=8.2, color="#22556e")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([f"{t:.2f}" for t in targets])
    ax2.set_xlabel("目标最大错误率")
    ax2.set_ylabel("回答错误率（1 - 准确率）")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("(b) 风险目标全部未达标（B0=E1）", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print("saved", OUT)


if __name__ == "__main__":
    main()
