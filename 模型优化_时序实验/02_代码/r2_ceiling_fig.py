"""标签天花板诊断图：Sen1Floods11 干净标签 vs MMFlood 清洗标签。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    base = Path(a.exp) / "03_结果" / "farmland_round2"
    import csv
    rows = list(csv.DictReader((base / "sen1_line_a" / "sen1_line_a_history.csv")
                               .open(encoding="utf-8-sig")))
    ep = [int(r["epoch"]) for r in rows]
    f1 = [float(r["f1"]) for r in rows]
    prec = [float(r["precision"]) for r in rows]
    rec = [float(r["recall"]) for r in rows]
    mean_f1 = float(np.mean(f1))
    best_f1 = float(np.max(f1))
    best_ep = ep[int(np.argmax(f1))]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # 左：逐 epoch 曲线
    ax = axes[0]
    ax.plot(ep, f1, "o-", color="#2C6E9B", lw=2, ms=5, label="F1")
    ax.plot(ep, prec, "s--", color="#7F7F7F", lw=1.4, ms=4, alpha=.85, label="precision")
    ax.plot(ep, rec, "^--", color="#D9534F", lw=1.4, ms=4, alpha=.85, label="recall")
    ax.axhline(mean_f1, color="#2C6E9B", ls=":", lw=1.5)
    ax.annotate(f"20 轮均值 {mean_f1:.3f}", xy=(1, mean_f1 + 0.012), color="#2C6E9B", fontsize=10)
    ax.scatter([best_ep], [best_f1], s=150, facecolors="none", edgecolors="#2CA02C", lw=2.2, zorder=5)
    ax.annotate(f"最佳 {best_f1:.3f} @ep{best_ep}", xy=(best_ep, best_f1),
                xytext=(best_ep - 6, best_f1 + 0.035), fontsize=10, color="#1E7B1E",
                arrowprops=dict(arrowstyle="->", color="#2CA02C"))
    ax.set_xlabel("epoch")
    ax.set_ylabel("指标")
    ax.set_ylim(0.52, 1.0)
    ax.set_title(f"Sen1Floods11 手工干净标签（留出 Bolivia+Ghana，65 chip）")
    ax.grid(alpha=.25)
    ax.legend(loc="lower right", framealpha=.9)

    # 右：跨数据集对比
    ax = axes[1]
    labels = ["MMFlood\n原始标签(8ch)", "MMFlood\n农田清洗(8ch)", "MMFlood\n农田清洗(12ch)*",
              "Sen1F11\n干净标签(2ch)"]
    vals = [0.2360, 0.3200, np.nan, mean_f1]
    bests = [None, None, None, best_f1]
    colors = ["#9E9E9E", "#2C6E9B", "#B0B0B0", "#2CA02C"]
    bars = ax.bar(labels, [v if not np.isnan(v) else 0.0 for v in vals], color=colors,
                  edgecolor="black", lw=.7, width=.62)
    for i, (v, b) in enumerate(zip(vals, bests)):
        if np.isnan(v):
            ax.text(i, 0.02, "训练中", ha="center", va="bottom", fontsize=10, color="#666")
            continue
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        if b is not None:
            ax.plot([i - .31, i + .31], [b, b], color="#1E7B1E", lw=1.6, ls="--")
            ax.text(i + .33, b, f"最佳 {b:.3f}", va="center", fontsize=9.5, color="#1E7B1E")
    ax.set_ylabel("水体 F1（pooled @0.60）")
    ax.set_ylim(0, 0.95)
    ax.set_title("同一 UNet / 同一 focal 损失 / 同一 20 轮预算：换标签就换天花板")
    ax.grid(axis="y", alpha=.25)
    ax.text(0.02, 0.965, "* 12 通道差分实验进行中", transform=ax.transAxes, fontsize=9,
            color="#888", va="top")

    fig.suptitle("标签天花板诊断：模型不是瓶颈，标签定义才是", fontsize=15, y=1.0)
    fig.tight_layout()
    p = out / "fig_label_ceiling.png"
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("写出", p)
    print(json.dumps({"sen1_mean_f1": mean_f1, "sen1_best_f1": best_f1, "best_epoch": best_ep},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
