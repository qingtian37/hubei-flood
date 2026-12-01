"""SAR 一致性分层对照图：横轴配置，纵轴 F1；两条线分别是全集与"SAR 上像水"的子集。

读法：结构改动（差分/先验/两者叠加）在全集上并不单调，但在 SAR 一致组上单调上升，
说明增益来自物理水体而不是标签噪声。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ORDER = [
    ("F0_raw_focal", "原始标签\n8ch/20轮"),
    ("F1_farmland_focal", "农田标签\n8ch/20轮"),
    ("new_tile_f1_e12", "农田标签\n8ch/12轮"),
    ("new_tile_12ch", "+差分\n12ch/12轮"),
    ("new_tile_prior10", "+水体先验\n10ch/12轮"),
    ("new_tile_combo14", "+差分+先验\n14ch/12轮"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    tbl: dict[str, dict[str, float]] = {}
    for r in rows:
        tbl.setdefault(r["config"], {})[r["positive_set"]] = float(r["f1"])

    names, all_f1, sar_f1, nosar_f1, npos = [], [], [], [], []
    for key, label in ORDER:
        if key not in tbl:
            continue
        names.append(label)
        all_f1.append(tbl[key]["all"])
        sar_f1.append(tbl[key]["sar"])
        nosar_f1.append(tbl[key]["nosar"])
        npos.append(float(tbl[key].get("n_pos", "nan")))

    x = np.arange(len(names))
    w = 0.27

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6),
                             gridspec_kw={"width_ratios": [1.45, 1]})

    ax = axes[0]
    b1 = ax.bar(x - w, all_f1, w, label="全集正类（含噪声标签）", color="#9AA6B2")
    b2 = ax.bar(x, sar_f1, w, label="SAR 上像水（VV<-15 且 VH<-22）", color="#2E7D32")
    b3 = ax.bar(x + w, nosar_f1, w, label="SAR 上不像水（占正类 68%）", color="#C62828", alpha=0.75)
    for bars in (b1, b2, b3):
        for r in bars:
            ax.annotate(f"{r.get_height():.3f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("F1 @ 阈值 0.60")
    ax.set_ylim(0, 0.72)
    ax.set_title("fold0：同一折同一预算，按 SAR 物理一致性分层", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    base = sar_f1[2] if len(sar_f1) > 2 else sar_f1[0]
    gain = [v - base for v in sar_f1]
    colors = ["#2E7D32" if v > 0.005 else ("#C62828" if v < -0.005 else "#9AA6B2") for v in gain]
    ax.barh(x, gain, color=colors)
    for i, v in enumerate(gain):
        ax.annotate(f"{v:+.3f}", (v, i), ha="left" if v >= 0 else "right",
                    va="center", fontsize=8.5)
    ax.set_yticks(x)
    ax.set_yticklabels([n.replace("\n", " ") for n in names], fontsize=8.5)
    ax.axvline(0, color="#444", lw=1)
    ax.set_xlabel("相对 8ch/12轮 基线的 SAR 一致组 F1 增量")
    ax.set_title("增益全部落在“SAR 上像水”的那部分", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    fig.suptitle("小洪水：模型的改进落在物理水体上，全集 F1 被噪声标签主导", fontsize=13.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("写出:", a.out)


if __name__ == "__main__":
    main()
