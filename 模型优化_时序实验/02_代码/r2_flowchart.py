"""技术路线总图：数据 -> 四个阶段 -> 结果 -> 下一步。"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_DATA = "#4C78A8"
C_S1 = "#54A24B"
C_S2 = "#E45756"
C_S3 = "#72B7B2"
C_S4 = "#F58518"
C_NEXT = "#B279A2"
C_BG = "#F7F7F7"


def box(ax, x, y, w, h, text, fc, tc="white", fs=11, weight="bold", alpha=0.92):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                   fc=fc, ec="none", alpha=alpha, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
            fontsize=fs, fontweight=weight, linespacing=1.5, zorder=3)


def arrow(ax, x0, y0, x1, y1, color="#555555"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2,
                                shrinkA=0, shrinkB=0), zorder=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    fig, ax = plt.subplots(figsize=(19, 13.5), dpi=160)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.add_patch(mp.Rectangle((0, 0), 1, 1, fc=C_BG, ec="none", zorder=0))

    ax.text(0.5, 0.972, "农田异常洪涝识别：数据与技术路线总图", ha="center", va="center",
            fontsize=23, fontweight="bold", color="#222222")
    ax.text(0.5, 0.940, "MMFlood 84 景 · 5 折 EMSR 激活隔离 · 双口径评价",
            ha="center", va="center", fontsize=12.5, color="#666666")

    # ---------------- 数据层 ----------------
    y_d, h_d = 0.845, 0.072
    ax.text(0.5, y_d + h_d + 0.020, "数据层", ha="center", va="center",
            fontsize=14, fontweight="bold", color=C_DATA)
    data_boxes = [
        ("MMFlood 时序切片\n84 景 / 31 事件\n11.3 GB", C_DATA, 0.030, 0.185),
        ("Sen1Floods11 v1.1\n446 chip / 11 国\n1.75 GB 手工标注", "#2F6F4E", 0.228, 0.175),
        ("Sentinel-2 L2A\n13 景 / 9 事件\nAWS STAC", "#8C3B3B", 0.416, 0.165),
        ("Sentinel-1 GRD\n事件期 VV/VH\n随切片", C_DATA, 0.594, 0.150),
        ("WorldCover 2021\ncrops 类别 40\n84 景全覆盖", "#3F6B3F", 0.757, 0.160),
        ("DEM 30m + OSM 水系\n低洼/河道辅助\n84 景全覆盖", "#7A5C3E", 0.830, 0.145),
    ]
    for t, c, x, w in data_boxes:
        box(ax, x, y_d, w, h_d, t, c, fs=9.6)

    # 数据 -> 阶段1
    arrow(ax, 0.50, y_d - 0.008, 0.50, 0.792)

    # ---------------- 阶段 1 ----------------
    y1, h1 = 0.700, 0.088
    ax.text(0.5, y1 + h1 + 0.016, "阶段 1 · 第一轮物理清洗（已完成）", ha="center",
            va="center", fontsize=13.5, fontweight="bold", color=C_S1)
    box(ax, 0.055, y1, 0.265, h1,
        "SAR 物理体检\nVV<−15 且 VH<−22 记水\n灾前灾后均水=永久水体",
        C_S1, fs=9.8)
    box(ax, 0.375, y1, 0.250, h1,
        "剔除假水\n云影 / 山影 / 风后干地\nΔVV≥2 dB 才算新增",
        C_S1, fs=9.8)
    box(ax, 0.680, y1, 0.265, h1,
        "产出\nlabel_clean / ignore_clean\nclean_action + 体检表",
        C_S1, fs=9.8)
    arrow(ax, 0.320, y1 + h1 / 2, 0.373, y1 + h1 / 2, C_S1)
    arrow(ax, 0.625, y1 + h1 / 2, 0.678, y1 + h1 / 2, C_S1)
    arrow(ax, 0.812, y1 - 0.006, 0.812, 0.652, C_S1)

    # ---------------- 阶段 2 ----------------
    y2, h2 = 0.556, 0.096
    ax.text(0.5, y2 + h2 + 0.016, "阶段 2 · 第二轮农田专属判读（已完成）", ha="center",
            va="center", fontsize=13.5, fontweight="bold", color=C_S2)
    ev = [
        ("① NDWI\n>0.05 水\n>0.15 强水", 0.028),
        ("② MNDWI\n>−0.05\n抑建筑裸地", 0.158),
        ("③ ΔNDWI\n>0.12 新增\n>0.22 强新增", 0.288),
        ("④ 农田掩膜\nWorldCover crops\n≥30% 记农田内", 0.418),
        ("⑤ 水系距离\n距永久水体\n≤50 像元", 0.548),
        ("⑥ 云/阴影\nSCL + 亮度\n>35% 不可评价", 0.678),
    ]
    for t, x in ev:
        box(ax, x, y2, 0.120, h2 * 0.78, t, "#C4626B", fs=8.8)
    box(ax, 0.812, y2, 0.150, h2 * 0.78,
        "5 类输出\n1 确认洪水 / 2 疑似\n3 永久 / 4 农田外 / 5 不可评价",
        "#9E2F3A", fs=8.6)
    arrow(ax, 0.802, y2 + h2 * 0.39, 0.810, y2 + h2 * 0.39, "#9E2F3A")

    box(ax, 0.055, 0.492, 0.400, 0.048,
        "关键发现：63% 原始水标签不在农田内（802,504 / 1,273,036 px）",
        "#FDEDEC", tc="#9E2F3A", fs=9.6, alpha=1.0)
    box(ax, 0.470, 0.492, 0.235, 0.048,
        "训练正类 412,047 px", "#FDEDEC", tc="#9E2F3A", fs=9.6, alpha=1.0)
    box(ax, 0.720, 0.492, 0.240, 0.048,
        "评价掩膜 11.61 M px", "#FDEDEC", tc="#9E2F3A", fs=9.6, alpha=1.0)
    arrow(ax, 0.887, y2 - 0.004, 0.887, 0.545, C_S2)

    # ---------------- 阶段 3 ----------------
    y3, h3 = 0.372, 0.098
    ax.text(0.5, y3 + h3 + 0.016, "阶段 3 · 训练与消融（已完成 5 折）", ha="center",
            va="center", fontsize=13.5, fontweight="bold", color=C_S3)
    box(ax, 0.055, y3, 0.245, h3,
        "模型\nU-Net (8 通道, base 24)\nSen1Floods11 预训练初始化", C_S3, fs=9.4)
    box(ax, 0.325, y3, 0.230, h3,
        "折划分\nEMSR 激活隔离五折\n同激活不跨折（防泄漏）", C_S3, fs=9.4)
    box(ax, 0.580, y3, 0.175, h3,
        "损失\nFocal + 正类权重≤10\n小洪水过采样", C_S3, fs=9.4)
    box(ax, 0.780, y3, 0.175, h3,
        "两档预算\n4ep×8batch（消融）\n20ep 全批次（结论）", C_S3, fs=9.4)
    arrow(ax, 0.302, y3 + h3 / 2, 0.323, y3 + h3 / 2, C_S3)
    arrow(ax, 0.557, y3 + h3 / 2, 0.578, y3 + h3 / 2, C_S3)
    arrow(ax, 0.757, y3 + h3 / 2, 0.778, y3 + h3 / 2, C_S3)
    arrow(ax, 0.30, y3 - 0.006, 0.30, 0.325, C_S3)

    # ---------------- 阶段 4 ----------------
    y4, h4 = 0.232, 0.090
    ax.text(0.5, y4 + h4 + 0.016, "阶段 4 · 双口径评价（已完成）", ha="center",
            va="center", fontsize=13.5, fontweight="bold", color=C_S4)
    box(ax, 0.055, y4, 0.240, h4,
        "农田口径\nfarmland_eval_mask 内\n回答：农田识别准不准", C_S4, fs=9.4)
    box(ax, 0.320, y4, 0.240, h4,
        "全口径\n全部有效像元\n回答：水体识别准不准", C_S4, fs=9.4)
    box(ax, 0.585, y4, 0.170, h4,
        "指标\nF1 / P / R / 误报率\n小洪水 F1", C_S4, fs=9.4)
    box(ax, 0.778, y4, 0.178, h4,
        "对象级检出\n5 个面积段\n1-15 → >1024 px", C_S4, fs=9.4)
    arrow(ax, 0.297, y4 + h4 / 2, 0.318, y4 + h4 / 2, C_S4)
    arrow(ax, 0.562, y4 + h4 / 2, 0.583, y4 + h4 / 2, C_S4)
    arrow(ax, 0.757, y4 + h4 / 2, 0.776, y4 + h4 / 2, C_S4)
    arrow(ax, 0.70, y4 - 0.006, 0.70, 0.188, C_S4)

    # ---------------- 结果条 ----------------
    box(ax, 0.028, 0.150, 0.944, 0.038,
        "五折结果（20ep）  农田 F1：0.135（消融） → 0.322（原始标签） → 0.352（农田清洗）   |   "
        "误报率 0.229 → 0.090 → 0.031   |   小洪水对象检出 54–67%   |   最优阈值 F1 0.297@0.70",
        "#2C3E50", fs=10.8)
    arrow(ax, 0.5, 0.147, 0.5, 0.132)

    # ---------------- 下一步 ----------------
    y5, h5 = 0.032, 0.092
    ax.text(0.5, y5 + h5 + 0.012, "下一步", ha="center", va="center",
            fontsize=14, fontweight="bold", color=C_NEXT)
    box(ax, 0.030, y5, 0.300, h5,
        "线 A · 干净标签验证（自动进行中）\nSen1Floods11 446 chip 训练 →\n证明 0.35 是标签天花板，非模型不足",
        C_NEXT, fs=9.4)
    box(ax, 0.352, y5, 0.290, h5,
        "线 B · 地面信息（需要你）\n灌溉/晒田记录 + 洪涝通报 +\n100 个斑块人工核验",
        "#6A5A8C", fs=9.4)
    box(ax, 0.664, y5, 0.306, h5,
        "线 C · 异常淹水三分类（核心难点）\n洪水 / 正常灌水 / 鱼塘河湖\n靠 光学+SAR+DEM+水系+持续时间 判别",
        "#4B6A8C", fs=9.4)

    fig.savefig(a.out, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
