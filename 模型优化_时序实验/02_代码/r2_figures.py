"""根据消融评价结果生成报告插图（条形对比、面积段检出率、误报率、类别构成）。"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_CACHE = None


def repo_root() -> Path:
    global ROOT_CACHE
    if ROOT_CACHE is not None:
        return ROOT_CACHE
    env = os.environ.get("FARMLAND_ROOT")
    if env:
        ROOT_CACHE = Path(env)
        return ROOT_CACHE
    marker = Path("模型优化_时序实验") / "01_数据" / "mmflood_temporal_farmland_npz"
    for p in Path(__file__).resolve().parents:
        if (p / "最有效方案_冻结BN微调").exists() and (p / marker).exists():
            ROOT_CACHE = p
            return p
    raise RuntimeError("无法定位仓库根目录，请设置环境变量 FARMLAND_ROOT")


LABELS = {
    "A0_raw_baseline": "A0 原始基线",
    "B1_farmland_clean": "B1 农田清洗",
    "B2_farmland_clean_small_sample": "B2 农田清洗+小洪水采样",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    exp = repo_root() / "模型优化_时序实验"
    out = exp / "03_结果" / "farmland_round2"
    ev = out / "eval" / args.tag
    fig_dir = out / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(ev / "summary.csv")
    s["label"] = s.experiment.map(lambda x: LABELS.get(x, x))

    # 图 1：主指标对比
    metrics = [("global_f1", "农田口径 总体F1"), ("small_f1", "农田口径 小洪水F1"),
               ("global_precision", "农田口径 精确率"), ("global_recall", "农田口径 召回率"),
               ("all_global_f1", "全口径 总体F1"), ("all_small_f1", "全口径 小洪水F1")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = s[key].values
        bars = ax.bar(s.label, vals, color=["#888", "#2b7bba", "#d1495b"][:len(s)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=18, labelsize=8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("三配置五折消融：农田口径与全口径主指标")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_main_metrics.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 图 2：面积段对象级检出率
    sz = pd.read_csv(ev / "object_size_metrics.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name, g in sz.groupby("experiment"):
        ax.plot(g.area_bin, g.detection_strict, marker="o", label=LABELS.get(name, name))
    ax.set_xlabel("斑块面积 / 像元")
    ax.set_ylabel("严格命中率")
    ax.set_title("按面积分段的斑块对象级检出率（农田口径）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_object_size_detection.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 图 3：误报率与逐折稳定性
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].bar(s.label, s.fp_rate_per_km2, color=["#888", "#2b7bba", "#d1495b"][:len(s)])
    axes[0].set_title("单位面积误报（像元/km²，农田口径）", fontsize=10)
    axes[0].tick_params(axis="x", rotation=18, labelsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    pf = pd.read_csv(ev / "per_fold.csv")
    for name, g in pf.groupby("experiment"):
        axes[1].plot(g.fold, g.f1, marker="o", label=LABELS.get(name, name))
    axes[1].set_xlabel("折")
    axes[1].set_ylabel("F1")
    axes[1].set_title("逐折总体 F1（农田口径）", fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_fpr_and_folds.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 图 4：第二轮类别构成（逐事件）
    evt = pd.read_csv(out / "tables" / "event_review_summary.csv")
    evt["train"] = evt.px_confirmed + evt.px_suspected
    evt = evt.sort_values("px_original", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    left = np.zeros(len(evt))
    for col, lab, color in (("train", "农田洪水（1+2）", "#d1495b"),
                            ("px_outside", "农田外水体", "#2b7bba"),
                            ("px_unevaluable", "不可评价", "#999999"),
                            ("px_demoted", "降级背景", "#f0a30a")):
        ax.barh(evt.event, evt[col], left=left, label=lab, color=color)
        left = left + evt[col].values
    ax.set_xlabel("像元数")
    ax.set_title("第二轮判读后的标签构成（按事件）")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_class_composition.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"图件已写入 {fig_dir}")


if __name__ == "__main__":
    main()
