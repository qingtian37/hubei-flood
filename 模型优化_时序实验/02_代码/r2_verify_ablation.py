# -*- coding: utf-8 -*-
"""汇总"交错初始化"之后的三组 fold0 对照，并与旧 regime 基线并列，出表 + 出图。

用法:
  python r2_verify_ablation.py --exp <模型优化_时序实验> --out <结果目录>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 配置 -> (对齐指标 csv 相对路径, 显示名, 通道数, 轮数, 初始化)
SPECS = [
    ("eval/fold0_cmp/aligned_metrics.csv", "F0_raw_focal", "原始标签", 8, 20, "旧init"),
    ("eval/fold0_cmp/aligned_metrics.csv", "F1_farmland_focal", "农田清洗", 8, 20, "旧init"),
    ("eval/fold0_cmp/aligned_metrics.csv", "new_tile_f1_e12", "农田清洗", 8, 12, "新init"),
    ("eval/fold0_cmp/aligned_metrics.csv", "new_tile_12ch", "农田清洗+差分", 12, 12, "新init"),
    ("eval/fold0_cmp/aligned_metrics.csv", "new_tile_prior10", "农田清洗+先验", 10, 12, "新init"),
]

COLS = ["pooled_f1@0.60", "pooled_precision@0.60", "pooled_recall@0.60",
        "pooled_fpr@0.60", "LOEO_global", "f1@fpr0.25%", "strata:<1%", "strata:3-10%"]


def collect(exp: Path) -> pd.DataFrame:
    rows = []
    for rel, key, disp, ch, ep, init in SPECS:
        f = exp / "03_结果" / "farmland_round2" / rel
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            if str(r["label"]) != f"{key}|all":
                continue
            row = {"配置": disp, "通道": ch, "轮数": ep, "初始化": init}
            for c in COLS:
                v = r.get(c, np.nan)
                row[c] = None if pd.isna(v) else round(float(v), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, out_png: Path):
    metrics = [("pooled_f1@0.60", "全水体 F1"), ("LOEO_global", "LOEO F1"),
               ("strata:<1%", "小洪水 F1(<1%)"), ("pooled_fpr@0.60", "误报率")]
    fig, axes = plt.subplots(1, 4, figsize=(19, 6.0))
    labels = [f"{r.配置}\n{r.通道}ch · {r.轮数}ep · {r.初始化}" for r in df.itertuples()]
    colors = ["#9E9E9E", "#4C78A8", "#E45756", "#54A24B", "#72B7B2"][:len(df)]
    for ax, (col, title) in zip(axes, metrics):
        vals = [0.0 if v is None or pd.isna(v) else float(v) for v in df[col]]
        bars = ax.bar(range(len(vals)), vals, color=colors)
        ax.set_title(title, fontsize=13)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8.5, rotation=40, ha="right")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center",
                    va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle("fold0 同口径对照：初始化修正后重测（同一套 18 景 / 3 事件）", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    exp, out = Path(a.exp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = collect(exp)
    if df.empty:
        raise SystemExit("没有可汇总的对齐指标")
    df.to_csv(out / "fold0_verify_summary.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    plot(df, out / "fig_fold0_verify.png")
    (out / "fold0_verify_summary.json").write_text(
        json.dumps(df.to_dict("records"), ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n写出:", out / "fold0_verify_summary.csv", "|", out / "fig_fold0_verify.png")


if __name__ == "__main__":
    main()
