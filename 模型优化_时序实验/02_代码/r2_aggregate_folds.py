"""五折汇总：读取 r2_compare_configs 产出的逐折 CSV，聚合为均值±标准差。"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"D:\10329\Videos\2027大创\hubei-flood-temporal-unet-master\hubei-flood-temporal-unet-master\模型优化_时序实验\03_结果\farmland_round2\eval\budget_vs_label")

frames = []
for f in sorted(ROOT.glob("fold*_comparison.csv")):
    frames.append(pd.read_csv(f))
if not frames:
    raise SystemExit("没有逐折结果")
df = pd.concat(frames, ignore_index=True)
print("可用折:", sorted(df.fold.unique()))

agg = df.groupby(["config", "kind"]).agg(
    folds=("fold", "nunique"),
    scenes=("scenes", "sum"),
    f1_mean=("farmland_f1", "mean"), f1_std=("farmland_f1", "std"),
    p_mean=("farmland_precision", "mean"), p_std=("farmland_precision", "std"),
    r_mean=("farmland_recall", "mean"), r_std=("farmland_recall", "std"),
    fpr_mean=("farmland_fpr", "mean"), fpr_std=("farmland_fpr", "std"),
    allf1_mean=("all_f1", "mean"), allf1_std=("all_f1", "std"),
).reset_index()
agg = agg.sort_values("f1_mean", ascending=False)
print("\n=== 五折汇总（农田口径；mean ± std）===")
for r in agg.itertuples():
    print(f"{r.config:34s} 折数{r.folds} 场景{r.scenes:3d} | "
          f"F1 {r.f1_mean:.4f}±{r.f1_std:.4f} | P {r.p_mean:.4f} | R {r.r_mean:.4f} | "
          f"FPR {r.fpr_mean:.5f} | 全口径F1 {r.allf1_mean:.4f}±{r.allf1_std:.4f}")
agg.to_csv(ROOT / "fivefold_summary.csv", index=False, encoding="utf-8-sig")

print("\n=== 逐折明细（农田F1）===")
piv = df.pivot_table(index="config", columns="fold", values="farmland_f1").round(4)
print(piv.to_string())
print(f"\n写出 {ROOT / 'fivefold_summary.csv'}")
