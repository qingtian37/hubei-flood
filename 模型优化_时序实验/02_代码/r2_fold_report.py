"""五折报表面板：给定一批配置的预测目录，输出逐折指标、折间均值±标准差、以及合并口径。

与 r2_metric_align 的区别：这里同时给"逐折平均"和"全部合并"两种汇总，
前者反映跨事件（折）稳定性，后者反映总体像元水平；两者都要报，避免只挑一个。

用法：
  python r2_fold_report.py --exp <实验根> --maps-sub full_train/maps \
      --configs F0_raw_focal,F1_farmland_focal --out <输出目录>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from r2_metric_align import evaluate, load_events  # noqa: E402

KEYS = ["macro_f1@0.60", "pooled_f1@0.60", "pooled_precision@0.60", "pooled_recall@0.60",
        "pooled_fpr@0.60", "LOEO_macro", "LOEO_global", "f1@fpr0.25%", "f1@fpr0.50%",
        "strata:<1%", "strata:1-3%", "strata:3-10%", "strata:>10%"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--maps-sub", default="full_train/maps")
    ap.add_argument("--configs", required=True)
    ap.add_argument("--dataset", default="mmflood_temporal_farmland_npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    exp = Path(a.exp)
    ds_dir = exp / "01_数据" / a.dataset
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    per_fold_rows, pooled_rows = [], []
    for cfg in [c.strip() for c in a.configs.split(",") if c.strip()]:
        mp = exp / "03_结果" / "farmland_round2" / a.maps_sub / cfg
        if not mp.exists():
            print("缺目录，跳过:", mp)
            continue
        for scope in ("all", "farmland"):
            ev, ev_fold = load_events(mp, ds_dir, scope)
            full = evaluate(ev, f"{cfg}|{scope}")
            pooled_rows.append({k: v for k, v in full.items() if k != "per_event"})

            folds = sorted({str(v) for v in ev_fold.values()})
            for f in folds:
                sub = {e: h for e, h in ev.items() if str(ev_fold[e]) == f}
                if not sub:
                    continue
                r = evaluate(sub, f"{cfg}|{scope}|fold{f}")
                row = {"config": cfg, "scope": scope, "fold": f, "n_events": r["n_events"]}
                row.update({k: r[k] for k in KEYS})
                per_fold_rows.append(row)

    pf = pd.DataFrame(per_fold_rows)
    pl = pd.DataFrame(pooled_rows)
    pf.to_csv(out / "per_fold_metrics.csv", index=False, encoding="utf-8-sig")
    pl.to_csv(out / "pooled_metrics.csv", index=False, encoding="utf-8-sig")

    if not pf.empty:
        agg = pf.groupby(["config", "scope"]).agg(
            folds=("fold", "nunique"),
            f1_mean=("pooled_f1@0.60", "mean"), f1_std=("pooled_f1@0.60", "std"),
            loeo_mean=("LOEO_global", "mean"), loeo_std=("LOEO_global", "std"),
            mac_mean=("macro_f1@0.60", "mean"),
            p_mean=("pooled_precision@0.60", "mean"), r_mean=("pooled_recall@0.60", "mean"),
            fpr_mean=("pooled_fpr@0.60", "mean"),
            fpr25_mean=("f1@fpr0.25%", "mean"),
            small_mean=("strata:<1%", "mean"), small_std=("strata:<1%", "std"),
        ).reset_index().sort_values(["scope", "f1_mean"], ascending=[True, False])
        agg.to_csv(out / "fold_summary.csv", index=False, encoding="utf-8-sig")
        print("\n=== 逐折均值（mean±std，阈值 0.60）===")
        for r in agg.itertuples():
            print(f"{r.scope:9s} {r.config:24s} 折{r.folds} "
                  f"F1 {r.f1_mean:.4f}±{r.f1_std:.4f} LOEO {r.loeo_mean:.4f}±{r.loeo_std:.4f} "
                  f"P {r.p_mean:.4f} R {r.r_mean:.4f} FPR {r.fpr_mean:.4f} "
                  f"小洪水 {r.small_mean:.4f}")

    print("\n=== 全部事件合并（pooled）===")
    for _, r in pl.iterrows():
        print(f"{r['label']:34s} F1 {r['pooled_f1@0.60']:.4f} "
              f"LOEO {r['LOEO_global']:.4f} fpr25 {r['f1@fpr0.25%']:.4f} "
              f"<1% {r['strata:<1%']:.4f}")
    (out / "report.json").write_text(json.dumps({
        "per_fold": per_fold_rows, "pooled": pooled_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n写出:", out)


if __name__ == "__main__":
    main()
