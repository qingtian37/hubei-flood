"""SAR 斑点滤波后重建"异常新水"对象，去掉单像素噪声，看真实的小洪水斑块。

斑点滤波：5x5 中值滤波（VV/VH）→ 水体阈值 → 去除 <8 像元的连通斑块。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from skimage.measure import label as cc_label, regionprops

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--min-px", type=int, default=8)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    src = exp / "01_数据" / "mmflood_temporal_flood_npz"

    bins = [(8, 15, "8-15"), (16, 63, "16-63"), (64, 255, "64-255"),
            (256, 1024, "256-1024"), (1025, 10**9, ">1024")]
    aud = pd.read_csv(exp / "03_结果" / "mine_smallflood" / "audit" / "event_label_audit.csv")
    small = set(aud.loc[aud.small_flood_lt1pct.astype(bool), "event"])

    obj_rows, scene_rows = [], []
    for p in sorted(src.glob("*.npz")):
        with np.load(p, allow_pickle=True) as z:
            f = z["features"].astype(np.float32)
            ign = z["ignore"] > 0
        vv_e = median_filter(f[0], size=5)
        vh_e = median_filter(f[1], size=5)
        vv_pre = median_filter(np.minimum(f[2], f[4]), size=5)
        vv_post = median_filter(f[6], size=5)
        nodata = (~np.isfinite(f)).any(0) | (f <= -35).any(0)
        water_event = (vv_e < -15) & (vh_e < -22) & ~nodata
        water_pre = (vv_pre < -15) & ~nodata
        permanent = water_event & water_pre & (vv_post < -15) & ~nodata
        drop = vv_pre - vv_e
        abnormal = (water_event & ~water_pre & (drop >= 2.0)) & ~ign
        # 去掉小噪点
        cc = cc_label(abnormal, connectivity=2)
        keep = np.zeros_like(abnormal)
        for r in regionprops(cc):
            if r.area >= args.min_px:
                keep[r.coords[:, 0], r.coords[:, 1]] = True
        abnormal = keep
        n_obj = 0
        cc2 = cc_label(abnormal, connectivity=2)
        for r in regionprops(cc2):
            obj_rows.append({"scene": p.stem, "event": p.stem.split("_")[0],
                             "area_px": int(r.area),
                             "size_bin": next(b[2] for b in bins if b[0] <= r.area <= b[1])})
        scene_rows.append({"scene": p.stem, "event": p.stem.split("_")[0],
                           "abnormal_px": int(abnormal.sum()),
                           "n_objects": int(cc2.max()),
                           "permanent_px": int(permanent.sum())})

    obj = pd.DataFrame(obj_rows)
    sc = pd.DataFrame(scene_rows)
    print(f"=== 斑点滤波后异常新水（去除 <{args.min_px} 像元噪点）===")
    print(f"合计斑块 {len(obj)} 个、{int(obj.area_px.sum()):,} 像元（滤波前 168,550 个 / 858,354 像元）")
    g = obj.groupby("size_bin").agg(n=("area_px", "count"), px=("area_px", "sum"))
    print(g.to_string())
    print("\n=== 13 个小洪水事件的斑块 ===")
    ss = obj[obj.event.isin(small)]
    print(f"小洪水事件斑块 {len(ss)} 个、{int(ss.area_px.sum()):,} 像元")
    print(ss.groupby("event").agg(n=("area_px", "count"), px=("area_px", "sum"),
                                  min_px=("area_px", "min"),
                                  median_px=("area_px", "median")).to_string())
    obj.to_csv(work / "tables" / "abnormal_flood_objects_filtered.csv", index=False,
               encoding="utf-8-sig")
    sc.to_csv(work / "tables" / "abnormal_flood_scenes_filtered.csv", index=False,
              encoding="utf-8-sig")
    print("\n写出 abnormal_flood_objects_filtered.csv / abnormal_flood_scenes_filtered.csv")


if __name__ == "__main__":
    main()
