"""异常淹没（SAR 新水）的对象级统计 + 光学交叉验证。

回答两个问题：
  1) "小洪水能识别吗"——把 SAR 异常新水按连通斑块分档统计，看小斑块有多少、在哪；
  2) SAR 规则与光学是否一致——在 13 个光学景上，用"光学新增水体"验证 SAR 异常新水。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label as ndi_label
from skimage.measure import label as cc_label, regionprops

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    src = exp / "01_数据" / "mmflood_temporal_flood_npz"
    opt_dir = work / "optical"

    bins = [(1, 15, "1-15"), (16, 63, "16-63"), (64, 255, "64-255"),
            (256, 1024, "256-1024"), (1025, 10**9, ">1024")]
    obj_rows, scene_rows, opt_rows = [], [], []
    for p in sorted(src.glob("*.npz")):
        with np.load(p, allow_pickle=True) as z:
            ab = z["label_abnormal_flood"] > 0
            we = z["water_event"] > 0
            perm = z["permanent_water"] > 0
        cc = cc_label(ab, connectivity=2)
        for r in regionprops(cc):
            obj_rows.append({"scene": p.stem, "event": p.stem.split("_")[0],
                             "area_px": int(r.area),
                             "size_bin": next(b[2] for b in bins if b[0] <= r.area <= b[1])})
        scene_rows.append({"scene": p.stem, "event": p.stem.split("_")[0],
                           "abnormal_px": int(ab.sum()), "water_event_px": int(we.sum()),
                           "permanent_px": int(perm.sum()), "n_objects": int(cc.max())})
        # 光学验证
        op = opt_dir / f"{p.stem}.npz"
        if op.exists():
            with np.load(op, allow_pickle=True) as zo:
                if "post_ndwi" in zo.files and "pre_ndwi" in zo.files:
                    post = zo["post_ndwi"].astype(np.float32)
                    pre = zo["pre_ndwi"].astype(np.float32)
                    bad = ((zo["post_bad"] > 0) | (zo["pre_bad"] > 0)) \
                        if "post_bad" in zo.files else np.zeros(post.shape, bool)
                    opt_new = ((post - pre) >= 0.12) & ~bad
                    opt_water = (post >= 0.05) & ~bad
                    usable = ~bad
                    sar_ab = ab & usable
                    n_sar = int(sar_ab.sum())
                    n_opt_new = int((opt_new & usable).sum())
                    n_agree = int((sar_ab & (opt_new | opt_water)).sum())
                    opt_rows.append({
                        "scene": p.stem, "event": p.stem.split("_")[0],
                        "sar_abnormal_px": n_sar,
                        "sar_confirmed_by_optical_px": n_agree,
                        "sar_precision_vs_optical": n_agree / max(n_sar, 1),
                        "optical_new_water_px": n_opt_new,
                        "optical_new_found_by_sar_px": int((sar_ab & opt_new).sum()),
                        "optical_recall_by_sar": int((sar_ab & opt_new).sum()) / max(n_opt_new, 1),
                    })

    obj = pd.DataFrame(obj_rows)
    sc = pd.DataFrame(scene_rows)
    opt = pd.DataFrame(opt_rows)
    print("=== 异常新水连通斑块：面积分档（对象级）===")
    g = obj.groupby("size_bin").agg(n=("area_px", "count"), px=("area_px", "sum"))
    g["px_pct"] = 100 * g.px / max(g.px.sum(), 1)
    print(g.to_string())
    print(f"\n合计斑块 {len(obj)} 个、{int(obj.area_px.sum()):,} 像元；"
          f"其中 <1024 像元的小斑块 {int((obj.area_px <= 1024).sum())} 个"
          f"（{100*(obj.area_px <= 1024).sum()/max(len(obj),1):.1f}%），"
          f"<64 像元 {int((obj.area_px < 64).sum())} 个")
    print("\n=== 13 个小洪水事件里的异常新水对象 ===")
    aud = pd.read_csv(exp / "03_结果" / "mine_smallflood" / "audit" / "event_label_audit.csv")
    small = set(aud.loc[aud.small_flood_lt1pct.astype(bool), "event"])
    ss = obj[obj.event.isin(small)]
    print(f"小洪水事件斑块 {len(ss)} 个、{int(ss.area_px.sum()):,} 像元，"
          f"其中 <1024 像元的 {int((ss.area_px <= 1024).sum())} 个")
    print(ss.groupby("event").agg(n=("area_px", "count"), px=("area_px", "sum"),
                                  min_px=("area_px", "min"), median_px=("area_px", "median")).to_string())
    print("\n=== SAR 异常新水 vs 光学新增水体（13 个光学景）===")
    print(opt.to_string(index=False))
    if len(opt):
        print(f"\n汇总：SAR 异常新水被光学确认的精度 = "
              f"{opt.sar_confirmed_by_optical_px.sum()/max(opt.sar_abnormal_px.sum(),1):.3f}；"
              f"光学新增水体被 SAR 找回的召回 = "
              f"{opt.optical_new_found_by_sar_px.sum()/max(opt.optical_new_water_px.sum(),1):.3f}")

    obj.to_csv(work / "tables" / "abnormal_flood_objects.csv", index=False, encoding="utf-8-sig")
    opt.to_csv(work / "tables" / "abnormal_flood_optical_check.csv", index=False, encoding="utf-8-sig")
    print("\n写出 tables/abnormal_flood_objects.csv, abnormal_flood_optical_check.csv")


if __name__ == "__main__":
    main()
