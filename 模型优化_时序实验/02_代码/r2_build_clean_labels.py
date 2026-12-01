"""重建可信洪水标签：把"异常淹没"从 CEMS 噪声里分离出来。

核心思路（对应问题诊断结论）：
  * 正类 = 事件期 SAR 新出现的水体 = (事件期 VV<-15 且 VH<-22) 且 (灾前不水) 且 (相对灾前变暗≥2dB)
    —— 即"异常新水"，而不是 CEMS 的"受影响区域"。
  * 永久水体（事件/灾前/灾后都水）→ 忽略（不是异常淹没）。
  * 有光学时，另给一个"双确认"版本：SAR 新水 ∩ 光学新水（灾后 NDWI 上升或为水）。
输出到 01_数据/mmflood_temporal_flood_npz（新目录，不覆盖任何既有数据），每景新增：
  label_abnormal_flood（SAR 新水）、ignore_abnormal_flood、
  label_abnormal_flood_dual（SAR+光学双确认，仅光学景有效）、
  water_event / water_pre / permanent_water 等诊断掩膜。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

VV = {"event": 0, "vh_event": 1, "pre_recent": 2, "pre_month": 4, "post": 6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    src = exp / "01_数据" / "mmflood_temporal_clean_mine_npz"
    dst = exp / "01_数据" / "mmflood_temporal_flood_npz"
    dst.mkdir(parents=True, exist_ok=True)
    opt_dir = work / "optical"

    rows = []
    for p in sorted(src.glob("*.npz")):
        with np.load(p, allow_pickle=True) as z:
            f = z["features"].astype(np.float32)
            ign = z["ignore"] > 0
            lab = z["label"]
            lab_clean = z["label_clean"]
            ign_clean = z["ignore_clean"]
            clean_action = z["clean_action"]
        vv_e, vh_e = f[VV["event"]], f[VV["vh_event"]]
        vv_pre = np.minimum(f[VV["pre_recent"]], f[VV["pre_month"]])
        vv_post = f[VV["post"]]
        nodata = (~np.isfinite(f)).any(0) | (f <= -35).any(0)

        water_event = (vv_e < -15) & (vh_e < -22) & ~nodata
        water_pre = (vv_pre < -15) & ~nodata
        permanent = water_event & water_pre & (vv_post < -15) & ~nodata
        drop = vv_pre - vv_e                       # 正值 = 事件期更暗
        new_water = water_event & ~water_pre & ~nodata
        abnormal = new_water & (drop >= 2.0)

        ignore = nodata | ign | permanent

        # 光学双确认（仅光学景）
        opt_p = opt_dir / f"{p.stem}.npz"
        dual = np.zeros_like(abnormal)
        has_opt = False
        if opt_p.exists():
            with np.load(opt_p, allow_pickle=True) as zo:
                if "post_ndwi" in zo.files and "pre_ndwi" in zo.files:
                    has_opt = True
                    post = zo["post_ndwi"].astype(np.float32)
                    pre = zo["pre_ndwi"].astype(np.float32)
                    bad = ((zo["post_bad"] > 0) | (zo["pre_bad"] > 0)) \
                        if "post_bad" in zo.files else np.zeros(post.shape, bool)
                    opt_water = (post >= 0.05) & ~bad
                    opt_new = ((post - pre) >= 0.12) & ~bad
                    dual = abnormal & (opt_water | opt_new)
                    # 光学可用但被云遮挡的异常像素 → 忽略
                    ignore = ignore | (abnormal & bad)

        # 统计
        px_event_water = int(water_event.sum())
        px_abnormal = int(abnormal.sum())
        px_dual = int(dual.sum())
        rows.append({
            "scene": p.stem, "event": p.stem.split("_")[0],
            "water_event_px": px_event_water,
            "abnormal_flood_px": px_abnormal,
            "abnormal_dual_px": px_dual,
            "permanent_px": int(permanent.sum()),
            "has_optical": int(has_opt),
        })
        np.savez_compressed(
            dst / p.name,
            features=f, label=lab, ignore=ign,
            label_clean=lab_clean, ignore_clean=ign_clean,
            clean_action=clean_action,
            label_abnormal_flood=abnormal.astype(np.uint8),
            ignore_abnormal_flood=ignore.astype(np.uint8),
            label_abnormal_flood_dual=dual.astype(np.uint8),
            water_event=water_event.astype(np.uint8),
            water_pre=water_pre.astype(np.uint8),
            permanent_water=permanent.astype(np.uint8),
        )
    df = pd.DataFrame(rows).sort_values("scene")
    df.to_csv(work / "tables" / "abnormal_flood_label_stats.csv", index=False,
              encoding="utf-8-sig")
    print("=== 异常淹没标签统计（全 84 景）===")
    print(f"事件期水体  合计 {df.water_event_px.sum():,} 像元")
    print(f"SAR 异常新水 合计 {df.abnormal_flood_px.sum():,} 像元（占事件期水体 "
          f"{100*df.abnormal_flood_px.sum()/max(df.water_event_px.sum(),1):.1f}%）")
    print(f"SAR+光学双确认 合计 {df.abnormal_dual_px.sum():,} 像元（"
          f"{df.has_optical.sum()} 个光学景）")
    print(f"永久水体  合计 {df.permanent_px.sum():,} 像元")
    print("\n逐景（正类>0 的）:")
    pos = df[df.abnormal_flood_px > 0]
    print(pos.to_string(index=False))


if __name__ == "__main__":
    main()
