"""逐事件"物理可识别性"体检：每个事件的标签正类里，有多少像元在 SAR 上真的像水。

用途：回答"哪些小洪水事件是模型本来就应该能认出来的，哪些是标签问题"。
输出 event_physics.csv：事件、景数、正类像元、SAR 一致像元、一致比例、洪水占比、是否小洪水。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

WATER_VV = -15.0
WATER_VH = -22.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="mmflood_temporal_farmland_npz")
    a = ap.parse_args()

    exp = Path(a.exp)
    ds = exp / "01_数据" / a.dataset
    rows = {}
    for p in sorted(ds.glob("*.npz")):
        with np.load(p, allow_pickle=True) as z:
            lab = np.asarray(z["label_water_all"]).astype(np.int8)
            ign = np.asarray(z["ignore_water_all"]).astype(bool)
            f = np.asarray(z["features"]).astype(np.float32)
            event = str(z["event"]) if "event" in z else p.stem.split("_")[0]
        vv, vh = f[0], f[1]
        valid = ~ign
        pos = (lab == 1) & valid
        sar = pos & (vv < WATER_VV) & (vh < WATER_VH)
        r = rows.setdefault(event, dict(event=event, scenes=0, valid=0, pos=0, sar=0))
        r["scenes"] += 1
        r["valid"] += int(valid.sum())
        r["pos"] += int(pos.sum())
        r["sar"] += int(sar.sum())

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = []
    for r in rows.values():
        frac = r["pos"] / max(r["valid"], 1)
        recs.append(dict(
            event=r["event"], scenes=r["scenes"], valid_px=r["valid"], pos_px=r["pos"],
            sar_consistent_px=r["sar"],
            sar_ratio=round(r["sar"] / r["pos"], 4) if r["pos"] else 0.0,
            flood_frac=round(frac, 6),
            small_flood="是" if frac < 0.01 else "否",
        ))
    recs.sort(key=lambda x: x["flood_frac"])
    with (out).open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    small = [r for r in recs if r["small_flood"] == "是"]
    print(f"事件 {len(recs)} 个，其中小洪水 {len(small)} 个")
    print(f"{'event':16s} {'正类px':>9s} {'SAR一致px':>10s} {'一致率':>7s} {'洪水占比':>9s}")
    for r in recs:
        if r["small_flood"] == "是" or r["pos_px"] == 0:
            print(f"{r['event']:16s} {r['pos_px']:9d} {r['sar_consistent_px']:10d} "
                  f"{r['sar_ratio']:7.2f} {r['flood_frac']*100:8.3f}%")
    print("写出:", out)


if __name__ == "__main__":
    main()
