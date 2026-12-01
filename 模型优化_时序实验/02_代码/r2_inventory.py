"""第二轮（农田专属）清洗 - 第 0 步：原始数据测绘清单。

只读 MMFlood 原始 GeoTIFF（s1_raw/mask/hydro/DEM）与第一轮 NPZ，
输出逐景/逐事件清单，确定每景 CRS、范围、像元网格、事件日期与可用模态。
不修改任何输入数据。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

MODALITIES = ["s1_raw", "mask", "hydro", "DEM"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tif_info(path: Path) -> dict:
    info = {"exists": path.exists()}
    if not path.exists():
        return info
    with rasterio.open(path) as ds:
        info.update({
            "crs": str(ds.crs) if ds.crs else None,
            "epsg": ds.crs.to_epsg() if ds.crs else None,
            "width": ds.width, "height": ds.height, "count": ds.count,
            "dtypes": ",".join(sorted({d for d in ds.dtypes})),
            "res_x": float(abs(ds.transform.a)), "res_y": float(abs(ds.transform.e)),
            "bounds": [round(v, 3) for v in ds.bounds],
            "nodata": ds.nodata,
        })
        tags = ds.tags()
        for k in ("acquisition_date", "event_date", "code", "country"):
            if k in tags:
                info[k] = tags[k]
        info["transform"] = list(ds.transform)[:6]
    return info


def scene_row(npz_path: Path, raw_root: Path) -> dict:
    stem = npz_path.stem  # EMSR321-1_EMSR321-1-0
    event, tile = stem.split("_", 1)
    row = {"scene": stem, "event": event, "activation": event.rsplit("-", 1)[0], "tile": tile}
    with np.load(npz_path, allow_pickle=True) as z:
        row["npz_h"], row["npz_w"] = int(z["features"].shape[1]), int(z["features"].shape[2])
        row["npz_channels"] = int(z["features"].shape[0])
        row["npz_keys"] = "|".join(z.files)
        row["npz_positive"] = int((z["label"] > 0).sum())
        row["npz_ignore"] = int((z["ignore"] > 0).sum())
    base = raw_root / event
    s1 = tif_info(base / "s1_raw" / f"{tile}.tif")
    for k, v in s1.items():
        row[f"s1_{k}"] = v
    row["acq_date"] = s1.get("acquisition_date")
    row["evt_date"] = s1.get("event_date")
    row["country"] = s1.get("country")
    for mod in MODALITIES[1:]:
        mi = tif_info(base / mod / f"{tile}.tif")
        row[f"{mod}_exists"] = mi["exists"]
        if mi["exists"]:
            row[f"{mod}_count"] = mi["count"]
            row[f"{mod}_dtype"] = mi["dtypes"]
            row[f"{mod}_same_grid"] = (
                mi["width"] == s1["width"] and mi["height"] == s1["height"] and mi["epsg"] == s1["epsg"])
            with rasterio.open(base / mod / f"{tile}.tif") as ds:
                a = ds.read(1)
                if mod == "mask":
                    row["mask_positive"] = int((a > 0).sum())
                    row["mask_res"] = float(abs(ds.transform.a))
                elif mod == "hydro":
                    row["hydro_positive"] = int((a > 0).sum())
                else:
                    fin = np.isfinite(a)
                    row["dem_valid_frac"] = float(fin.mean())
                    row["dem_min"] = float(np.nanmin(a[fin])) if fin.any() else None
                    row["dem_max"] = float(np.nanmax(a[fin])) if fin.any() else None
        else:
            row[f"{mod}_count"] = 0
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="模型优化_时序实验 目录")
    ap.add_argument("--out", required=True, help="输出目录")
    args = ap.parse_args()
    exp = Path(args.exp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    npz_dir = exp / "01_数据" / "mmflood_temporal_npz"
    raw_root = exp / "01_数据" / "mmflood" / "mmflood"
    files = sorted(npz_dir.glob("*.npz"))
    log(f"NPZ 景数 = {len(files)}；原始根目录 = {raw_root}")
    if not raw_root.exists():
        raise FileNotFoundError(raw_root)

    rows = []
    for i, p in enumerate(files, 1):
        rows.append(scene_row(p, raw_root))
        if i % 20 == 0 or i == len(files):
            log(f"清点 {i}/{len(files)}")
    df = pd.DataFrame(rows).sort_values(["event", "scene"])
    df.to_csv(out / "raw_inventory_scene.csv", index=False, encoding="utf-8-sig")

    missing = df[~df.s1_exists]
    ev = df.groupby(["activation", "event"], as_index=False).agg(
        scenes=("scene", "count"),
        mask_positive=("mask_positive", "sum"),
        npz_positive=("npz_positive", "sum"),
        epsg=("s1_epsg", lambda s: sorted({int(x) for x in s if pd.notna(x)})),
        acq_dates=("acq_date", lambda s: sorted({str(x)[:10] for x in s if pd.notna(x)})),
        evt_dates=("evt_date", lambda s: sorted({str(x)[:10] for x in s if pd.notna(x)})),
        country=("country", lambda s: sorted({str(x) for x in s if pd.notna(x)})))
    ev.to_csv(out / "raw_inventory_event.csv", index=False, encoding="utf-8-sig")

    audit_csv = exp / "03_结果" / "mine_smallflood" / "audit" / "event_label_audit.csv"
    small_events: list[str] = []
    if audit_csv.exists():
        aud = pd.read_csv(audit_csv)
        small_events = sorted(aud.loc[aud.small_flood_lt1pct.astype(bool), "event"].tolist())

    summary = {
        "n_scenes": int(len(df)),
        "n_events": int(df.event.nunique()),
        "n_activations": int(df.activation.nunique()),
        "missing_s1": missing.scene.tolist(),
        "epsg_counts": Counter(df.s1_epsg.dropna().astype(int).tolist()).most_common(),
        "acq_date_missing": int(df.acq_date.isna().sum()),
        "mask_missing": int((~df.mask_exists).sum()),
        "hydro_missing": int((~df.hydro_exists).sum()),
        "dem_missing": int((~df.DEM_exists).sum()),
        "same_grid_issues": int((~df.mask_same_grid.fillna(False)).sum()) if "mask_same_grid" in df else 0,
        "res_m_counts": Counter(df.s1_res_x.round(2).tolist()).most_common(),
        "npz_shape_vs_tif_mismatch": int(((df.npz_h != df.s1_height) | (df.npz_w != df.s1_width)).sum()),
        "small_flood_events": small_events,
        "priority_events": ["EMSR321-1", "EMSR496-0", "EMSR268-0", "EMSR166-0", "EMSR468-1", "EMSR287-3"],
        "note": "清单只描述数据可用性；NA 表示原始包未提供该模态（hydro 允许缺失）。",
    }
    (out / "raw_inventory_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps({k: v for k, v in summary.items() if k not in ("small_flood_events",)}, ensure_ascii=False))

    # 优先 6 景的子集清单，便于先跑代表事件。
    prio = summary["priority_events"]
    sub = df[df.event.isin(prio + small_events)]
    sub.to_csv(out / "raw_inventory_focus.csv", index=False, encoding="utf-8-sig")
    log(f"focus 景数 = {len(sub)}（6 代表 + 13 小洪水并集）")
    print(sub.groupby("event").agg(scenes=("scene", "count"), epsg=("s1_epsg", "first"),
                                   w=("s1_width", "first"), h=("s1_height", "first"),
                                   res=("s1_res_x", "first"),
                                   acq=("acq_date", "first"), evt=("evt_date", "first")).to_string())


if __name__ == "__main__":
    main()
