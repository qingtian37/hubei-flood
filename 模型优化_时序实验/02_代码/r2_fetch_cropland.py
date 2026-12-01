"""第二轮清洗 - 全量 84 景农田掩膜（ESA WorldCover 2021 v200, 类别 40=Cropland）。

输出与 S1 完全同网格的 uint8 类别图，缓存到 work/cropland/<scene>.npz。
Dynamic World 需 Google Earth Engine 鉴权，本环境不可达；WorldCover 为同源
Sentinel-2 10 m 产品，用作农田掩膜并在报告中标注替代关系。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_cog import read_bbox  # noqa: E402

WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def wc_tiles_for(bbox):
    tiles = set()
    for lon in (bbox[0], bbox[2], (bbox[0] + bbox[2]) / 2):
        for lat in (bbox[1], bbox[3], (bbox[1] + bbox[3]) / 2):
            lon0 = int(np.floor(lon / 3.0) * 3)
            lat0 = int(np.floor(lat / 3.0) * 3)
            tiles.add(f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}"
                      f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}")
    return sorted(tiles)


def grid_bounds(tf, w, h):
    left, top = tf.c, tf.f
    return left, min(top, top + tf.e * h), left + tf.a * w, max(top, top + tf.e * h)


def fetch(scene_row, exp: Path, out: Path) -> dict:
    event, tile = scene_row.event, scene_row.tile
    tif = exp / "01_数据" / "mmflood" / "mmflood" / event / "s1_raw" / f"{tile}.tif"
    with rasterio.open(tif) as ds:
        prof, bounds = ds.profile, ds.bounds
    w, h, crs, tf = prof["width"], prof["height"], prof["crs"], prof["transform"]
    bbox = [bounds.left, bounds.bottom, bounds.right, bounds.top]
    acc = np.full((h, w), 255, np.uint8)
    got = []
    for t in wc_tiles_for(bbox):
        url = WC_URL.format(tile=t)
        try:
            arr, win_tf, info, st = read_bbox(url, crs, bbox, decim=1.0)
        except Exception as e:
            return {"scene": scene_row.scene, "status": "error",
                    "error": f"{type(e).__name__}: {e}", "tile": t}
        dst = np.full((h, w), 255, np.float32)
        reproject(source=arr.astype(np.float32), destination=dst,
                  src_transform=win_tf, src_crs=info.crs,
                  src_nodata=info.nodata if info.nodata is not None else 255,
                  dst_transform=tf, dst_crs=crs, dst_nodata=255,
                  resampling=Resampling.nearest, num_threads=1)
        cls = np.nan_to_num(dst, nan=255.0).astype(np.int16)
        m = (cls >= 0) & (cls <= 100) & (cls != 255)
        acc[m] = cls[m].astype(np.uint8)
        got.append(t)
    p = out / f"{scene_row.scene}.npz"
    np.savez_compressed(p, wc=acc)
    return {"scene": scene_row.scene, "event": event, "status": "ok", "tiles": got,
            "valid_frac": float((acc != 255).mean()),
            "crop_frac": float((acc == 40).mean()),
            "crop_frac_on_land": float((acc == 40).sum() / max((acc != 255).sum(), 1)),
            "bytes": p.stat().st_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="inventory 所在工作目录（默认脚本同级 work）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    exp, out = Path(args.exp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.work) if args.work else (Path(__file__).resolve().parent.parent / "work")
    df = pd.read_csv(base / "inventory" / "raw_inventory_scene.csv")
    todo = list(df.itertuples())
    if args.resume:
        todo = [r for r in todo if not (out / f"{r.scene}.npz").exists()]
    log(f"农田掩膜待处理 {len(todo)} 景")
    rows = []
    meta = out / "cropland_meta.jsonl"
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(lambda t: fetch(t, exp, out), todo):
            rows.append(r)
            if r.get("status") == "ok":
                log(f"{r['scene']} ok crop_on_land={r['crop_frac_on_land']:.2f} "
                    f"valid={r['valid_frac']:.2f}")
            else:
                log(f"{r.get('scene')} {r.get('status')} {r.get('error','')}")
            with meta.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(1 for r in rows if r.get("status") == "ok")
    log(f"完成 ok={ok}/{len(rows)}")


if __name__ == "__main__":
    main()
