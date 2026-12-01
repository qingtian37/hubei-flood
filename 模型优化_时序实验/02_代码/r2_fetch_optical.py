"""第二轮清洗 - 获取 Sentinel-2 光学证据与农田掩膜，统一到 S1 像元网格。

数据源（可复现、免鉴权）：
  * Sentinel-2 L2A：AWS Open Data `sentinel-cogs` / `e84-earth-search-sentinel-data`
    （与 Copernicus Browser 同一 L2A 产品），经 Earth Search STAC 检索，
    以 AOI 内 SCL 云/阴影比例挑选低云灾前、灾后影像。
  * 农田掩膜：ESA WorldCover 2021 v200 (10 m) 类别 40 = Cropland。
    Dynamic World 需 Google Earth Engine 鉴权，本环境不可达，故以 WorldCover 替代，
    并在核验表与报告中明确标注该替代及其影响。

每景缓存一个 npz（S1 原始像元网格），供标签复核使用；重复运行会跳过已完成的景。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("GDAL_PAM_ENABLED", "NO")

import warnings
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

warnings.filterwarnings("ignore", message="Dataset has no geotransform.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_cog import read_bbox  # noqa: E402

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTIONS = ["sentinel-2-c1-l2a", "sentinel-2-l2a"]
BANDS = ["blue", "green", "red", "nir", "swir16"]
WC_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
SCL_BAD = [1, 3, 8, 9, 10, 11]
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def retry(fn, n=3, delay=1.5):
    last = None
    for i in range(n):
        try:
            return fn()
        except Exception as e:  # 网络抖动
            last = e
            time.sleep(delay * (i + 1))
    raise last


def stac_search(bbox, dt0, dt1, cloud_lt=80, limit=50):
    body = {"bbox": list(bbox), "datetime": f"{dt0}T00:00:00Z/{dt1}T23:59:59Z",
            "collections": COLLECTIONS, "limit": limit,
            "query": {"eo:cloud_cover": {"lt": cloud_lt}}}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "Mozilla/5.0"})

    def go():
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r).get("features", [])
    return retry(go)


def dedupe(feats):
    best = {}
    for f in feats:
        key = f["properties"]["datetime"][:19]
        cur = best.get(key)
        if cur is None or (f.get("collection") == "sentinel-2-c1-l2a"
                           and cur.get("collection") != "sentinel-2-c1-l2a"):
            best[key] = f
    return sorted(best.values(), key=lambda f: f["properties"]["datetime"])


def to_grid(url, crs, transform, w, h, resampling=Resampling.bilinear, scale=1.0,
            fill=np.nan):
    """读 COG 的 AOI 窗口并重投影到目标网格（bbox 与 dst_transform 均用目标 CRS）。"""
    bbox = list(_grid_bounds(transform, w, h))

    def go():
        return read_bbox(url, crs, bbox, decim=1.0)
    arr, win_tf, info, st = retry(go)
    dst = np.full((h, w), fill, np.float32)
    reproject(source=arr.astype(np.float32), destination=dst,
              src_transform=win_tf, src_crs=info.crs,
              src_nodata=info.nodata if info.nodata is not None else 0,
              dst_transform=transform, dst_crs=crs, dst_nodata=fill,
              resampling=resampling, num_threads=1)
    if scale != 1.0:
        dst = dst / scale
    return dst


def _grid_bounds(transform, w, h):
    left, top = transform.c, transform.f
    right = left + transform.a * w
    bottom = top + transform.e * h
    return left, min(top, bottom), right, max(top, bottom)


def aoi_cloud(url, crs, transform, w, h):
    """用粗金字塔层级快速估计 AOI 内云/阴影比例。"""
    bbox = list(_grid_bounds(transform, w, h))
    arr, win_tf, info, st = retry(lambda: read_bbox(url, crs, bbox, decim=6.0))
    dst = np.full((h, w), 255, np.float32)
    reproject(source=arr.astype(np.float32), destination=dst,
              src_transform=win_tf, src_crs=info.crs,
              src_nodata=info.nodata if info.nodata is not None else 0,
              dst_transform=transform, dst_crs=crs, dst_nodata=255,
              resampling=Resampling.nearest, num_threads=1)
    sc = dst.astype(np.int16)
    bad = np.isin(sc, SCL_BAD)
    nod = sc >= 254
    return float(bad.sum() / max(int((~nod).sum()), 1)), float(nod.mean())


def offset_days(a: str, b: str) -> int:
    return (dt.date.fromisoformat(a[:10]) - dt.date.fromisoformat(b[:10])).days


def wc_tiles_for(bbox):
    tiles = set()
    for lon in (bbox[0], bbox[2], (bbox[0] + bbox[2]) / 2):
        for lat in (bbox[1], bbox[3], (bbox[1] + bbox[3]) / 2):
            lon0 = int(np.floor(lon / 3.0) * 3)
            lat0 = int(np.floor(lat / 3.0) * 3)
            tiles.add(f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}"
                      f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}")
    return sorted(tiles)


def nd(a, b):
    d = a + b
    return (a - b) / np.where(np.abs(d) < 1e-6, np.nan, d)


def fetch_one(scene: dict, out_dir: Path, args, pool_bands) -> dict:
    event, tile = scene["event"], scene["tile"]
    with rasterio.open(scene["s1_path"]) as ds:
        prof, tags, bounds = ds.profile, ds.tags(), ds.bounds
    w, h, crs, transform = prof["width"], prof["height"], prof["crs"], prof["transform"]
    event_date = tags["event_date"][:10]
    bbox = [bounds.left, bounds.bottom, bounds.right, bounds.top]
    rec = {"scene": scene["scene"], "event": event, "activation": scene["activation"],
           "tile": tile, "grid": [w, h], "crs": str(crs), "event_date": event_date,
           "s1_acquisition_date": tags.get("acquisition_date"), "country": tags.get("country"),
           "bbox": bbox}

    win = args.window_days
    d0 = dt.date.fromisoformat(event_date)

    def gather(pre_side: bool):
        """先按主窗口/云量<80 检索；为空时放宽窗口与云量阈值再试一次。"""
        if pre_side:
            core = ((d0 - dt.timedelta(days=win)).isoformat(),
                    (d0 - dt.timedelta(days=1)).isoformat())
            wide = ((d0 - dt.timedelta(days=int(win * 1.5))).isoformat(),
                    (d0 - dt.timedelta(days=1)).isoformat())
        else:
            core = (event_date, (d0 + dt.timedelta(days=args.post_days)).isoformat())
            wide = (event_date, (d0 + dt.timedelta(days=int(args.post_days * 2))).isoformat())
        feats = stac_search(bbox, core[0], core[1], cloud_lt=80)
        mode = "core"
        if not feats:
            feats = stac_search(bbox, wide[0], wide[1], cloud_lt=95)
            mode = "wide"
        return feats, mode

    pre_pool, pre_mode = gather(True)
    post_pool, post_mode = gather(False)
    pre_c = [(f, f["properties"]["datetime"][:10], -offset_days(f["properties"]["datetime"][:10], event_date))
             for f in dedupe(pre_pool)]
    post_c = [(f, f["properties"]["datetime"][:10], offset_days(f["properties"]["datetime"][:10], event_date))
              for f in dedupe(post_pool)]
    pre_c = [t for t in pre_c if 1 <= t[2] <= int(win * 1.5)]
    post_c = [t for t in post_c if 0 <= t[2] <= int(args.post_days * 2)]
    rec["n_pre_candidates"], rec["n_post_candidates"] = len(pre_c), len(post_c)
    rec["search_mode"] = {"pre": pre_mode, "post": post_mode}
    if not pre_c or not post_c:
        rec["status"] = "no_candidate"
        return rec

    pre_c.sort(key=lambda t: (t[0]["properties"].get("eo:cloud_cover", 100), t[2]))
    post_c.sort(key=lambda t: (t[0]["properties"].get("eo:cloud_cover", 100), t[2]))
    pre_eval = pre_c[:args.max_candidates] + sorted(pre_c, key=lambda t: -t[2])[:2]
    post_eval = post_c[:args.max_candidates] + sorted(post_c, key=lambda t: t[2])[:2]
    seen, pre_eval2, post_eval2 = set(), [], []
    for t in pre_eval:
        if t[1] not in seen:
            seen.add(t[1]); pre_eval2.append(t)
    seen = set()
    for t in post_eval:
        if t[1] not in seen:
            seen.add(t[1]); post_eval2.append(t)

    def score(t):
        f, d, off = t
        try:
            cl, nod = aoi_cloud(f["assets"]["scl"]["href"], crs, transform, w, h)
        except Exception as e:
            return {"id": f["id"], "date": d, "offset_days": off, "aoi_cloud": None,
                    "error": f"{type(e).__name__}", "_item": f}
        return {"id": f["id"], "date": d, "offset_days": off, "aoi_cloud": cl,
                "aoi_nodata": nod, "scene_cloud": f["properties"].get("eo:cloud_cover"),
                "collection": f.get("collection"), "_item": f}

    pre_rows = list(pool_bands.map(score, pre_eval2))
    post_rows = list(pool_bands.map(score, post_eval2))
    for key, rows in (("pre_candidates", pre_rows), ("post_candidates", post_rows)):
        rec[key] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    ok_pre = [r for r in pre_rows if r.get("aoi_cloud") is not None and r["aoi_cloud"] <= args.max_aoi_cloud]
    ok_post = [r for r in post_rows if r.get("aoi_cloud") is not None and r["aoi_cloud"] <= args.max_aoi_cloud]
    rec["best_pre_cloud"] = min((r["aoi_cloud"] for r in pre_rows if r.get("aoi_cloud") is not None), default=None)
    rec["best_post_cloud"] = min((r["aoi_cloud"] for r in post_rows if r.get("aoi_cloud") is not None), default=None)
    if not ok_pre or not ok_post:
        rec["status"] = "no_clear_optical"
        return rec
    all_pre = [r for r in pre_rows if r.get("aoi_cloud") is not None]
    all_post = [r for r in post_rows if r.get("aoi_cloud") is not None]
    # 有满足云量上限的候选时优先"时间最接近事件"，否则退化为"云量最低"
    if ok_pre:
        best_pre = min(ok_pre, key=lambda r: (r["offset_days"], r["aoi_cloud"]))
    else:
        best_pre = min(all_pre, key=lambda r: (r["aoi_cloud"], r["offset_days"]))
    if ok_post:
        best_post = min(ok_post, key=lambda r: (r["offset_days"], r["aoi_cloud"]))
    else:
        best_post = min(all_post, key=lambda r: (r["aoi_cloud"], r["offset_days"]))
    # 灾前更早一景用于永久水体判别（在全部候选中找，不限于满足云量上限的）
    older = [r for r in all_pre
             if r["date"] != best_pre["date"] and r["offset_days"] > best_pre["offset_days"]]
    best_pre2 = min(older, key=lambda r: (r["offset_days"], r["aoi_cloud"])) if older else None
    # 灾后若最近一景仍有较多云，再补一景"云量最低"的影像做逐像元互补
    best_post2 = None
    if (best_post["aoi_cloud"] or 0) > 0.10:
        cand = [r for r in all_post if r["date"] != best_post["date"]]
        if cand:
            alt = min(cand, key=lambda r: (r["aoi_cloud"], r["offset_days"]))
            if (alt["aoi_cloud"] or 1) < (best_post["aoi_cloud"] or 1) - 0.05:
                best_post2 = alt
    rec["selection_rule"] = "pre=latest_usable, post=earliest_usable, pre2=older_usable, post2=lowest_cloud_if_needed"

    def read_one(args2):
        key, sel = args2
        a = sel["_item"]["assets"]
        arr = to_grid(a[key]["href"], crs, transform, w, h, Resampling.bilinear,
                      scale=10000.0)
        return key, arr

    def read_date(sel):
        if sel is None:
            return None
        out = dict(pool_bands.map(read_one, [(k, sel) for k in BANDS]))
        scl = to_grid(sel["_item"]["assets"]["scl"]["href"], crs, transform, w, h,
                      Resampling.nearest, fill=255.0)
        return out, scl, sel

    metas, arrays = {}, {}
    for prefix, sel in (("pre", best_pre), ("pre2", best_pre2),
                        ("post", best_post), ("post2", best_post2)):
        if sel is None:
            metas[prefix] = None
            continue
        res = read_date(sel)
        if res is None:
            metas[prefix] = None
            continue
        bands, scl, sel2 = res
        st = {"ndwi": nd(bands["green"], bands["nir"]),
              "mndwi": nd(bands["green"], bands["swir16"]),
              "ndvi": nd(bands["nir"], bands["red"]),
              "brightness": np.nanmean(np.stack([bands["blue"], bands["green"], bands["red"]]), 0)}
        sc = np.nan_to_num(scl, nan=255.0).astype(np.int16)
        arrays[f"{prefix}_bands"] = np.stack([bands[k] for k in BANDS]).astype(np.float16)
        arrays[f"{prefix}_scl"] = sc.astype(np.uint8)
        arrays[f"{prefix}_bad"] = (np.isin(sc, SCL_BAD) | (sc >= 254)).astype(np.uint8)
        arrays[f"{prefix}_cloud"] = np.isin(sc, [8, 9, 10]).astype(np.uint8)
        arrays[f"{prefix}_shadow"] = (sc == 3).astype(np.uint8)
        arrays[f"{prefix}_sclwater"] = (sc == 6).astype(np.uint8)
        for k, v in st.items():
            arrays[f"{prefix}_{k}"] = v.astype(np.float16)
        metas[prefix] = {k: sel2[k] for k in ("id", "date", "offset_days", "aoi_cloud",
                                              "scene_cloud", "collection")}
    if "post_bands" not in arrays:
        rec["status"] = "read_failed"
        return rec

    wc = np.full((h, w), 255, np.uint8)
    wc_tiles = []
    for t in wc_tiles_for(bbox):
        try:
            a = to_grid(WC_URL.format(tile=t), crs, transform, w, h, Resampling.nearest,
                        fill=255.0)
            cls = np.nan_to_num(a, nan=255.0).astype(np.int16)
            m = (cls >= 0) & (cls <= 100) & (cls != 255)
            wc[m] = cls[m].astype(np.uint8)
            wc_tiles.append(t)
        except Exception as e:
            log(f"    WC {t} 失败 {type(e).__name__}")
    arrays["wc"] = wc
    rec["worldcover_tiles"] = wc_tiles
    rec["worldcover_crop_frac"] = float((wc == 40).mean())
    rec["worldcover_valid_frac"] = float((wc != 255).mean())
    rec["worldcover_crop_frac_on_land"] = float((wc == 40).sum() / max((wc != 255).sum(), 1))
    rec.update({f"{k}_item": v for k, v in metas.items()})
    rec["status"] = "ok"
    out = out_dir / f"{scene['scene']}.npz"
    np.savez_compressed(out, **arrays)
    rec["cache_bytes"] = out.stat().st_size
    rec["cache_path"] = str(out)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="inventory 所在工作目录（默认脚本同级 work）")
    ap.add_argument("--scenes", default="focus")
    ap.add_argument("--window-days", type=int, default=60)
    ap.add_argument("--post-days", type=int, default=30)
    ap.add_argument("--max-candidates", type=int, default=4)
    ap.add_argument("--max-aoi-cloud", type=float, default=0.60)
    ap.add_argument("--scene-workers", type=int, default=3)
    ap.add_argument("--band-workers", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    exp = Path(args.exp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(args.work) if args.work else (Path(__file__).resolve().parent.parent / "work")
    df = pd.read_csv(base / "inventory" / "raw_inventory_scene.csv")
    df["s1_path"] = df.apply(lambda r: str(exp / "01_数据" / "mmflood" / "mmflood" / r.event
                                           / "s1_raw" / f"{r.tile}.tif"), axis=1)
    if args.scenes == "focus":
        summ = json.loads((base / "inventory" / "raw_inventory_summary.json")
                          .read_text(encoding="utf-8"))
        keep = set(summ["priority_events"]) | set(summ["small_flood_events"])
        df = df[df.event.isin(keep)]
    elif args.scenes != "all":
        keep = set(args.scenes.split(","))
        df = df[df.scene.isin(keep) | df.event.isin(keep)]
    df = df.sort_values(["event", "scene"])
    log(f"待处理场景 {len(df)} 个（scene_workers={args.scene_workers}, band_workers={args.band_workers}）")

    meta_path = out / "optical_meta.jsonl"
    done = set()
    if args.resume and meta_path.exists():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") == "ok":
                done.add(r["scene"])
    todo = [r for r in df.itertuples() if r.scene not in done]
    log(f"已完成 {len(done)}，本次处理 {len(todo)}")

    scenes = [{"scene": r.scene, "event": r.event, "activation": r.activation,
               "tile": r.tile, "s1_path": r.s1_path} for r in todo]
    lock = threading.Lock()
    stats = {"ok": 0, "fail": 0}

    def work(scene):
        t0 = time.time()
        try:
            rec = fetch_one(scene, out, args, band_pool)
        except Exception as e:
            rec = {"scene": scene["scene"], "event": scene["event"], "status": "error",
                   "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:]}
        rec["elapsed"] = round(time.time() - t0, 1)
        with lock:
            with meta_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec.get("status") == "ok":
                stats["ok"] += 1
                log(f"{scene['scene']} ok pre={rec['pre_item']['date']}"
                    f"({rec['pre_item']['aoi_cloud']:.2f}) post={rec['post_item']['date']}"
                    f"({rec['post_item']['aoi_cloud']:.2f}) crop="
                    f"{rec['worldcover_crop_frac_on_land']:.2f} {rec['elapsed']}s "
                    f"[{stats['ok']}/{len(scenes)}]")
            else:
                stats["fail"] += 1
                log(f"{scene['scene']} {rec.get('status')} {rec.get('error','')} [{stats['fail']} fail]")

    with ThreadPoolExecutor(max_workers=args.band_workers) as band_pool:
        with ThreadPoolExecutor(max_workers=args.scene_workers) as scene_pool:
            list(scene_pool.map(work, scenes))
    log(f"完成 ok={stats['ok']} fail={stats['fail']} skip={len(done)}")


if __name__ == "__main__":
    main()
