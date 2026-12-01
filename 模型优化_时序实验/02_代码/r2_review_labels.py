"""第二轮（农田专属）标签复核：光学证据 + 农田掩膜 + 水系 + DEM 联合判读。

输入（只读）：
  * 第一轮清洗 NPZ：features/label/ignore/label_clean/ignore_clean/clean_action
  * 光学缓存 NPZ：pre/pre2/post/post2 的波段、NDWI/MNDWI/NDVI、SCL 云掩膜（可缺失）
  * 农田掩膜 NPZ：ESA WorldCover 类别（40 = Cropland）
  * 原始 mask / hydro / DEM GeoTIFF（与 s1_raw 同网格，个别景需重投影）
输出（每景，写入 work/labels/<scene>.npz）：
  * farmland_label_clean：0 背景 / 1 农田内确认洪水 / 2 疑似洪水 /
                          3 永久水体 / 4 农田外水体 / 5 不可评价
  * farmland_eval_mask：1 表示可用于农田口径评价（农田内、无云、可判定）
  * label_farmland_train / ignore_farmland_train：农田口径训练标签
  * label_water_all / ignore_water_all / eval_all_mask：全口径水体参考
  * review_action：判读动作编码；object_id：第一轮原始正类连通域编号
另输出逐斑块核验表、逐景/逐事件汇总表与清洗对比图。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt
from skimage.measure import label as cc_label, regionprops

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASS = {0: "background", 1: "farmland_confirmed_flood", 2: "farmland_suspected_flood",
         3: "permanent_water", 4: "water_outside_farmland", 5: "unevaluable"}
ACTION = {0: "keep_confirmed", 1: "keep_suspected", 2: "demote_permanent_water",
          3: "demote_background", 4: "exclude_outside_farmland", 5: "mark_unevaluable",
          6: "keep_sar_only_no_optical"}

# 判读阈值：集中管理，便于报告说明与复现
THR = {
    "ndwi_water": 0.05,
    "ndwi_strong": 0.15,
    "mndwi_water": -0.05,
    "dndwi_new": 0.12,
    "dndwi_new_strong": 0.22,
    "bright_cloud": 0.35,
    "ndvi_nonveg": 0.20,
    "crop_frac_farmland": 0.30,
    "crop_frac_outside": 0.15,
    "hydro_perm": 0.60,
    "valid_min_frac": 0.25,
    "near_source_px": 50,
    "new_water_frac": 0.25,
    "new_water_frac_strong": 0.15,
}


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def pixel_area_m2(tf, lat: float) -> float:
    dy = abs(tf.e) * 111320.0
    dx = abs(tf.a) * 111320.0 * np.cos(np.deg2rad(lat))
    return float(dx * dy)


def frac(mask: np.ndarray, valid: np.ndarray) -> float:
    n = int(valid.sum())
    return float((mask & valid).sum() / n) if n else float("nan")


def load_optics(p: Path | None):
    if p is None or not p.exists():
        return None
    with np.load(p, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def read_mod(exp: Path, event: str, tile: str, mod: str, h: int, w: int, tf, crs):
    """读取原始模态；网格不一致时重投影到 S1 网格。"""
    p = exp / "01_数据" / "mmflood" / "mmflood" / event / mod / f"{tile}.tif"
    if not p.exists():
        return None
    with rasterio.open(p) as ds:
        if ds.height == h and ds.width == w and ds.transform == tf:
            return ds.read(1)
        arr = np.full((h, w), np.nan, np.float32)
        rs = Resampling.nearest if mod in ("hydro", "mask") else Resampling.bilinear
        reproject(source=rasterio.band(ds, 1), destination=arr,
                  src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=tf, dst_crs=crs, dst_nodata=np.nan,
                  resampling=rs, num_threads=1)
        return arr


def build_scene(scene_row, exp: Path, opt_dir: Path, crop_dir: Path, lab_dir: Path,
                save: bool = True):
    stem = scene_row.scene
    tile = stem.split("_", 1)[1]
    raw_npz = exp / "01_数据" / "mmflood_temporal_npz" / f"{stem}.npz"
    r1_npz = exp / "01_数据" / "mmflood_temporal_clean_mine_npz" / f"{stem}.npz"
    tif = exp / "01_数据" / "mmflood" / "mmflood" / scene_row.event / "s1_raw" / f"{tile}.tif"
    with rasterio.open(tif) as ds:
        tf, crs = ds.transform, ds.crs
        h, w = ds.height, ds.width
        lat = (ds.bounds.top + ds.bounds.bottom) / 2
    px_m2 = pixel_area_m2(tf, lat)

    with np.load(r1_npz, allow_pickle=True) as z1:
        lab1 = z1["label"] > 0
        ign1 = z1["ignore"] > 0
        lc = z1["label_clean"] > 0
        act = z1["clean_action"]
    with np.load(raw_npz, allow_pickle=True) as z0:
        feats = z0["features"].astype(np.float32)

    opt = load_optics(opt_dir / f"{stem}.npz")
    wc = None
    cp = crop_dir / f"{stem}.npz"
    if cp.exists():
        with np.load(cp, allow_pickle=True) as zc:
            wc = zc["wc"]
    elif opt is not None and "wc" in opt:
        wc = opt["wc"]

    hydro = read_mod(exp, scene_row.event, tile, "hydro", h, w, tf, crs)
    dem = read_mod(exp, scene_row.event, tile, "DEM", h, w, tf, crs)
    gt = read_mod(exp, scene_row.event, tile, "mask", h, w, tf, crs)

    vv = feats[[0, 2, 4, 6]]
    nodata = (~np.isfinite(vv)).any(0) | (vv <= -35).any(0)
    event_vv, event_vh = feats[0], feats[1]
    pre_vv = feats[[2, 4]].mean(0)
    stay_water = (pre_vv < -15) & (feats[6] < -15)
    strong_sar = (event_vv < -15) & (event_vh < -22) & ((pre_vv - event_vv) >= 2.0)

    valid1 = ~ign1 & ~nodata
    cc = cc_label(lab1 & valid1, connectivity=2)
    props = regionprops(cc)
    log(f"{stem}: 原始正类连通域 {len(props)} 个，光学 {'有' if opt else '无'}，"
        f"农田掩膜 {'有' if wc is not None else '无'}")

    # ---------- 光学证据（pre+pre2 / post+post2 逐像元互补） ----------
    optical_ok = opt is not None and "post_ndwi" in opt and "pre_ndwi" in opt
    if optical_ok:
        def usable_of(p: str):
            if f"{p}_ndwi" not in opt:
                return np.zeros((h, w), bool)
            ndwi = opt[f"{p}_ndwi"].astype(np.float32)
            bad = (opt[f"{p}_bad"] > 0) if f"{p}_bad" in opt else np.zeros((h, w), bool)
            u = ~bad & np.isfinite(ndwi)
            if f"{p}_brightness" in opt and f"{p}_ndvi" in opt:
                br = opt[f"{p}_brightness"].astype(np.float32)
                ndvi = opt[f"{p}_ndvi"].astype(np.float32)
                u &= ~((br > THR["bright_cloud"]) & (ndvi < THR["ndvi_nonveg"]))
            return u

        pre_list = [p for p in ("pre", "pre2") if f"{p}_ndwi" in opt]
        post_list = [p for p in ("post", "post2") if f"{p}_ndwi" in opt]

        def compose(prefixes, key, mask=False):
            out = (np.zeros((h, w), np.float32) if mask
                   else np.full((h, w), np.nan, np.float32))
            for p in reversed(prefixes):
                k = f"{p}_{key}"
                if k not in opt:
                    continue
                arr = opt[k].astype(np.float32)
                u = usable_of(p)
                out[u] = arr[u]
            return out

        pre_usable = np.zeros((h, w), bool)
        for p in pre_list:
            pre_usable |= usable_of(p)
        post_usable = np.zeros((h, w), bool)
        for p in post_list:
            post_usable |= usable_of(p)
        pre_ndwi = compose(pre_list, "ndwi")
        post_ndwi = compose(post_list, "ndwi")
        pre_mn = compose(pre_list, "mndwi")
        post_mn = compose(post_list, "mndwi")
        pre_sclw = compose(pre_list, "sclwater", mask=True) > 0.5
        post_sclw = compose(post_list, "sclwater", mask=True) > 0.5
        water_post = ((post_ndwi >= THR["ndwi_water"]) | (post_mn >= THR["mndwi_water"])
                      | post_sclw) & post_usable
        water_pre = ((pre_ndwi >= THR["ndwi_water"]) | (pre_mn >= THR["mndwi_water"])
                     | pre_sclw) & pre_usable
        strong_post = (post_ndwi >= THR["ndwi_strong"]) | post_sclw
        dndwi = post_ndwi - pre_ndwi
        new_water = water_post & ((~water_pre) | (dndwi >= THR["dndwi_new"]))
        new_strong = water_post & (dndwi >= THR["dndwi_new_strong"])
        perm_opt = water_pre & water_post & (dndwi < 0.10)
        if "pre2_ndwi" in opt:
            p2 = opt["pre2_ndwi"].astype(np.float32)
            p2u = usable_of("pre2")
            perm_opt &= (~p2u) | (p2 >= THR["ndwi_water"])
        new_water &= pre_usable
        new_strong &= pre_usable
    else:
        zeros = np.zeros((h, w), bool)
        post_usable = pre_usable = zeros
        water_post = water_pre = strong_post = new_water = new_strong = perm_opt = zeros
        dndwi = np.full((h, w), np.nan, np.float32)
        post_ndwi = pre_ndwi = None

    crop = (wc == 40) if wc is not None else np.zeros((h, w), bool)
    crop_ok = (wc != 255) if wc is not None else np.zeros((h, w), bool)
    hw = (hydro > 0) if hydro is not None else np.zeros((h, w), bool)

    # 洪水来源邻近度：到"水系或农田外水体"的距离，用于区分河流漫溢与田内灌溉
    src_water = hw | (water_post & ~crop)
    dist_src = (distance_transform_edt(~src_water) if src_water.any()
                else np.full((h, w), np.inf, np.float32))

    cls = np.zeros((h, w), np.uint8)
    action_map = np.zeros((h, w), np.uint8)
    rows = []
    for p in props:
        sl = p.slice
        m = cc[sl] == p.label
        area = int(p.area)
        v = m & valid1[sl]
        opt_valid = (m & post_usable[sl] & pre_usable[sl]) if optical_ok else np.zeros_like(v)
        n_opt = int(opt_valid.sum())
        f_post = frac(water_post[sl], opt_valid) if n_opt else float("nan")
        f_pre = frac(water_pre[sl], opt_valid) if n_opt else float("nan")
        f_new = frac(new_water[sl], opt_valid) if n_opt else float("nan")
        f_new_strong = frac(new_strong[sl], opt_valid) if n_opt else float("nan")
        f_perm = frac(perm_opt[sl], opt_valid) if n_opt else float("nan")
        f_strong_post = frac(strong_post[sl], opt_valid) if n_opt else float("nan")
        f_crop = frac(crop[sl], v & crop_ok[sl])
        f_hydro = frac(hw[sl], v)
        f_sar_strong = frac(strong_sar[sl], v)
        f_stay = frac(stay_water[sl], v)
        r1 = int((lc[sl] & m).sum()) / max(area, 1)
        r1_actions = np.unique(act[sl][m])
        dem_v = dem[sl][m] if dem is not None else np.array([np.nan])
        opt_frac = n_opt / max(area, 1)
        d_src = (float(np.median(dist_src[sl][m]))
                 if np.isfinite(dist_src[sl][m]).any() else float("inf"))
        near_source = (d_src <= THR["near_source_px"]) or (f_hydro >= 0.2)

        reason = []
        if optical_ok and opt_frac < THR["valid_min_frac"]:
            if f_sar_strong >= 0.5 and f_crop >= THR["crop_frac_farmland"]:
                c, a = 2, 1
                reason.append("optical_too_cloudy_sar_strong")
            else:
                c, a = 5, 5
                reason.append("optical_too_cloudy_unjudged")
        elif not optical_ok:
            if f_crop < THR["crop_frac_outside"]:
                c, a = 4, 4
                reason.append("outside_farmland_no_optical")
            elif f_hydro >= THR["hydro_perm"] and f_stay >= 0.6:
                c, a = 3, 2
                reason.append("hydro_permanent_no_optical")
            elif f_sar_strong >= 0.6:
                c, a = 2, 6
                reason.append("sar_strong_no_optical")
            elif f_sar_strong >= 0.25 and r1 > 0.5:
                c, a = 2, 6
                reason.append("sar_moderate_kept_no_optical")
            elif r1 > 0.5 and f_stay < 0.5:
                c, a = 2, 6
                reason.append("round1_kept_no_optical")
            else:
                c, a = 5, 5
                reason.append("no_optical_weak_sar")
        else:
            if f_crop < THR["crop_frac_outside"]:
                c, a = 4, 4
                reason.append("outside_farmland")
            elif f_hydro >= THR["hydro_perm"] and f_post >= 0.5:
                c, a = 3, 2
                reason.append("hydro_permanent")
            elif f_perm >= 0.6 and f_new_strong < 0.2:
                c, a = 3, 2
                reason.append("pre_and_post_water_no_change")
            elif (f_new >= THR["new_water_frac"]
                  or (f_new_strong >= THR["new_water_frac_strong"] and f_post >= 0.35)):
                if f_crop < THR["crop_frac_farmland"]:
                    c, a = 4, 4
                    reason.append("new_water_outside_farmland")
                elif near_source:
                    c, a = 1, 0
                    reason.append("new_water_in_farmland_near_water_source")
                else:
                    c, a = 2, 1
                    reason.append("new_water_in_farmland_far_from_source_possible_irrigation")
            elif f_post >= 0.5 and f_new >= 0.15:
                c, a = 2, 1
                reason.append("partial_new_water")
            elif f_post >= 0.6 and f_sar_strong >= 0.5:
                c, a = 2, 1
                reason.append("water_and_sar_agree")
            elif (opt_frac >= 0.5 and f_post <= 0.15 and f_new <= 0.10
                  and f_sar_strong < 0.2):
                c, a = 0, 3
                reason.append("clear_optical_no_water")
            elif opt_frac >= 0.5 and f_post <= 0.30 and f_new <= 0.15:
                c, a = 0, 3
                reason.append("optical_weak_no_change")
            else:
                c, a = 5, 5
                reason.append("ambiguous")

        cls[sl][m] = c
        action_map[sl][m] = a
        rows.append({
            "scene": stem, "event": scene_row.event, "activation": scene_row.activation,
            "object_id": int(p.label), "area_px": area, "area_m2": area * px_m2,
            "centroid_y": float(p.centroid[0]), "centroid_x": float(p.centroid[1]),
            "round1_kept_frac": r1,
            "round1_actions": ";".join(str(int(x)) for x in r1_actions),
            "optical_available": int(optical_ok),
            "optical_eval_frac": opt_frac,
            "ndwi_post_water_frac": f_post, "ndwi_pre_water_frac": f_pre,
            "new_water_frac": f_new, "new_water_strong_frac": f_new_strong,
            "permanent_water_frac": f_perm, "strong_water_post_frac": f_strong_post,
            "cropland_frac": f_crop, "hydro_frac": f_hydro,
            "sar_strong_frac": f_sar_strong, "stay_water_frac": f_stay,
            "dist_to_water_source_px": d_src,
            "dist_to_water_source_m": (d_src * (px_m2 ** 0.5)
                                       if np.isfinite(d_src) else float("nan")),
            "near_water_source": int(bool(near_source)),
            "mean_event_vv_db": float(event_vv[sl][m].mean()),
            "mean_event_vh_db": float(event_vh[sl][m].mean()),
            "mean_dem_m": float(np.nanmean(dem_v)) if dem is not None else float("nan"),
            "ground_truth_mask_frac": (float(((gt[sl] > 0) & m).sum() / max(area, 1))
                                       if gt is not None else float("nan")),
            "class_code": c, "class_name": CLASS[c],
            "review_action": a, "review_action_name": ACTION[a],
            "reason": ";".join(reason),
        })

    # 未在第一轮正类里的新增农田水体：仅统计，不加入标签
    outside = ~lab1 & valid1
    cand_px = int((outside & new_water & crop).sum()) if optical_ok else 0

    # ---------- 训练 / 评价数组 ----------
    label_train = np.zeros((h, w), np.uint8)
    ignore_train = np.zeros((h, w), np.uint8)
    label_train[(cls == 1) | (cls == 2)] = 1
    for c in (3, 4, 5):
        ignore_train[cls == c] = 1
    ignore_train[ign1] = 1
    ignore_train[nodata] = 1
    if optical_ok:
        ignore_train[~(post_usable & pre_usable)] = 1
    if wc is not None:
        ignore_train[wc == 255] = 1
    label_train[ignore_train == 1] = 0

    eval_mask = ((cls == 0) | (cls == 1) | (cls == 2)) & crop & ~nodata & ~ign1
    eval_mask &= (ignore_train == 0)

    label_water_all = np.zeros((h, w), np.uint8)
    label_water_all[np.isin(cls, (1, 2, 4))] = 1
    ignore_water_all = np.zeros((h, w), np.uint8)
    ignore_water_all[np.isin(cls, (3, 5))] = 1
    ignore_water_all[ign1] = 1
    ignore_water_all[nodata] = 1
    if optical_ok:
        ignore_water_all[~(post_usable & pre_usable)] = 1
    if wc is not None:
        ignore_water_all[wc == 255] = 1
    label_water_all[ignore_water_all == 1] = 0
    eval_all_mask = (ignore_water_all == 0)

    if save:
        lab_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            lab_dir / f"{stem}.npz",
            farmland_label_clean=cls, farmland_eval_mask=eval_mask.astype(np.uint8),
            label_farmland_train=label_train, ignore_farmland_train=ignore_train,
            label_water_all=label_water_all, ignore_water_all=ignore_water_all,
            eval_all_mask=eval_all_mask.astype(np.uint8),
            review_action=action_map, object_id=cc.astype(np.int32),
            cropland=crop.astype(np.uint8), hydro=hw.astype(np.uint8),
            water_post=water_post.astype(np.uint8), water_pre=water_pre.astype(np.uint8),
            new_water=new_water.astype(np.uint8),
            ndwi_diff=np.nan_to_num(dndwi, nan=-9.0).astype(np.float16),
            optical_usable=((post_usable & pre_usable).astype(np.uint8) if optical_ok
                            else np.zeros((h, w), np.uint8)),
        )

    summary = {
        "scene": stem, "event": scene_row.event, "activation": scene_row.activation,
        "optical_available": int(optical_ok), "has_cropland": int(wc is not None),
        "n_objects": len(props), "n_objects_reviewed": len(rows),
        "px_original_positive": int(lab1.sum()),
        "px_confirmed": int((cls == 1).sum()), "px_suspected": int((cls == 2).sum()),
        "px_permanent": int((cls == 3).sum()), "px_outside": int((cls == 4).sum()),
        "px_unevaluable": int((cls == 5).sum()),
        "px_demoted_bg": int(((action_map == 3) & (cc > 0)).sum()),
        "px_train_positive": int((label_train == 1).sum()),
        "px_train_background": int(((label_train == 0) & (ignore_train == 0)).sum()),
        "px_eval": int(eval_mask.sum()),
        "px_all_positive": int((label_water_all == 1).sum()),
        "px_eval_all": int(eval_all_mask.sum()),
        "crop_frac_scene": float(crop.mean()),
        "pixel_area_m2": px_m2,
        "optical_unlabeled_new_water_px": cand_px,
        "optical_unlabeled_new_water_m2": cand_px * px_m2,
    }
    pack = dict(cls=cls, crop=crop, eval_mask=eval_mask, label_train=label_train,
                lab1=lab1, lc=lc, event_vv=event_vv,
                post_ndwi=post_ndwi if optical_ok else None, dndwi=dndwi,
                water_post=water_post, new_water=new_water)
    return rows, summary, pack


def make_figure(stem: str, pack: dict, fig_dir: Path) -> None:
    cls, crop = pack["cls"], pack["crop"]
    panels = [
        (pack["event_vv"], "事件期 VV", "gray", -25, 0),
        (pack["lab1"].astype(float), "原始标签", "Blues", 0, 1),
        (pack["lc"].astype(float), "第一轮清洗", "Blues", 0, 1),
        (cls.astype(float), "第二轮农田分类", "viridis", 0, 5),
        (crop.astype(float), "WorldCover 农田", "Greens", 0, 1),
        (pack["eval_mask"].astype(float), "农田评价掩膜", "Greys", 0, 1),
        (pack["post_ndwi"], "灾后 NDWI", "RdBu", -0.6, 0.6),
        (pack["dndwi"], "NDWI 变化", "RdBu", -0.4, 0.4),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.4))
    for a, (im, title, cmap, vmin, vmax) in zip(ax.ravel(), panels):
        if im is None:
            a.axis("off")
            continue
        a.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_title(title, fontsize=9)
        a.axis("off")
    fig.suptitle(f"{stem} | 类像元 1={int((cls == 1).sum())} 2={int((cls == 2).sum())} "
                 f"3={int((cls == 3).sum())} 4={int((cls == 4).sum())} "
                 f"5={int((cls == 5).sum())}")
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.png", dpi=115, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scenes", default="all")
    ap.add_argument("--figs", action="store_true")
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    opt_dir, crop_dir = work / "optical", work / "cropland"
    lab_dir, tab_dir = work / "labels", work / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(work / "inventory" / "raw_inventory_scene.csv")
    if args.scenes == "focus":
        summ = json.loads((work / "inventory" / "raw_inventory_summary.json")
                          .read_text(encoding="utf-8"))
        keep = set(summ["priority_events"]) | set(summ["small_flood_events"])
        df = df[df.event.isin(keep)]
    elif args.scenes != "all":
        keep = set(args.scenes.split(","))
        df = df[df.scene.isin(keep) | df.event.isin(keep)]
    df = df.sort_values(["event", "scene"])
    log(f"复核 {len(df)} 景")

    all_rows, summaries = [], []
    for i, r in enumerate(df.itertuples(), 1):
        t0 = time.time()
        rows, summ, pack = build_scene(r, exp, opt_dir, crop_dir, lab_dir)
        all_rows.extend(rows)
        summaries.append(summ)
        if args.figs:
            make_figure(r.scene, pack, work / "figs" / "review")
        log(f"[{i}/{len(df)}] {r.scene} 1={summ['px_confirmed']} 2={summ['px_suspected']} "
            f"3={summ['px_permanent']} 4={summ['px_outside']} 5={summ['px_unevaluable']} "
            f"demote={summ['px_demoted_bg']} eval={summ['px_eval']} {time.time()-t0:.1f}s")

    obj = pd.DataFrame(all_rows)
    obj.to_csv(tab_dir / "optical_review_table.csv", index=False, encoding="utf-8-sig")
    sc = pd.DataFrame(summaries)
    sc.to_csv(tab_dir / "scene_review_summary.csv", index=False, encoding="utf-8-sig")
    ev = sc.groupby(["activation", "event"], as_index=False).agg(
        scenes=("scene", "count"), optical_scenes=("optical_available", "sum"),
        px_original=("px_original_positive", "sum"), px_confirmed=("px_confirmed", "sum"),
        px_suspected=("px_suspected", "sum"), px_permanent=("px_permanent", "sum"),
        px_outside=("px_outside", "sum"), px_unevaluable=("px_unevaluable", "sum"),
        px_demoted=("px_demoted_bg", "sum"), px_eval=("px_eval", "sum"),
        px_candidate_new_water=("optical_unlabeled_new_water_px", "sum"))
    ev.to_csv(tab_dir / "event_review_summary.csv", index=False, encoding="utf-8-sig")
    log(f"完成：斑块 {len(obj)} 行；场景 {len(sc)} 行")


if __name__ == "__main__":
    main()
