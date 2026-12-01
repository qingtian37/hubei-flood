"""Dynamic World 农田掩膜敏感性分析（6 个代表事件、11 景）。

背景：本轮主结果用 ESA WorldCover 40（Cropland）作农田掩膜，因为 Dynamic World 需要
GEE 鉴权。现 `01_数据/dynamic_world` 下已存在同一 S1 网格的 Dynamic World crops 栅格
（GOOGLE/DYNAMICWORLD/V1，crops 类=4，含 crops_mean/crops_max），因此可以做掩膜替换的
敏感性对比：农田掩膜换成 DW crops 时，第二轮分类与正类数量会怎么变。

只做对比，不修改主结果。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_review_labels as RV  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def load_dw_crop(dw_dir: Path, scene: str, h: int, w: int, tf, crs, thr: float):
    """读取 DW crops_mean 并对齐到 S1 网格，返回布尔掩膜与统计。"""
    p = dw_dir / scene / "crops_mean.tif"
    if not p.exists():
        return None, None
    with rasterio.open(p) as ds:
        a = ds.read(1).astype(np.float32)
        same = (ds.height == h and ds.width == w and ds.transform == tf)
        if not same:
            dst = np.full((h, w), np.nan, np.float32)
            reproject(source=a, destination=dst, src_transform=ds.transform,
                      src_crs=ds.crs, dst_transform=tf, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=1)
            a = dst
    finite = np.isfinite(a)
    crop = finite & (a >= thr)
    return crop, {"valid_frac": float(finite.mean()), "crop_frac": float(crop.mean()),
                  "same_grid": bool(locals().get("same", False))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--dw", default=None, help="Dynamic World 目录（默认 <exp>/01_数据/dynamic_world）")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    dw_dir = Path(args.dw) if args.dw else (exp / "01_数据" / "dynamic_world")
    out_dir = Path(args.out) if args.out else (exp / "03_结果" / "farmland_round2" / "dw_sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)

    inv = pd.read_csv(work / "inventory" / "raw_inventory_scene.csv")
    scenes = sorted(p.name for p in dw_dir.iterdir() if p.is_dir())
    print(f"Dynamic World 场景 {len(scenes)} 个，阈值 crops_mean>={args.threshold}")

    crop_dw_dir = Path(work) / "cropland_dw"
    crop_dw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for stem in scenes:
        sub = inv[inv.scene == stem]
        if not len(sub):
            print(f"  跳过 {stem}: 不在清单")
            continue
        row = next(sub.itertuples())
        tile = stem.split("_", 1)[1]
        tif = exp / "01_数据" / "mmflood" / "mmflood" / row.event / "s1_raw" / f"{tile}.tif"
        with rasterio.open(tif) as ds:
            h, w, tf, crs = ds.height, ds.width, ds.transform, ds.crs
            lat = (ds.bounds.top + ds.bounds.bottom) / 2
        dw_crop, dw_stat = load_dw_crop(dw_dir, stem, h, w, tf, crs, args.threshold)
        if dw_crop is None:
            print(f"  跳过 {stem}: 缺 crops_mean")
            continue
        # 与 WorldCover 对比
        wc_path = work / "cropland" / f"{stem}.npz"
        with np.load(wc_path, allow_pickle=True) as z:
            wc = z["wc"]
        wcover = wc == 40
        inter = int((wcover & dw_crop).sum())
        union = int((wcover | dw_crop).sum())
        iou = inter / union if union else float("nan")
        # 生成 DW 版 cropland 缓存（40 = 农田，20 = 非农田但有效）
        wc_new = np.where(dw_crop, 40, 20).astype(np.uint8)
        np.savez_compressed(crop_dw_dir / f"{stem}.npz", wc=wc_new)
        # 用 DW 掩膜重跑同一套判读
        _, summ_dw, _ = RV.build_scene(row, exp, work / "optical", crop_dw_dir,
                                       work / "labels_dw", save=False)
        _, summ_wc, _ = RV.build_scene(row, exp, work / "optical", work / "cropland",
                                       work / "labels", save=False)
        px_m2 = summ_wc["pixel_area_m2"]
        rows.append({
            "scene": stem, "event": row.event,
            "wc_crop_frac": float(wcover.mean()), "dw_crop_frac": dw_stat["crop_frac"],
            "mask_iou": iou,
            "wc_eval_px": summ_wc["px_eval"], "dw_eval_px": summ_dw["px_eval"],
            "wc_confirmed": summ_wc["px_confirmed"], "dw_confirmed": summ_dw["px_confirmed"],
            "wc_suspected": summ_wc["px_suspected"], "dw_suspected": summ_dw["px_suspected"],
            "wc_outside": summ_wc["px_outside"], "dw_outside": summ_dw["px_outside"],
            "wc_unevaluable": summ_wc["px_unevaluable"], "dw_unevaluable": summ_dw["px_unevaluable"],
            "wc_train_positive": summ_wc["px_train_positive"],
            "dw_train_positive": summ_dw["px_train_positive"],
            "wc_positive_ha": summ_wc["px_train_positive"] * px_m2 / 1e4,
            "dw_positive_ha": summ_dw["px_train_positive"] * px_m2 / 1e4,
            "optical_available": summ_wc["optical_available"],
        })
        print(f"  {stem}: IoU={iou:.3f} 农田占比 WC={wcover.mean():.3f} DW={dw_stat['crop_frac']:.3f} "
              f"农田正类 {summ_wc['px_train_positive']} -> {summ_dw['px_train_positive']}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mask_swap_table.csv", index=False, encoding="utf-8-sig")
    if len(df):
        summary = {
            "n_scenes": int(len(df)),
            "mask_iou_mean": float(df.mask_iou.mean()),
            "mask_iou_min": float(df.mask_iou.min()),
            "mask_iou_max": float(df.mask_iou.max()),
            "worldcover_crop_frac_mean": float(df.wc_crop_frac.mean()),
            "dynamicworld_crop_frac_mean": float(df.dw_crop_frac.mean()),
            "worldcover_positive_px": int(df.wc_train_positive.sum()),
            "dynamicworld_positive_px": int(df.dw_train_positive.sum()),
            "worldcover_positive_ha": float(df.wc_positive_ha.sum()),
            "dynamicworld_positive_ha": float(df.dw_positive_ha.sum()),
            "worldcover_eval_px": int(df.wc_eval_px.sum()),
            "dynamicworld_eval_px": int(df.dw_eval_px.sum()),
            "worldcover_confirmed_px": int(df.wc_confirmed.sum()),
            "dynamicworld_confirmed_px": int(df.dw_confirmed.sum()),
            "worldcover_suspected_px": int(df.wc_suspected.sum()),
            "dynamicworld_suspected_px": int(df.dw_suspected.sum()),
            "worldcover_outside_px": int(df.wc_outside.sum()),
            "dynamicworld_outside_px": int(df.dw_outside.sum()),
            "threshold_crops_mean": args.threshold,
            "note": "只在这 11 景上做掩膜替换对比；主结果仍用 WorldCover，以保持 84 景一致。",
        }
        (out_dir / "mask_swap_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"写出 {out_dir}")


if __name__ == "__main__":
    main()
