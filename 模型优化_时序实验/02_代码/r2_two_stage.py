"""两阶段流水线：阶段一 SAR 异常新水对象检测 → 阶段二 多源候选分类。

阶段一：斑点滤波(VV/VH 5x5 中值) + 事件期新水(VV<-15 & VH<-22 & 灾前不水 & 变暗>=2dB)
       + 去永久水 + 去<8像元噪点 → 连贯水体对象（object_id 图 + 对象表）。
阶段二：每个对象算上下文特征（农田占比/水系距离/持久度/光学新水/面积），打候选标签：
       0 背景  1 永久水体/鱼塘  2 河流漫溢候选  3 农田积水候选  4 其他新水
输出：mmflood_temporal_flood_npz 追加 flood_objects(对象id) + flood_class；
      tables/flood_pipeline_objects.csv + 代表事件图。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, median_filter
from skimage.measure import label as cc_label, regionprops

sys.stdout.reconfigure(encoding="utf-8")

# 分类阈值（集中管理，便于说明）
THR = {
    "vv_water": -15, "vh_water": -22, "drop": 2.0, "min_px": 8,
    "crop_frac": 0.3, "hydro_dist_px": 50,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    flood_dir = exp / "01_数据" / "mmflood_temporal_flood_npz"
    farm_dir = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    opt_dir = work / "optical"

    obj_rows, scene_rows = [], []
    for p in sorted(flood_dir.glob("*.npz")):
        with np.load(p, allow_pickle=True) as z:
            f = z["features"].astype(np.float32)
            ign = z["ignore"] > 0
        # ---- 阶段一：滤波 + 阈值 ----
        vv_e = median_filter(f[0], size=5)
        vh_e = median_filter(f[1], size=5)
        vv_pre = median_filter(np.minimum(f[2], f[4]), size=5)
        vv_post = median_filter(f[6], size=5)
        nodata = (~np.isfinite(f)).any(0) | (f <= -35).any(0)
        water_event = (vv_e < THR["vv_water"]) & (vh_e < THR["vh_water"]) & ~nodata
        water_pre = (vv_pre < THR["vv_water"]) & ~nodata
        permanent = water_event & water_pre & (vv_post < THR["vv_water"]) & ~nodata
        abnormal = water_event & ~water_pre & ((vv_pre - vv_e) >= THR["drop"]) & ~ign
        cc = cc_label(abnormal, connectivity=2)
        keep = np.zeros_like(abnormal)
        for r in regionprops(cc):
            if r.area >= THR["min_px"]:
                keep[r.coords[:, 0], r.coords[:, 1]] = True
        abnormal = keep

        # ---- 阶段二：上下文分类 ----
        # 注意：第二轮 npz 里的 cropland 存的是 0/1 二值（40=Cropland 已展开），不是类别码
        crop = np.zeros_like(abnormal)
        hydro = np.zeros_like(abnormal)
        fp = farm_dir / p.name
        if fp.exists():
            with np.load(fp, allow_pickle=True) as zf:
                crop = zf["cropland"] > 0
                hydro = zf["hydro"] > 0
        # 水体源必须是"既有水系/永久水体"，不能用事件期水体本身（否则距离恒为0）
        src = hydro.copy()
        if not src.any():
            src = permanent.copy() if permanent.any() else np.zeros_like(abnormal)
        dist = (distance_transform_edt(~src) if src.any()
                else np.full(abnormal.shape, np.inf, np.float32))
        # 光学新水（可缺失）
        post_ndwi = pre_ndwi = None
        op = opt_dir / f"{p.stem}.npz"
        if op.exists():
            with np.load(op, allow_pickle=True) as zo:
                if "post_ndwi" in zo.files and "pre_ndwi" in zo.files:
                    post_ndwi = zo["post_ndwi"].astype(np.float32)
                    pre_ndwi = zo["pre_ndwi"].astype(np.float32)

        cls = np.zeros(abnormal.shape, np.uint8)
        cc2 = cc_label(abnormal, connectivity=2)
        obj_ids = cc2.astype(np.int32)
        for r in regionprops(cc2):
            m = cc2[r.slice] == r.label
            area = int(r.area)
            f_crop = float((crop[r.slice] & m).sum() / max(area, 1))
            f_hydro = float((hydro[r.slice] & m).sum() / max(area, 1))
            d_hydro = float(np.median(dist[r.slice][m])) if np.isfinite(dist[r.slice][m]).any() else float("inf")
            # 持久度：事件期之后(post)是否还水
            persist = float((vv_post[r.slice][m] < THR["vv_water"]).mean())
            opt_new = float("nan")
            if post_ndwi is not None:
                dndwi = post_ndwi[r.slice][m] - pre_ndwi[r.slice][m]
                opt_new = float((dndwi >= 0.12).mean())
            # 候选分类：先看是不是紧挨既有水系，再看是否落在农田内
            near_river = (d_hydro <= THR["hydro_dist_px"]) or (f_hydro >= 0.3)
            if near_river:
                c = 2   # 河流漫溢候选
            elif f_crop >= THR["crop_frac"]:
                c = 3   # 农田积水候选
            else:
                c = 4   # 其他新水（远离水系又不在农田，多为零散湿点/噪声）
            cls[r.slice][m] = c
            obj_rows.append({
                "scene": p.stem, "event": p.stem.split("_")[0], "object_id": int(r.label),
                "area_px": area, "area_ha": area * 121.0 / 1e4,
                "cropland_frac": round(f_crop, 3), "hydro_frac": round(f_hydro, 3),
                "dist_hydro_px": round(d_hydro, 1),
                "post_water_persist_frac": round(persist, 3),
                "optical_new_water_frac": round(opt_new, 3) if np.isfinite(opt_new) else None,
                "mean_event_vv_db": float(np.mean(vv_e[r.slice][m])),
                "class_code": int(c),
                "class_name": {2: "河流漫溢候选", 3: "农田积水候选", 4: "其他新水"}[c],
            })
        # 永久水体单独记为类1（不算对象，但计入 scene 统计）
        scene_rows.append({
            "scene": p.stem, "event": p.stem.split("_")[0],
            "n_objects": int(cc2.max()), "abnormal_px": int(abnormal.sum()),
            "permanent_px": int(permanent.sum()),
            "n_river": int((cls == 2).sum()), "n_cropland": int((cls == 3).sum()),
            "n_other": int((cls == 4).sum()),
        })
        # 追加保存
        with np.load(p, allow_pickle=True) as z:
            base = {k: z[k] for k in z.files}
        base["flood_objects"] = obj_ids
        base["flood_class"] = cls
        np.savez_compressed(p, **base)

    obj = pd.DataFrame(obj_rows)
    sc = pd.DataFrame(scene_rows)
    obj.to_csv(work / "tables" / "flood_pipeline_objects.csv", index=False, encoding="utf-8-sig")
    sc.to_csv(work / "tables" / "flood_pipeline_scenes.csv", index=False, encoding="utf-8-sig")
    print("=== 阶段二分类汇总 ===")
    print(obj.groupby("class_name").agg(objects=("object_id", "count"),
                                        px=("area_px", "sum"),
                                        median_area=("area_px", "median")).to_string())
    aud = pd.read_csv(exp / "03_结果" / "mine_smallflood" / "audit" / "event_label_audit.csv")
    small = set(aud.loc[aud.small_flood_lt1pct.astype(bool), "event"])
    ss = obj[obj.event.isin(small)]
    print(f"\n小洪水事件：{len(ss)} 个对象；"
          f"农田积水候选 {int((ss.class_code == 3).sum())} 个、"
          f"河流漫溢候选 {int((ss.class_code == 2).sum())} 个、其他 {int((ss.class_code == 4).sum())} 个")
    print("\n写出 flood_pipeline_objects.csv / flood_pipeline_scenes.csv")


if __name__ == "__main__":
    main()
