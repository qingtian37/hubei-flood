"""个人实验：84 景 MMFlood 原始标签体检、保守清洗与审计图。

只读取 mmflood_temporal_npz；清洗结果写入独立的 clean_mine 目录。
主评价仍使用原始标签，清洗标签仅用于训练与敏感性评价。
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import label as cc_label, regionprops

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "模型优化_时序实验"
DATA = EXP / "01_数据"
OUT = EXP / "03_结果" / "mine_smallflood"
RAW_DIR = DATA / "mmflood_temporal_npz"
CLEAN_DIR = DATA / "mmflood_temporal_clean_mine_npz"
RAW_MANIFEST = DATA / "mmflood_temporal_manifest.json"
CLEAN_MANIFEST = DATA / "mmflood_temporal_clean_mine_manifest.json"
VV_CHANNELS = [0, 2, 4, 6]  # event, pre_event, pre_month, post_event


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def scene_record(path: Path, clean: bool = False) -> dict:
    event = path.stem.split("_")[0]
    return {
        "event": event,
        "activation": event.rsplit("-", 1)[0],
        "scene": path.stem,
        "path": str(path.resolve()),
        "label_source": "mine_conservative_v1" if clean else "original_release",
    }


def build_manifests() -> tuple[list[dict], list[dict]]:
    raw_files = sorted(RAW_DIR.glob("*.npz"))
    if len(raw_files) != 84:
        raise RuntimeError(f"预期 84 景原始数据，实际 {len(raw_files)} 景：{RAW_DIR}")
    raw = [scene_record(p) for p in raw_files]
    RAW_MANIFEST.write_text(json.dumps({"recs": raw}, ensure_ascii=False, indent=2), encoding="utf-8")
    clean_files = sorted(CLEAN_DIR.glob("*.npz"))
    clean = [scene_record(p, True) for p in clean_files]
    CLEAN_MANIFEST.write_text(json.dumps({"recs": clean}, ensure_ascii=False, indent=2), encoding="utf-8")
    return raw, clean


def masks(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vv = f[VV_CHANNELS]
    nodata = ~np.isfinite(vv).all(axis=0) | (vv <= -35).any(axis=0)
    pre_valid = np.isfinite(vv[1:]).all(axis=0) & (vv[1:] > -35).all(axis=0)
    permanent = pre_valid & (vv[1] < -15) & (vv[2] < -15) & (vv[3] < -15)
    water = (f[0] < -15) & (f[1] < -22)
    drop = np.maximum(f[2] - f[0], f[4] - f[0])
    strong = water & (drop >= 2.0) & ~nodata & ~permanent
    return nodata, permanent, water, strong


def audit_scene(path: Path) -> tuple[dict, list[dict]]:
    with np.load(path, allow_pickle=True) as z:
        f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0, neginf=-40.0)
        y = (z["label"] > 0)
        original_ignore = z["ignore"] > 0
    nodata, permanent, water, strong = masks(f)
    valid = ~original_ignore
    lab = y & valid
    cc = cc_label(lab, connectivity=2)
    props = regionprops(cc)
    areas = np.array([p.area for p in props], dtype=np.int64)
    pos = int(lab.sum())
    n_valid = int(valid.sum())
    n_nodata = int((nodata & valid).sum())
    n_perm = int((lab & permanent & ~nodata).sum())
    n_strong = int((lab & strong).sum())
    valid_event = ~nodata[0] if nodata.ndim == 3 else ~nodata
    # masks() 返回任一 VV 时相无数据的联合掩膜；另算事件期可评价比例。
    event_nodata = ~np.isfinite(f[0]) | (f[0] <= -35)
    event_valid_frac = float((valid & ~event_nodata).sum() / max(valid.sum(), 1))
    flood_frac = pos / max(int((valid & ~nodata).sum()), 1)
    perm_frac = n_perm / max(pos, 1)
    flags = []
    if event_valid_frac < 0.60 or pos < 100:
        flags.append("unusable_candidate")
    if perm_frac >= 0.30:
        flags.append("permanent_water_suspect")
    if 0 < flood_frac < 0.01 and event_valid_frac >= 0.25:
        flags.append("small_flood_lt1pct")
    if not flags:
        flags.append("routine_review")
    row = {
        "scene": path.stem,
        "event": path.stem.split("_")[0],
        "activation": path.stem.split("_")[0].rsplit("-", 1)[0],
        "height": int(y.shape[0]), "width": int(y.shape[1]),
        "raw_positive_all": int(y.sum()), "raw_positive_valid": pos,
        "valid_pixels_original": n_valid,
        "valid_pixels_after_nodata": int((valid & ~nodata).sum()),
        "original_ignore_frac": float(original_ignore.mean()),
        "nodata_frac_in_original_valid": float(n_nodata / max(n_valid, 1)),
        "event_valid_frac": event_valid_frac,
        "flood_fraction": float(flood_frac),
        "permanent_positive": n_perm,
        "permanent_fraction_of_label": float(perm_frac),
        "strong_water_positive": n_strong,
        "strong_water_fraction_of_label": float(n_strong / max(pos, 1)),
        "bright_vv_gt_minus6_positive": int((lab & (f[0] > -6)).sum()),
        "components": int(len(areas)),
        "components_lt16": int((areas < 16).sum()),
        "components_16_63": int(((areas >= 16) & (areas < 64)).sum()),
        "components_64_255": int(((areas >= 64) & (areas < 256)).sum()),
        "components_256_1024": int(((areas >= 256) & (areas <= 1024)).sum()),
        "components_gt1024": int((areas > 1024).sum()),
        "min_component_area": int(areas.min()) if len(areas) else 0,
        "median_component_area": float(np.median(areas)) if len(areas) else 0.0,
        "max_component_area": int(areas.max()) if len(areas) else 0,
        "diagnostic_flags": ";".join(flags),
    }
    objects = []
    for p in props:
        m = cc[p.slice] == p.label
        sl = p.slice
        area = int(p.area)
        obj_perm = float((permanent[sl] & m).sum() / max(area, 1))
        obj_strong = float((strong[sl] & m).sum() / max(area, 1))
        obj_nodata = float((nodata[sl] & m).sum() / max(area, 1))
        objects.append({
            "scene": path.stem, "event": row["event"], "object_id": int(p.label),
            "area_px": area, "bbox": "-".join(map(str, p.bbox)),
            "centroid_y": float(p.centroid[0]), "centroid_x": float(p.centroid[1]),
            "mean_event_vv": float(f[0][sl][m].mean()),
            "mean_event_vh": float(f[1][sl][m].mean()),
            "permanent_fraction": obj_perm, "strong_water_fraction": obj_strong,
            "nodata_fraction": obj_nodata,
            "small_object_le1024": int(area <= 1024),
        })
    return row, objects


def run_audit() -> None:
    audit_dir = OUT / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    rows, objects = [], []
    files = sorted(RAW_DIR.glob("*.npz"))
    for i, path in enumerate(files, 1):
        row, objs = audit_scene(path)
        rows.append(row)
        objects.extend(objs)
        if i % 10 == 0 or i == len(files):
            log(f"体检 {i}/{len(files)}")
    df = pd.DataFrame(rows).sort_values(["event", "scene"])
    obj = pd.DataFrame(objects).sort_values(["event", "scene", "object_id"])
    df.to_csv(audit_dir / "scene_label_audit.csv", index=False, encoding="utf-8-sig")
    obj.to_csv(audit_dir / "object_label_audit.csv", index=False, encoding="utf-8-sig")
    event = df.groupby("event", as_index=False).agg(
        scenes=("scene", "count"), raw_positive_valid=("raw_positive_valid", "sum"),
        valid_pixels_after_nodata=("valid_pixels_after_nodata", "sum"),
        permanent_positive=("permanent_positive", "sum"), components=("components", "sum"),
        components_lt16=("components_lt16", "sum"),
        min_component_area=("min_component_area", "min"),
        event_valid_frac=("event_valid_frac", "mean"),
    )
    event["flood_fraction"] = event["raw_positive_valid"] / event["valid_pixels_after_nodata"].clip(lower=1)
    event["permanent_fraction_of_label"] = event["permanent_positive"] / event["raw_positive_valid"].clip(lower=1)
    event["small_flood_lt1pct"] = (event["flood_fraction"] > 0) & (event["flood_fraction"] < 0.01)
    event.to_csv(audit_dir / "event_label_audit.csv", index=False, encoding="utf-8-sig")
    summary = {
        "n_scenes": len(df), "n_events": int(df.event.nunique()),
        "n_activations": int(df.activation.nunique()), "n_objects": int(len(obj)),
        "small_flood_events_lt1pct": int(event.small_flood_lt1pct.sum()),
        "scenes_with_unusable_flag": int(df.diagnostic_flags.str.contains("unusable_candidate").sum()),
        "scenes_with_permanent_flag": int(df.diagnostic_flags.str.contains("permanent_water_suspect").sum()),
        "objects_lt16": int((obj.area_px < 16).sum()) if len(obj) else 0,
        "small_objects_le1024": int((obj.area_px <= 1024).sum()) if len(obj) else 0,
        "note": "SAR 规则只给出候选诊断，不等于光学/实地真值。",
    }
    (audit_dir / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"体检完成：{summary}")


def clean_scene(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    f = np.nan_to_num(arrays["features"].astype(np.float32), nan=-40.0, posinf=0.0, neginf=-40.0)
    raw_y = arrays["label"] > 0
    original_ignore = arrays["ignore"] > 0
    nodata, permanent, water, strong = masks(f)
    valid_lab = raw_y & ~original_ignore
    cc = cc_label(valid_lab, connectivity=2)
    clean_y = raw_y.astype(np.uint8)
    ignore = original_ignore.copy()
    action = np.zeros(raw_y.shape, np.uint8)
    # 任何时相 VV 无数据都不参与训练；原始 ignore 始终保留。
    ignore |= nodata
    action[nodata & ~original_ignore] = 3
    counts = Counter()
    scene_perm_frac = float((valid_lab & permanent).sum() / max(valid_lab.sum(), 1))
    for p in regionprops(cc):
        sl = p.slice
        local = cc[sl] == p.label
        area = int(p.area)
        perm_frac = float((permanent[sl] & local).sum() / max(area, 1))
        strong_frac = float((strong[sl] & local).sum() / max(area, 1))
        if area < 16:
            if perm_frac >= 0.50:
                op = "ignore_permanent_small"
            elif strong_frac >= 0.25:
                op = "keep_small_strong"
            else:
                op = "ignore_small_weak"
        elif perm_frac >= 0.50:
            op = "remove_permanent" if scene_perm_frac <= 0.30 else "ignore_permanent_dominant"
        else:
            op = "keep"
        if op == "remove_permanent":
            clean_y[sl][local] = 0
            action[sl][local] = 1
        elif op.startswith("ignore_"):
            clean_y[sl][local] = 0
            ignore[sl][local] = True
            action[sl][local] = 2 if op == "ignore_small_weak" else 5
        counts[op] += 1
        counts[op + "_px"] += area
    # 原始标签中异常亮的像元只标 ignore，不把不确定区域教成背景。
    bright = valid_lab & (f[0] > -6)
    clean_y[bright] = 0
    ignore[bright] = True
    action[bright] = 4
    clean_y[ignore] = 0
    arrays["label"] = raw_y.astype(np.uint8)
    arrays["ignore"] = original_ignore.astype(np.uint8)
    arrays["label_clean"] = clean_y
    arrays["ignore_clean"] = ignore.astype(np.uint8)
    arrays["clean_action"] = action
    arrays["cleaning_rule"] = np.array("mine_conservative_v1")
    out_path = CLEAN_DIR / path.name
    np.savez_compressed(out_path, **arrays)
    return {
        "scene": path.stem, "event": path.stem.split("_")[0],
        "raw_positive": int(raw_y.sum()), "clean_positive": int(clean_y.sum()),
        "original_ignore": int(original_ignore.sum()), "clean_ignore": int(ignore.sum()),
        "removed_permanent_px": int((action == 1).sum()),
        "ignored_small_weak_px": int((action == 2).sum()),
        "ignored_nodata_px": int((action == 3).sum()),
        "ignored_bright_px": int((action == 4).sum()),
        "ignored_permanent_px": int((action == 5).sum()),
        **{k: int(v) for k, v in counts.items() if not k.endswith("_px")},
    }


def make_panels(stats: pd.DataFrame, n: int = 12) -> None:
    panel_dir = OUT / "audit" / "cleaning_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    # 优先展示小洪水、永久水、不可评和标签变化较大的代表，不把图当作真值证明。
    audit = pd.read_csv(OUT / "audit" / "scene_label_audit.csv")
    merged = audit.merge(stats[["scene", "clean_positive", "clean_ignore"]], on="scene")
    merged["change"] = (merged.raw_positive_all - merged.clean_positive).abs() + merged.clean_ignore
    priority = merged.diagnostic_flags.str.contains("small_flood|permanent|unusable", regex=True)
    chosen = pd.concat([merged[priority].sort_values("change", ascending=False).head(n),
                        merged.sort_values("change", ascending=False).head(n)]).drop_duplicates("scene").head(n)
    for _, r in chosen.iterrows():
        with np.load(CLEAN_DIR / f"{r.scene}.npz", allow_pickle=True) as z:
            f, y, yc, ig, act = z["features"], z["label"], z["label_clean"], z["ignore_clean"], z["clean_action"]
        fig, ax = plt.subplots(2, 3, figsize=(13, 8))
        panels = [(f[2], "Pre-event VV", "gray", -25, 0), (f[0], "Event VV", "gray", -25, 0),
                  (y, "Original label", "Blues", 0, 1), (yc, "Mine cleaned label", "Blues", 0, 1),
                  (ig, "Mine ignore", "Reds", 0, 1), (act, "Change code", "viridis", 0, 5)]
        for a, (im, title, cmap, vmin, vmax) in zip(ax.ravel(), panels):
            a.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            a.set_title(title); a.axis("off")
        fig.suptitle(f"{r.scene} | {r.diagnostic_flags}")
        fig.tight_layout()
        fig.savefig(panel_dir / f"{r.scene}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def run_clean() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    files = sorted(RAW_DIR.glob("*.npz"))
    for i, path in enumerate(files, 1):
        rows.append(clean_scene(path))
        if i % 10 == 0 or i == len(files):
            log(f"清洗 {i}/{len(files)}")
    stats = pd.DataFrame(rows).sort_values("scene")
    stats.to_csv(OUT / "audit" / "cleaning_stats_mine.csv", index=False, encoding="utf-8-sig")
    build_manifests()
    make_panels(stats)
    rules = {
        "rule_id": "mine_conservative_v1",
        "nodata": "任一 VV 时相 <= -35 dB 或非有限值：ignore；原始 ignore 始终保留",
        "permanent_water": "pre_event/pre_month/post_event 三期 VV 均 < -15 dB",
        "component_ge16_perm50": "斑块永久水比例 >=50%：全事件永久水比例<=30%时改为背景，否则 ignore",
        "component_lt16": "永久水小斑块 ignore；强水体且相对灾前下降>=2 dB 且强证据覆盖>=25%时保留；其余弱证据小斑块 ignore，而非直接当背景",
        "bright_label": "原始正类 event VV > -6 dB：ignore",
        "evaluation": "主评价统一使用原始 label/ignore；clean_mine 只作训练标签和敏感性评价",
        "limitation": "无光学/地块真值，规则输出是候选修正，不声称所有类别已确证",
    }
    (OUT / "audit" / "cleaning_rules.json").write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"清洗完成：{len(rows)} 景；clean positive={int(stats.clean_positive.sum())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "clean", "all"], default="all")
    ap.add_argument("--panels", action="store_true", help="清洗后生成代表图")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode in ["audit", "all"]:
        run_audit()
    if args.mode in ["clean", "all"]:
        run_clean()
    build_manifests()


if __name__ == "__main__":
    main()
