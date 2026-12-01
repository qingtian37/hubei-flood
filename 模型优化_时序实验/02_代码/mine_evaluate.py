"""汇总个人实验：统一原始标签主评价、清洗标签敏感性评价、对象级检出率。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import label as cc_label, regionprops
from skimage.morphology import dilation, disk

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "模型优化_时序实验"
OUT = EXP / "03_结果" / "mine_smallflood"
MAPS = OUT / "maps"
EXPERIMENTS = ["A0_raw_baseline", "A1_clean_only", "A2_clean_small_sample", "A3_clean_sample_focal"]
THR = 0.60


def counts(y, w, pred):
    m = w > 0
    yy, pp = y[m] > 0, pred[m]
    tp = int((yy & pp).sum()); fp = int((~yy & pp).sum())
    fn = int((yy & ~pp).sum()); tn = int((~yy & ~pp).sum())
    return tp, fp, fn, tn


def metrics(c):
    tp, fp, fn, tn = c
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "fpr": fp / max(fp + tn, 1), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def combine(items, key):
    rows = [r for r in items if key(r)]
    return tuple(sum(r["counts"][i] for r in rows) for i in range(4))


def evaluate_experiment(name, small_events):
    files = sorted((MAPS / name).glob("*.npz"))
    if not files:
        return [], [], [], []
    scene_rows, object_rows = [], []
    for path in files:
        with np.load(path, allow_pickle=True) as z:
            p = z["p"].astype(np.float32)
            y, w, yc, wc = z["y"], z["w"], z["yc"], z["wc"]
            event, scene, fold = str(z["event"]), str(z["scene"]), int(z["fold"])
        pred = p >= THR
        c = counts(y, w, pred)
        cclean = counts(yc, wc, pred)
        valid = w > 0
        pos = int(((y > 0) & valid).sum())
        scene_rows.append({"experiment": name, "event": event, "scene": scene, "fold": fold,
                           "counts": c, "counts_clean": cclean, "n_pos": pos,
                           "n_valid": int(valid.sum()), "small_event": event in small_events})
        lab = (y > 0) & valid
        cc = cc_label(lab, connectivity=2)
        dil = dilation(pred, footprint=disk(2))
        for r in regionprops(cc):
            local = cc[r.slice] == r.label
            strict = bool((pred[r.slice] & local).any())
            buffered = bool((dil[r.slice] & local).any())
            object_rows.append({"experiment": name, "event": event, "scene": scene, "fold": fold,
                                "object_id": int(r.label), "area_px": int(r.area),
                                "small_object_le1024": int(r.area <= 1024),
                                "tiny_object_lt16": int(r.area < 16),
                                "small_event": int(event in small_events),
                                "hit_strict": int(strict), "hit_buffer2": int(buffered)})
    # 事件像元计数由场景汇总。
    event_rows = []
    for event in sorted({r["event"] for r in scene_rows}):
        rr = [r for r in scene_rows if r["event"] == event]
        c = tuple(sum(r["counts"][i] for r in rr) for i in range(4))
        cc = tuple(sum(r["counts_clean"][i] for r in rr) for i in range(4))
        row = {"experiment": name, "event": event, "fold": int(rr[0]["fold"]),
               "n_scenes": len(rr), "small_event": int(event in small_events),
               "n_pos": sum(r["n_pos"] for r in rr), "n_valid": sum(r["n_valid"] for r in rr),
               **metrics(c)}
        row.update({f"clean_{k}": v for k, v in metrics(cc).items() if k in ["f1", "precision", "recall"]})
        event_rows.append(row)
    obj = pd.DataFrame(object_rows)
    small_obj = obj[obj.small_object_le1024 == 1] if len(obj) else obj
    tiny_obj = obj[obj.tiny_object_lt16 == 1] if len(obj) else obj
    small_event_obj = small_obj[small_obj.small_event == 1] if len(small_obj) else small_obj
    global_m = metrics(combine(scene_rows, lambda r: True))
    small_m = metrics(combine(scene_rows, lambda r: r["small_event"]))
    clean_global = metrics(tuple(sum(r["counts_clean"][i] for r in scene_rows) for i in range(4)))
    clean_small = metrics(tuple(sum(r["counts_clean"][i] for r in scene_rows if r["small_event"]) for i in range(4)))
    folds = []
    for fold in sorted({r["fold"] for r in scene_rows}):
        folds.append(metrics(combine(scene_rows, lambda r, f=fold: r["fold"] == f))["f1"])
    event_f1 = [r["f1"] for r in event_rows]
    small_event_f1 = [r["f1"] for r in event_rows if r["small_event"]]
    detected_areas = small_obj.loc[small_obj.hit_strict == 1, "area_px"] if len(small_obj) else pd.Series(dtype=float)
    summary = {"experiment": name, "n_folds": len(folds), "n_events": len(event_rows),
               "n_scenes": len(scene_rows), "n_small_events": len(small_event_f1),
               **{f"global_{k}": v for k, v in global_m.items()},
               **{f"small_{k}": v for k, v in small_m.items()},
               "fold_f1_mean": float(np.mean(folds)), "fold_f1_std": float(np.std(folds, ddof=1)) if len(folds) > 1 else np.nan,
               "event_f1_mean": float(np.mean(event_f1)),
               "small_event_f1_macro": float(np.mean(small_event_f1)) if small_event_f1 else np.nan,
               "small_object_n": int(len(small_obj)),
               "small_object_detection_strict": float(small_obj.hit_strict.mean()) if len(small_obj) else np.nan,
               "small_object_detection_buffer2": float(small_obj.hit_buffer2.mean()) if len(small_obj) else np.nan,
               "tiny_object_n": int(len(tiny_obj)),
               "tiny_object_detection_strict": float(tiny_obj.hit_strict.mean()) if len(tiny_obj) else np.nan,
               "small_event_object_detection_strict": float(small_event_obj.hit_strict.mean()) if len(small_event_obj) else np.nan,
               "smallest_detected_object_px": int(detected_areas.min()) if len(detected_areas) else np.nan,
               "clean_reference_global_f1": clean_global["f1"],
               "clean_reference_small_f1": clean_small["f1"]}
    # 面积段检出率。
    bins = [(1, 15, "1-15"), (16, 63, "16-63"), (64, 255, "64-255"),
            (256, 1024, "256-1024"), (1025, 10**12, ">1024")]
    size_rows = []
    for lo, hi, label in bins:
        oo = obj[(obj.area_px >= lo) & (obj.area_px <= hi)] if len(obj) else obj
        size_rows.append({"experiment": name, "area_bin": label, "n_objects": int(len(oo)),
                          "detection_strict": float(oo.hit_strict.mean()) if len(oo) else np.nan,
                          "detection_buffer2": float(oo.hit_buffer2.mean()) if len(oo) else np.nan})
    return event_rows, object_rows, [summary], size_rows


def make_panels(per_event, max_scenes=4):
    if len(EXPERIMENTS) == 0:
        return
    available = [e for e in EXPERIMENTS if (MAPS / e).exists()]
    if len(available) < 2:
        return
    base = per_event[per_event.experiment == "A0_raw_baseline"].copy()
    base = base[base.small_event == 1].sort_values(["recall", "n_pos"], ascending=[True, False])
    scenes = []
    for event in base.event:
        candidates = sorted((MAPS / "A0_raw_baseline").glob(f"*_{event}_*.npz"))
        if candidates:
            scenes.append(candidates[0].stem)
        if len(scenes) >= max_scenes:
            break
    if not scenes:
        return
    panel_dir = OUT / "comparison_panels"
    panel_dir.mkdir(exist_ok=True)
    for stem in scenes:
        maps = {}
        for name in available:
            path = MAPS / name / f"{stem}.npz"
            if path.exists():
                with np.load(path, allow_pickle=True) as z:
                    maps[name] = {k: z[k] for k in ["p", "y", "yc"]}
        if len(maps) != len(available):
            continue
        raw_path = EXP / "01_数据" / "mmflood_temporal_npz" / f"{stem.split('_', 1)[1]}.npz"
        with np.load(raw_path, allow_pickle=True) as z:
            vv = z["features"][0]
        first = maps[available[0]]
        cols = ["Event VV", "Original", "Mine clean"] + available
        fig, ax = plt.subplots(1, len(cols), figsize=(3.0 * len(cols), 3.4))
        for a, col in zip(ax, cols):
            if col == "Event VV":
                a.imshow(vv, cmap="gray", vmin=-25, vmax=0)
            elif col == "Original":
                a.imshow(first["y"], cmap="Blues", vmin=0, vmax=1)
            elif col == "Mine clean":
                a.imshow(first["yc"], cmap="Blues", vmin=0, vmax=1)
            else:
                a.imshow(maps[col]["p"] >= THR, cmap="Oranges", vmin=0, vmax=1)
            a.set_title(col, fontsize=9); a.axis("off")
        fig.suptitle(stem)
        fig.tight_layout()
        fig.savefig(panel_dir / f"{stem}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--tag", default="quickscreen")
    args = ap.parse_args()
    audit = pd.read_csv(OUT / "audit" / "event_label_audit.csv")
    small_events = set(audit.loc[audit.small_flood_lt1pct, "event"])
    all_events, all_objects, summaries, sizes = [], [], [], []
    for name in args.experiments.split(","):
        e, o, s, z = evaluate_experiment(name, small_events)
        all_events.extend(e); all_objects.extend(o); summaries.extend(s); sizes.extend(z)
    result_dir = OUT / args.tag
    result_dir.mkdir(exist_ok=True)
    per_event = pd.DataFrame(all_events)
    summary = pd.DataFrame(summaries)
    objects = pd.DataFrame(all_objects)
    size_df = pd.DataFrame(sizes)
    per_event.to_csv(result_dir / "per_event.csv", index=False, encoding="utf-8-sig")
    fold_rows = []
    if len(per_event):
        for (experiment, fold), g in per_event.groupby(["experiment", "fold"]):
            c = tuple(int(g[k].sum()) for k in ["tp", "fp", "fn", "tn"])
            row = {"experiment": experiment, "fold": int(fold), "n_events": int(len(g)), **metrics(c)}
            small = g[g.small_event == 1]
            cs = tuple(int(small[k].sum()) for k in ["tp", "fp", "fn", "tn"]) if len(small) else (0, 0, 0, 0)
            row.update({f"small_{k}": v for k, v in metrics(cs).items() if k in ["f1", "precision", "recall"]})
            fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(result_dir / "per_fold.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(result_dir / "summary.csv", index=False, encoding="utf-8-sig")
    objects.to_csv(result_dir / "object_predictions.csv", index=False, encoding="utf-8-sig")
    size_df.to_csv(result_dir / "object_size_metrics.csv", index=False, encoding="utf-8-sig")
    if len(summary):
        base = summary[summary.experiment == "A0_raw_baseline"]
        if len(base):
            b = base.iloc[0]
            summary["delta_global_f1_vs_A0"] = summary.global_f1 - b.global_f1
            summary["delta_small_f1_vs_A0"] = summary.small_f1 - b.small_f1
            summary["delta_small_obj_detect_vs_A0"] = summary.small_object_detection_strict - b.small_object_detection_strict
            summary.to_csv(result_dir / "summary.csv", index=False, encoding="utf-8-sig")
        print(summary[["experiment", "n_folds", "n_events", "global_f1", "global_precision", "global_recall",
                       "small_f1", "small_precision", "small_recall", "small_object_detection_strict",
                       "tiny_object_detection_strict", "clean_reference_global_f1"]].to_string(index=False))
    make_panels(per_event)
    meta = {"threshold": THR, "small_event_definition": "raw valid positive / valid <1%, full-scene audit",
            "small_object_definition": "raw connected component <=1024 pixels, 8-connectivity",
            "strict_hit": "at least one predicted pixel inside the raw object at threshold 0.60",
            "buffer2_hit": "at least one predicted pixel within a 2-pixel dilation intersects the raw object",
            "main_reference": "original label/ignore for every experiment",
            "clean_reference": "secondary sensitivity only", "tag": args.tag}
    (result_dir / "evaluation_protocol.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
