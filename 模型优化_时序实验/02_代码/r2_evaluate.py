"""第二轮消融评价：所有模型在同一套农田核验标签上比较。

统一评价口径：
  * 农田口径（主）：参考第二轮 label_farmland_train，范围 farmland_eval_mask
    （WorldCover 农田内、无云、可判定的像元）
  * 全口径（辅）：参考 label_water_all（农田内 + 农田外水体），范围 eval_all_mask，
    用于小洪水事件仍有充足正类支撑的比较
  * 阈值 0.60（与第一轮一致），另附 0.3-0.8 阈值敏感性
指标：F1 / precision / recall / 误报率（FPR 与单位面积误报）、逐折、逐事件、
      按面积分段的斑块对象级检出率。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import label as cc_label, regionprops
from skimage.morphology import dilation, disk

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_CACHE = None


def repo_root() -> Path:
    global ROOT_CACHE
    if ROOT_CACHE is not None:
        return ROOT_CACHE
    env = os.environ.get("FARMLAND_ROOT")
    if env:
        ROOT_CACHE = Path(env)
        return ROOT_CACHE
    marker = Path("模型优化_时序实验") / "01_数据" / "mmflood_temporal_farmland_npz"
    for p in Path(__file__).resolve().parents:
        if (p / "最有效方案_冻结BN微调").exists() and (p / marker).exists():
            ROOT_CACHE = p
            return p
    raise RuntimeError("无法定位仓库根目录，请设置环境变量 FARMLAND_ROOT")


ROOT = repo_root()
EXP = ROOT / "模型优化_时序实验"
OUT = EXP / "03_结果" / "farmland_round2"
MAPS = OUT / "maps"
DATA = EXP / "01_数据"
CONFIGS = ["A0_raw_baseline", "B1_farmland_clean", "B2_farmland_clean_small_sample"]
BINS = [(1, 15, "1-15"), (16, 63, "16-63"), (64, 255, "64-255"),
        (256, 1024, "256-1024"), (1025, 10**12, ">1024")]


def metrics(tp, fp, fn, tn):
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "fpr": fp / max(fp + tn, 1), "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn)}


def counts(y, m, pred):
    yy, pp = y[m] > 0, pred[m]
    return (int((yy & pp).sum()), int((~yy & pp).sum()),
            int((yy & ~pp).sum()), int((~yy & ~pp).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default=",".join(CONFIGS))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--thr", type=float, default=0.60)
    ap.add_argument("--maps", default=None, help="预测目录（默认 03_结果/farmland_round2/maps）")
    args = ap.parse_args()
    maps_root = Path(args.maps) if args.maps else MAPS
    out_dir = OUT / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    lab_dir = DATA / "mmflood_temporal_farmland_npz"
    sc_path = OUT / "tables" / "scene_review_summary.csv"
    summ_scene = pd.read_csv(sc_path) if sc_path.exists() else pd.DataFrame()
    aud = OUT.parent / "mine_smallflood" / "audit" / "event_label_audit.csv"
    small_events = set()
    if aud.exists():
        a = pd.read_csv(aud)
        small_events = set(a.loc[a.small_flood_lt1pct.astype(bool), "event"])
    optical_scenes = (set(summ_scene.loc[summ_scene.optical_available == 1, "scene"])
                      if len(summ_scene) else set())
    px_m2_map = ({r.scene: float(r.pixel_area_m2) for r in summ_scene.itertuples()}
                 if len(summ_scene) else {})

    scene_rows, obj_rows, thr_rows = [], [], []
    for name in args.experiments.split(","):
        files = sorted((maps_root / name).glob("*.npz"))
        if not files:
            print(f"跳过（无预测）：{name}")
            continue
        for path in files:
            with np.load(path, allow_pickle=True) as z:
                p = z["p"].astype(np.float32)
                scene, event, fold = str(z["scene"]), str(z["event"]), int(z["fold"])
            lp = lab_dir / f"{scene}.npz"
            if not lp.exists():
                continue
            with np.load(lp, allow_pickle=True) as z:
                y = z["label_farmland_train"]
                m = z["farmland_eval_mask"] > 0
                ya = z["label_water_all"]
                ma = z["eval_all_mask"] > 0
            if m.sum() == 0 and ma.sum() == 0:
                continue
            pred = p >= args.thr
            c = counts(y, m, pred) if m.sum() else (0, 0, 0, 0)
            ca = counts(ya, ma, pred) if ma.sum() else (0, 0, 0, 0)
            px_m2 = px_m2_map.get(scene, 110.0)
            scene_rows.append({
                "experiment": name, "fold": fold, "event": event, "scene": scene,
                "tp": c[0], "fp": c[1], "fn": c[2], "tn": c[3],
                "n_eval": int(m.sum()), "n_pos": int((y[m] > 0).sum()),
                "a_tp": ca[0], "a_fp": ca[1], "a_fn": ca[2], "a_tn": ca[3],
                "a_n_eval": int(ma.sum()), "a_n_pos": int((ya[ma] > 0).sum()),
                "px_m2": px_m2, "small_event": event in small_events,
                "optical_scene": scene in optical_scenes})
            lab = (y > 0) & m
            cc = cc_label(lab, connectivity=2)
            dil = dilation(pred, footprint=disk(2))
            for r in regionprops(cc):
                local = cc[r.slice] == r.label
                obj_rows.append({
                    "experiment": name, "fold": fold, "event": event, "scene": scene,
                    "object_id": int(r.label), "area_px": int(r.area),
                    "area_m2": int(r.area) * px_m2,
                    "small_object_le1024": int(r.area <= 1024),
                    "tiny_object_lt16": int(r.area < 16),
                    "small_event": int(event in small_events),
                    "hit_strict": int(bool((pred[r.slice] & local).any())),
                    "hit_buffer2": int(bool((dil[r.slice] & local).any()))})
            if m.sum():
                for t in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
                    c2 = counts(y, m, p >= t)
                    thr_rows.append({"experiment": name, "scene": scene, "event": event,
                                     "thr": t, "small_event": event in small_events,
                                     **{k: v for k, v in metrics(*c2).items()}})

    sc = pd.DataFrame(scene_rows)
    obj = pd.DataFrame(obj_rows)
    thr = pd.DataFrame(thr_rows)
    if not len(sc):
        raise SystemExit("没有可用预测，请先运行 r2_ablation.py")

    summary = []
    for name, g in sc.groupby("experiment"):
        c = (int(g.tp.sum()), int(g.fp.sum()), int(g.fn.sum()), int(g.tn.sum()))
        m_all = metrics(*c)
        gs = g[g.small_event]
        m_small = metrics(*[int(gs[k].sum()) for k in ("tp", "fp", "fn", "tn")])
        go = g[g.optical_scene]
        m_opt = metrics(*[int(go[k].sum()) for k in ("tp", "fp", "fn", "tn")])
        ca = (int(g.a_tp.sum()), int(g.a_fp.sum()), int(g.a_fn.sum()), int(g.a_tn.sum()))
        m_allw = metrics(*ca)
        csa = [int(gs[k].sum()) for k in ("a_tp", "a_fp", "a_fn", "a_tn")]
        m_small_allw = metrics(*csa)
        eval_km2 = float((g.n_eval * g.px_m2).sum() / 1e6)
        fp_km2 = float((g.fp * g.px_m2).sum() / 1e6)
        fp_px_km2 = float(g.fp.sum()) / max(eval_km2, 1e-9)
        oo = obj[obj.experiment == name]
        so = oo[oo.small_object_le1024 == 1]
        tiny = oo[oo.tiny_object_lt16 == 1]
        folds = [metrics(*[int(x[k].sum()) for k in ("tp", "fp", "fn", "tn")])["f1"]
                 for _, x in g.groupby("fold")]
        sev = [metrics(*[int(x[k].sum()) for k in ("tp", "fp", "fn", "tn")])["f1"]
               for _, x in gs.groupby("event")]
        summary.append({
            "experiment": name, "n_scenes": int(len(g)), "n_folds": int(g.fold.nunique()),
            "n_events": int(g.event.nunique()), "n_small_events": int(gs.event.nunique()),
            "global_f1": m_all["f1"], "global_precision": m_all["precision"],
            "global_recall": m_all["recall"], "global_fpr": m_all["fpr"],
            "global_tp": m_all["tp"], "global_fp": m_all["fp"],
            "small_f1": m_small["f1"], "small_precision": m_small["precision"],
            "small_recall": m_small["recall"], "small_fpr": m_small["fpr"],
            "small_n_pos": int(gs.n_pos.sum()), "small_n_eval": int(gs.n_eval.sum()),
            "optical_global_f1": m_opt["f1"], "optical_global_precision": m_opt["precision"],
            "optical_global_recall": m_opt["recall"],
            "eval_area_km2": eval_km2,
            "fp_area_pct": 100.0 * fp_km2 / max(eval_km2, 1e-9),
            "fp_px_per_km2": fp_px_km2,
            "fold_f1_mean": float(np.mean(folds)),
            "fold_f1_std": float(np.std(folds, ddof=1)) if len(folds) > 1 else float("nan"),
            "small_event_f1_macro": float(np.mean(sev)) if sev else float("nan"),
            "n_objects": int(len(oo)),
            "object_detection_strict": float(oo.hit_strict.mean()) if len(oo) else float("nan"),
            "object_detection_buffer2": float(oo.hit_buffer2.mean()) if len(oo) else float("nan"),
            "small_object_n": int(len(so)),
            "small_object_detection": float(so.hit_strict.mean()) if len(so) else float("nan"),
            "tiny_object_detection": float(tiny.hit_strict.mean()) if len(tiny) else float("nan"),
            "all_global_f1": m_allw["f1"], "all_global_precision": m_allw["precision"],
            "all_global_recall": m_allw["recall"], "all_global_fpr": m_allw["fpr"],
            "all_global_n_pos": int(g.a_n_pos.sum()),
            "all_small_f1": m_small_allw["f1"],
            "all_small_precision": m_small_allw["precision"],
            "all_small_recall": m_small_allw["recall"],
            "all_small_n_pos": int(gs.a_n_pos.sum()),
        })
    sdf = pd.DataFrame(summary)
    base = sdf[sdf.experiment == "A0_raw_baseline"]
    if len(base):
        b = base.iloc[0]
        for k, bk, nk in (("global_f1", "global_f1", "d_global_f1"),
                          ("small_f1", "small_f1", "d_small_f1"),
                          ("global_fpr", "global_fpr", "d_global_fpr"),
                          ("fp_area_pct", "fp_area_pct", "d_fp_area_pct"),
                          ("object_detection_strict", "object_detection_strict", "d_object"),
                          ("all_global_f1", "all_global_f1", "d_all_global_f1"),
                          ("all_small_f1", "all_small_f1", "d_all_small_f1")):
            sdf[nk] = sdf[k] - b[bk]
    sdf.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")

    per_fold, per_event, per_event_all = [], [], []
    for (name, fold), g in sc.groupby(["experiment", "fold"]):
        m = metrics(*[int(g[k].sum()) for k in ("tp", "fp", "fn", "tn")])
        gs = g[g.small_event]
        ms = metrics(*[int(gs[k].sum()) for k in ("tp", "fp", "fn", "tn")])
        ma = metrics(*[int(g[k].sum()) for k in ("a_tp", "a_fp", "a_fn", "a_tn")])
        per_fold.append({"experiment": name, "fold": int(fold), "n_scenes": int(len(g)),
                         **m, "small_f1": ms["f1"], "small_precision": ms["precision"],
                         "small_recall": ms["recall"], "all_global_f1": ma["f1"]})
    for (name, event), g in sc.groupby(["experiment", "event"]):
        m = metrics(*[int(g[k].sum()) for k in ("tp", "fp", "fn", "tn")])
        area = float((g.n_eval * g.px_m2).sum() / 1e6)
        per_event.append({"experiment": name, "event": event, "fold": int(g.fold.iloc[0]),
                          "small_event": int(event in small_events),
                          "optical_scene": int(bool(g.optical_scene.iloc[0])),
                          "n_eval": int(g.n_eval.sum()), "n_pos": int(g.n_pos.sum()),
                          **m, "fp_area_pct": 100.0 * float((g.fp * g.px_m2).sum() / 1e6)
                          / max(float((g.n_eval * g.px_m2).sum() / 1e6), 1e-9)})
        ma = metrics(*[int(g[k].sum()) for k in ("a_tp", "a_fp", "a_fn", "a_tn")])
        per_event_all.append({"experiment": name, "event": event,
                              "small_event": int(event in small_events),
                              "n_eval": int(g.a_n_eval.sum()), "n_pos": int(g.a_n_pos.sum()),
                              **ma})
    pd.DataFrame(per_fold).to_csv(out_dir / "per_fold.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_event).to_csv(out_dir / "per_event.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_event_all).to_csv(out_dir / "per_event_all_scope.csv", index=False,
                                       encoding="utf-8-sig")
    obj.to_csv(out_dir / "object_predictions.csv", index=False, encoding="utf-8-sig")

    size_rows = []
    for name, g in obj.groupby("experiment"):
        for lo, hi, lab in BINS:
            oo = g[(g.area_px >= lo) & (g.area_px <= hi)]
            size_rows.append({"experiment": name, "area_bin": lab, "n_objects": int(len(oo)),
                              "detection_strict": float(oo.hit_strict.mean()) if len(oo) else np.nan,
                              "detection_buffer2": float(oo.hit_buffer2.mean()) if len(oo) else np.nan})
    pd.DataFrame(size_rows).to_csv(out_dir / "object_size_metrics.csv", index=False,
                                   encoding="utf-8-sig")

    if len(thr):
        ts = []
        for (name, t), g in thr.groupby(["experiment", "thr"]):
            gt = g[g.small_event]
            ts.append({"experiment": name, "thr": float(t),
                       **{k: v for k, v in metrics(int(g.tp.sum()), int(g.fp.sum()),
                                                   int(g.fn.sum()), int(g.tn.sum())).items()
                          if k in ("f1", "precision", "recall", "fpr")},
                       "small_f1": metrics(int(gt.tp.sum()), int(gt.fp.sum()),
                                           int(gt.fn.sum()), int(gt.tn.sum()))["f1"]})
        pd.DataFrame(ts).to_csv(out_dir / "threshold_scan.csv", index=False,
                                encoding="utf-8-sig")

    # 典型场景对比图
    fig_dir = OUT / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    avail = [n for n in args.experiments.split(",") if (maps_root / n).exists()]
    ref = sc[sc.experiment == avail[0]].copy()
    ref["frac"] = ref.n_pos / ref.n_eval.clip(lower=1)
    picks = list(ref[ref.small_event].sort_values("frac", ascending=False).head(3).scene) + \
            list(ref.sort_values("frac", ascending=False).head(2).scene)
    for scene in dict.fromkeys(picks):
        files = {n: sorted((maps_root / n).glob(f"*_{scene}.npz")) for n in avail}
        if any(len(v) == 0 for v in files.values()):
            continue
        with np.load(lab_dir / f"{scene}.npz", allow_pickle=True) as z:
            cls = z["farmland_label_clean"]
            m = z["farmland_eval_mask"]
            crop = z["cropland"]
        with np.load(DATA / "mmflood_temporal_npz" / f"{scene}.npz", allow_pickle=True) as zr:
            vv = zr["features"][0]
        cols = ["事件期 VV", "第二轮农田标签", "评价掩膜", "农田掩膜"] + avail
        fig, ax = plt.subplots(1, len(cols), figsize=(3.1 * len(cols), 3.6))
        for a, col in zip(ax, cols):
            if col == "事件期 VV":
                a.imshow(vv, cmap="gray", vmin=-25, vmax=0)
            elif col == "第二轮农田标签":
                a.imshow(cls, cmap="viridis", vmin=0, vmax=5)
            elif col == "评价掩膜":
                a.imshow(m, cmap="Greys", vmin=0, vmax=1)
            elif col == "农田掩膜":
                a.imshow(crop, cmap="Greens", vmin=0, vmax=1)
            else:
                with np.load(files[col][0], allow_pickle=True) as zp:
                    a.imshow(zp["p"] >= args.thr, cmap="Oranges", vmin=0, vmax=1)
            a.set_title(col, fontsize=9)
            a.axis("off")
        fig.suptitle(f"{scene} | 阈值 {args.thr}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"ablation_{scene}.png", dpi=115, bbox_inches="tight")
        plt.close(fig)

    meta = {
        "threshold": args.thr,
        "farmland_reference": "label_farmland_train（1 = 农田内洪水，含确认与疑似）",
        "farmland_eval_mask": "farmland_eval_mask（WorldCover 农田内、无云、可判定）",
        "all_scope_reference": "label_water_all（农田内 1/2 + 农田外水体 4）",
        "all_scope_mask": "eval_all_mask（无云、非永久水体、可判定）",
        "object_definition": "核验标签正类的 8 邻域连通域（仅评价掩膜内）",
        "strict_hit": "阈值下至少一个预测正像元落在斑块内",
        "buffer2_hit": "2 像元缓冲命中",
        "small_event_definition": "第一轮体检中洪水像元占比 <1% 的 13 个事件",
        "configs": args.experiments.split(","),
    }
    (out_dir / "evaluation_protocol.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    cols = ["experiment", "global_f1", "global_precision", "global_recall", "global_fpr",
            "small_f1", "small_recall", "object_detection_strict", "small_object_detection",
            "fp_area_pct", "fp_px_per_km2", "all_global_f1", "all_small_f1"]
    print(sdf[cols].to_string(index=False))


if __name__ == "__main__":
    main()
