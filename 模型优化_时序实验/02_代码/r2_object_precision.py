"""地块级查准率：预测出的每个"报警地块"有多少是真的。

与 r2_small_object_eval.py（查全率）配成一对：
  查全率 = 真实斑块中被判出的比例
  查准率 = 预测报警中命中真实斑块的比例
只有两个都高，小洪水识别才算"做出来了"。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--maps", default="full_train/maps/F1_farmland_focal")
    ap.add_argument("--scope", default="farmland")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    exp = Path(a.exp)
    base = exp / "03_结果" / "farmland_round2"
    maps = base / a.maps
    ds = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 每个事件的正类占比 → 小洪水事件
    frac, tot = {}, {}
    for f in sorted(ds.glob("*.npz")):
        with np.load(f, allow_pickle=True) as z:
            ev = str(z["event"]) if "event" in z.files else f.stem.split("_")[0]
            frac[ev] = frac.get(ev, 0) + float((z["label_water_all"] > 0).sum())
            tot[ev] = tot.get(ev, 0) + float((z["eval_all_mask"] > 0).sum())
    small = {e for e in frac if frac[e] / max(tot[e], 1) < 0.01}

    rows = []
    for f in sorted(maps.glob("*.npz")):
        with np.load(f, allow_pickle=True) as z:
            p = z["p"].astype(np.float32)
            ev = str(z["event"])
        scene = f.stem.split("_", 1)[1]
        with np.load(ds / f"{scene}.npz", allow_pickle=True) as z:
            if a.scope == "farmland":
                y = z["label_farmland_train"] > 0
                m = z["farmland_eval_mask"] > 0
            else:
                y = z["label_water_all"] > 0
                m = z["eval_all_mask"] > 0
        pred = (p > a.thr) & m
        tru = y & m
        if pred.sum() == 0:
            continue
        pc, npn = ndi.label(pred, structure=np.ones((3, 3), bool))
        tc, ntn = ndi.label(tru, structure=np.ones((3, 3), bool))
        areas_p = np.bincount(pc.ravel(), minlength=npn + 1)[1:]
        # 对每个预测斑块：其内部真实正类像元占比
        hit = np.bincount(pc.ravel(), weights=tru.ravel().astype(np.float32),
                          minlength=npn + 1)[1:]
        tp_obj = int((hit >= 0.5 * areas_p).sum())      # 一半以上像元是真水
        part = int(((hit > 0) & (hit < 0.5 * areas_p)).sum())
        rows.append(dict(scene=scene, event=ev, n_pred=int(npn), tp_strong=tp_obj,
                         tp_partial=part, n_true_obj=int(ntn),
                         pred_px=int(pred.sum()), true_px=int(tru.sum()),
                         small_event=ev in small))
    df = pd.DataFrame(rows)
    df.to_csv(out / "object_precision_by_scene.csv", index=False, encoding="utf-8-sig")

    def agg(d, tag):
        n_pred = d.n_pred.sum()
        strong = d.tp_strong.sum()
        part = d.tp_partial.sum()
        return (f"| {tag} | {len(d)} | {n_pred} | {strong} ({strong/max(n_pred,1):.3f}) | "
                f"{part} ({part/max(n_pred,1):.3f}) | "
                f"{(strong+part)/max(n_pred,1):.3f} |")

    md = ["# 地块级查准率（预测报警里有多少是真的）", "",
          f"阈值 p>{a.thr}，口径 `{a.scope}`。",
          "**强命中** = 预测斑块内部 ≥50% 像元落在真实水体内；**部分命中** = 有重叠但不足一半。", "",
          "| 集合 | 景数 | 预测斑块数 | 强命中 | 部分命中 | 合计命中率 |",
          "|---|---|---|---|---|---|"]
    md.append(agg(df, "全部事件"))
    if df.small_event.any():
        md.append(agg(df[df.small_event], "小洪水事件"))
    (out / "object_precision_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("输出:", out)


if __name__ == "__main__":
    main()
