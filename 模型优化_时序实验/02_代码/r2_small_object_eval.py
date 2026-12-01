"""小洪水"地块级"可行性评估：把逐像元概率聚合成斑块级证据。

问题：像元级 F1 在 13 个小洪水事件上只有 0.12，是否意味着完全做不到？
做法：对每个真实洪水斑块（连通域），统计其内部
  * 平均预测概率（地块级证据，抗噪）
  * 最大预测概率
  * 概率 >0.5 的像元占比
再看"地块被判出"的比例随斑块面积的变化，检验"小斑块是否根本不可学"这一说法。

用法：python r2_small_object_eval.py --exp <EXP> --config F1_farmland_focal --scope farmland
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.stdout.reconfigure(encoding="utf-8")

AREAS = [(1, 3), (4, 15), (16, 63), (64, 255), (256, 1024), (1025, 10 ** 9)]


def bucket(a):
    for lo, hi in AREAS:
        if lo <= a <= hi:
            return f"{lo}-{hi}" if hi < 10 ** 9 else f">{lo - 1}"
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--maps", default="full_train/maps/F1_farmland_focal")
    ap.add_argument("--config", default="F1_farmland_focal")
    ap.add_argument("--scope", default="farmland", choices=["farmland", "all"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    exp = Path(a.exp)
    base = exp / "03_结果" / "farmland_round2"
    maps = base / a.maps
    if not maps.exists():
        maps = base / "full_train_12ch" / "maps"
    ds = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    small = set()
    fm = base.parent / "mine_smallflood" / "fold_map_activation_balanced.csv"
    import pandas as pd
    ev_info = pd.read_csv(base.parent / "mine_smallflood" / "event_audit.csv") \
        if (base.parent / "mine_smallflood" / "event_audit.csv").exists() else None

    files = sorted(maps.glob("*.npz"))
    files = [f for f in files if not f.name.startswith("fold") or True]
    print(f"预测文件 {len(files)} 个（{a.config}）")

    rows = []
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            p = z["p"].astype(np.float32)
            event = str(z["event"])
        scene = f.stem.split("_", 1)[1]
        with np.load(ds / f"{scene}.npz", allow_pickle=True) as z:
            if a.scope == "farmland":
                y = z["label_farmland_train"] > 0
                m = z["farmland_eval_mask"] > 0
            else:
                y = z["label_water_all"] > 0
                m = z["eval_all_mask"] > 0
        lab = y & m
        if not lab.any():
            continue
        cc, n = ndi.label(lab, structure=np.ones((3, 3), bool))
        idx = np.arange(1, n + 1)
        cnt = np.bincount(cc.ravel(), minlength=n + 1)[1:]
        if len(cnt) == 0:
            continue
        psum = ndi.sum(p * (cc > 0), cc, idx) if False else np.bincount(cc.ravel(), weights=p.ravel(), minlength=n + 1)[1:]
        pmax = ndi.maximum(p, cc, idx)
        pgt = np.bincount(cc.ravel(), weights=(p > 0.5).astype(np.float32).ravel(), minlength=n + 1)[1:]
        for i in range(n):
            if cnt[i] < 1:
                continue
            rows.append(dict(scene=scene, event=event, area=int(cnt[i]),
                             pmean=float(psum[i] / cnt[i]), pmax=float(pmax[i]),
                             pfrac=float(pgt[i] / cnt[i])))

    if not rows:
        raise SystemExit("没有可用斑块")
    import pandas as pd
    df = pd.DataFrame(rows)
    df["bucket"] = df["area"].apply(bucket)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "objects.csv", index=False, encoding="utf-8-sig")

    # 全事件 vs 小洪水事件：直接由数据集标签算洪水占比（<1% 为小洪水事件）
    small_events = set()
    frac = {}
    for f in sorted(ds.glob("*.npz")):
        with np.load(f, allow_pickle=True) as z:
            y = z["label_water_all"] > 0
            m = z["eval_all_mask"] > 0
            ev = str(z["event"]) if "event" in z.files else f.stem.split("_")[0]
        frac[ev] = frac.get(ev, 0.0) + float(y.sum())
    tot = {}
    for f in sorted(ds.glob("*.npz")):
        with np.load(f, allow_pickle=True) as z:
            m = z["eval_all_mask"] > 0
            ev = str(z["event"]) if "event" in z.files else f.stem.split("_")[0]
        tot[ev] = tot.get(ev, 0.0) + float(m.sum())
    for ev in frac:
        if frac[ev] / max(tot.get(ev, 1.0), 1.0) < 0.01:
            small_events.add(ev)
    print(f"小洪水事件 {len(small_events)} / {len(frac)}")

    def summarize(d, tag):
        lines = [f"## {tag}（{len(d)} 个斑块）", ""]
        lines.append("| 面积段 | 斑块数 | 平均概率>0.3 | >0.5 | 最大概率>0.5 | 内部 50% 像元 >0.5 |")
        lines.append("|---|---|---|---|---|---|")
        for b in [f"{lo}-{hi}" if hi < 10 ** 9 else f">{lo-1}" for lo, hi in AREAS]:
            s = d[d.bucket == b]
            if len(s) == 0:
                continue
            lines.append(f"| {b} | {len(s)} | {(s.pmean>0.3).mean():.3f} | "
                         f"{(s.pmean>0.5).mean():.3f} | {(s.pmax>0.5).mean():.3f} | "
                         f"{(s.pfrac>0.5).mean():.3f} |")
        lines.append(f"| **全部** | {len(d)} | {(d.pmean>0.3).mean():.3f} | "
                     f"{(d.pmean>0.5).mean():.3f} | {(d.pmax>0.5).mean():.3f} | "
                     f"{(d.pfrac>0.5).mean():.3f} |")
        return "\n".join(lines)

    md = ["# 小洪水「地块级」检出可行性", "",
          f"配置 `{a.config}`，口径 `{a.scope}`。斑块 = 真实标签连通域（8 邻接）。",
          "**平均概率**是地块级证据（对单像元噪声不敏感）；**最大概率**是旧口径（宽松）。", ""]
    md.append(summarize(df, "全部事件"))
    md.append("")
    if small_events:
        d2 = df[df.event.isin(small_events)]
        md.append(summarize(d2, f"小洪水事件（洪水占比<1%，{len(small_events)} 个事件）"))
        md.append("")
    (out / "small_object_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("输出:", out)


if __name__ == "__main__":
    main()

