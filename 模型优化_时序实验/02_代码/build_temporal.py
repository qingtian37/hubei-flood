"""把 MMFlood 从“灾前+灾后 2 期”扩展为“4 期”时序数据。

4 期：灾前约 1 个月、灾前 6–12 天、洪峰、洪峰后约 6 天。
通道顺序（8 通道）：
  0 event VV
  1 event VH
  2 pre_event VV
  3 pre_event VH
  4 pre_month VV
  5 pre_month VH
  6 post_event VV
  7 post_event VH

事件期 VV/VH 放最前面，是为了让源域 A 权重的前两个输入通道可以直接复用。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
MM = ROOT / "data" / "extra_floods" / "mm"
OUT = ROOT / "模型优化_时序实验" / "01_数据" / "mmflood_temporal_npz"
MANIFEST = ROOT / "模型优化_时序实验" / "01_数据" / "mmflood_temporal_manifest.json"


def to_db(v):
    v = np.nan_to_num(v, nan=1e-4, posinf=1e-4, neginf=1e-4)
    return (10.0 * np.log10(np.maximum(v, 1e-4))).astype(np.float32)


def date_of(p: Path) -> str:
    m = re.search(r"(\d{8})T\d{6}", p.stem)
    return m.group(1) if m else p.stem


def days_between(a: Path, b: Path) -> int:
    try:
        fmt = "%Y%m%d"
        return (datetime.strptime(date_of(b), fmt) - datetime.strptime(date_of(a), fmt)).days
    except Exception:
        return 999


def load_tif(p: Path, shape):
    with rasterio.open(p) as ds:
        a = ds.read().astype(np.float32)
    v = to_db(a)
    h, w = shape
    return v[:, :h, :w]


def pick_pre(imgs, best_i, shape):
    cands = []
    for j in range(max(0, best_i - 4), best_i):
        d = days_between(imgs[j], imgs[best_i])
        with rasterio.open(imgs[j]) as ds:
            vv = to_db(ds.read(1))
        wf = float((vv < -15.0).mean())
        cands.append((j, d, wf))
    good = [c for c in cands if 6 <= c[1] <= 12]
    if good:
        return min(good, key=lambda c: c[2])
    return min(cands, key=lambda c: (abs(c[1] - 9), c[2]))


def pick_near(imgs, best_i, target, before=True):
    """在事件前/后找最接近 target 天的一期。"""
    cands = []
    rng = range(0, best_i) if before else range(best_i + 1, len(imgs))
    for j in rng:
        d = days_between(imgs[j], imgs[best_i])
        cands.append((j, d))
    if not cands:
        return best_i, 0
    return min(cands, key=lambda c: abs(c[1] - target))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((ROOT / "data" / "mmflood_manifest.json").read_text(encoding="utf-8"))
    recs_old = old["recs"] if isinstance(old, dict) else old

    recs, skipped = [], []
    for k, r in enumerate(recs_old, 1):
        event, scene = r["event"], r["scene"]
        tile = scene.split("_", 1)[1]
        s1_dir = MM / event / "s1" / tile
        mask_p = MM / event / "mask" / f"{tile}.tif"
        imgs = sorted(s1_dir.glob("*.tif"))
        if not imgs or not mask_p.exists():
            skipped.append(scene)
            continue

        with rasterio.open(mask_p) as ds:
            mask = ds.read(1)
        shape = mask.shape

        best_i, best_score = -1, -1e9
        for i, p in enumerate(imgs):
            with rasterio.open(p) as ds:
                vv = to_db(ds.read(1))
            h, w = min(vv.shape[0], shape[0]), min(vv.shape[1], shape[1])
            m = mask[:h, :w] > 0.5
            v = vv[:h, :w]
            if m.sum() < 20 or (~m).sum() < 20:
                continue
            score = float(np.median(v[~m]) - np.median(v[m]))
            if score > best_score:
                best_score, best_i = score, i
        if best_i < 0:
            skipped.append(f"{scene}(无有效时相)")
            continue

        pre_i, pre_days, pre_wf = pick_pre(imgs, best_i, shape)
        pre_month_i, pre_month_days = pick_near(imgs, best_i, 30, before=True)
        post_i, post_days = pick_near(imgs, best_i, 6, before=False)

        # 避免 pre_month 与 pre_event 完全重复
        if pre_month_i == pre_i and pre_i > 0:
            pre_month_i = pre_i - 1
            pre_month_days = days_between(imgs[pre_month_i], imgs[best_i])

        packs = {
            "event": load_tif(imgs[best_i], shape),
            "pre_event": load_tif(imgs[pre_i], shape),
            "pre_month": load_tif(imgs[pre_month_i], shape),
            "post_event": load_tif(imgs[post_i], shape),
        }
        feats = np.stack([
            packs["event"][0], packs["event"][1],
            packs["pre_event"][0], packs["pre_event"][1],
            packs["pre_month"][0], packs["pre_month"][1],
            packs["post_event"][0], packs["post_event"][1],
        ]).astype(np.float16)

        name = scene
        np.savez_compressed(
            OUT / f"{name}.npz",
            features=feats,
            label=(mask[:shape[0], :shape[1]] > 0.5).astype(np.uint8),
            ignore=np.zeros(shape, np.uint8),
            meta=np.array(json.dumps({
                "scene": name, "event": event,
                "event_date": date_of(imgs[best_i]),
                "pre_event_date": date_of(imgs[pre_i]),
                "pre_month_date": date_of(imgs[pre_month_i]),
                "post_event_date": date_of(imgs[post_i]),
                "pre_days": pre_days, "pre_month_days": pre_month_days,
                "post_days": post_days, "pre_water_frac": round(pre_wf, 4),
                "score_db": round(best_score, 2),
            }, ensure_ascii=False), dtype="U768"),
        )
        recs.append({"path": str((OUT / f"{name}.npz").relative_to(ROOT)),
                     "domain": "mmflood", "scene": name, "event": event})
        if k % 10 == 0 or k == len(recs_old):
            print(f"  {k}/{len(recs_old)}", flush=True)

    MANIFEST.write_text(json.dumps({"recs": recs, "skipped": skipped},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {len(recs)} 景，跳过 {len(skipped)}")


if __name__ == "__main__":
    main()

