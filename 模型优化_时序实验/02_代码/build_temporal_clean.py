"""对 MMFlood 时序标签做保守清洗，生成训练用标签。

清洗规则：
1. 去掉小于 16 像素的孤立连通域，填补小于 16 像素的孔洞；
2. 若一景的“永久水体”比例不高（<=30%），把灾前一个月、灾前近邻、灾后
   三个时相都为水的像元从洪水正类中移除；
3. 永久水体比例高的场景不硬删，只把这些像元标成 ignore；
4. 事件期后向散射特别亮（> -6 dB）的标签像元标成 ignore，避免把明显
   不是水的像元当成洪水；
5. 无数据像元标成 ignore。

注意：原始 label 仍然保留，评估时可以同时看原始标签和清洗标签。
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from skimage.morphology import remove_small_holes, remove_small_objects

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "模型优化_时序实验"
SRC = EXP / "01_数据" / "mmflood_temporal_npz"
SRC_MAN = EXP / "01_数据" / "mmflood_temporal_manifest.json"
OUT = EXP / "01_数据" / "mmflood_temporal_clean_npz"
OUT_MAN = EXP / "01_数据" / "mmflood_temporal_clean_manifest.json"
STATS = EXP / "03_结果" / "label_cleaning_stats.csv"

SMALL = 16
PERM_THR = -15.0
BRIGHT = -6.0
NODATA = -35.0


def clean_one(z, scene: str):
    f = z["features"].astype(np.float32)
    lab = z["label"].astype(bool)
    orig_pos = int(lab.sum())

    # 1) 形态学清理
    clean = remove_small_objects(lab, min_size=SMALL, connectivity=2)
    clean = remove_small_holes(clean, area_threshold=SMALL, connectivity=2)
    removed_small = orig_pos - int(clean.sum())

    # 2) 永久水体
    pm = f[4] < PERM_THR
    pre = f[2] < PERM_THR
    post = f[6] < PERM_THR
    perm = pm & pre & post
    perm_frac = float((clean & perm).sum() / max(int(clean.sum()), 1))
    ignore = np.zeros_like(clean, dtype=np.uint8)
    removed_perm = 0
    perm_ignored = np.zeros_like(clean, dtype=bool)
    if perm_frac <= 0.30:
        removed_perm = int((clean & perm).sum())
        clean &= ~perm
    else:
        perm_ignored = clean & perm
        ignore |= perm_ignored.astype(np.uint8)

    # 3) 明显不像水的标签像元 + 无数据
    bright = clean & (f[0] > BRIGHT)
    ignore |= bright.astype(np.uint8)
    nodata = (f[0] <= NODATA) | (f[2] <= NODATA) | (f[4] <= NODATA) | (f[6] <= NODATA)
    ignore |= nodata.astype(np.uint8)

    clean = clean.astype(np.uint8)
    stats = {
        "scene": scene,
        "orig_pos": orig_pos,
        "clean_pos": int(clean.sum()),
        "removed_small": int(removed_small),
        "removed_perm": int(removed_perm),
        "ignored_perm": int(perm_ignored.sum()),
        "ignored_bright": int(bright.sum()),
        "ignored_nodata": int(nodata.sum()),
        "perm_frac": round(perm_frac, 4),
        "orig_frac": round(orig_pos / lab.size, 6),
        "clean_frac": round(float(clean.mean()), 6),
    }
    return clean, ignore, stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads(SRC_MAN.read_text(encoding="utf-8"))
    recs, stats = [], []
    for i, r in enumerate(man["recs"], 1):
        p = ROOT / r["path"]
        with np.load(p) as z:
            clean, ignore, st = clean_one(z, r["scene"])
            np.savez_compressed(
                OUT / p.name,
                features=z["features"],
                label=z["label"],
                ignore=z["ignore"],
                label_clean=clean,
                ignore_clean=ignore,
                meta=z["meta"],
            )
        recs.append({"path": str((OUT / p.name).relative_to(ROOT)),
                     "domain": r.get("domain", "mmflood"),
                     "scene": r["scene"], "event": r["event"]})
        stats.append(st)
        if i % 10 == 0 or i == len(man["recs"]):
            print(f"  {i}/{len(man['recs'])}", flush=True)

    OUT_MAN.write_text(json.dumps({"recs": recs, "skipped": man.get("skipped", [])},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    import pandas as pd
    df = pd.DataFrame(stats)
    df.to_csv(STATS, index=False, encoding="utf-8-sig")
    print(f"完成 {len(recs)} 景")
    print(df[["orig_pos", "clean_pos", "removed_small", "removed_perm",
              "ignored_perm", "ignored_bright"]].sum().to_string())
    print("perm_frac>0.3 场景:", int((df["perm_frac"] > 0.30).sum()))


if __name__ == "__main__":
    main()

