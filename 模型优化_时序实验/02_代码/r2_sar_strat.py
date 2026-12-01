"""按 SAR 物理一致性分层评价小洪水：模型的提升落在"真水"上还是"噪声标签"上。

背景：小洪水事件的正类像元里，只有 31.7% 满足 VV<-15 dB、36.1% 满足 VH<-22 dB
（大洪水分别是 55.6% / 59.2%）。如果某个改动带来的增益主要来自"更像水的那部分正类"，
说明它学到的是物理水体；如果增益均摊到不像水的像元上，说明它只是在拟合标签噪声。

用法：
  python r2_sar_strat.py --exp <实验根> --maps-sub eval/_fold0cmp \
      --configs F0_raw_focal,new_tile_f1_e12,new_tile_12ch,new_tile_prior10,new_tile_combo14 \
      --out 03_结果/farmland_round2/eval/sar_strat
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

WATER_VV = -15.0
WATER_VH = -22.0
THR = 0.60


def load_root(exp: Path) -> Path:
    ds = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    if not ds.exists():
        raise SystemExit(f"找不到农田数据集：{ds}")
    return ds


def scene_arrays(ds_dir: Path, scene: str):
    p = ds_dir / f"{scene}.npz"
    with np.load(p, allow_pickle=True) as z:
        lab = np.asarray(z["label_water_all"]).astype(np.int8)
        ign = np.asarray(z["ignore_water_all"]).astype(bool)
        f = np.asarray(z["features"]).astype(np.float32)
    vv, vh = f[0], f[1]
    valid = ~ign
    sar = (vv < WATER_VV) & (vh < WATER_VH)
    return lab, valid, sar


def stats(p: np.ndarray, pos: np.ndarray, valid: np.ndarray):
    sel = valid
    pp = p[sel] >= THR
    yy = pos[sel]
    tp = float((pp & yy).sum())
    fp = float((pp & ~yy).sum())
    fn = float((~pp & yy).sum())
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(tp=tp, fp=fp, fn=fn, n_pos=float(yy.sum()),
                precision=prec, recall=rec, f1=f1,
                fpr=fp / max(float((~yy).sum()), 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--maps-sub", default="eval/_fold0cmp")
    ap.add_argument("--configs", default="F0_raw_focal,new_tile_f1_e12,new_tile_12ch,new_tile_prior10,new_tile_combo14")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    exp = Path(a.exp)
    ds_dir = load_root(exp)
    base = exp / "03_结果" / "farmland_round2" / a.maps_sub
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for cfg in a.configs.split(","):
        cfg = cfg.strip()
        mp = base / cfg
        files = sorted(mp.glob("*.npz")) if mp.exists() else []
        if not files:
            print(f"跳过（无预测）：{cfg}")
            continue
        acc = {"all": [], "sar": [], "nosar": []}
        for f in files:
            scene = f.name.split("_", 1)[1].rsplit(".npz", 1)[0]
            with np.load(f, allow_pickle=True) as z:
                p = np.asarray(z["p"]).astype(np.float32)
            lab, valid, sar = scene_arrays(ds_dir, scene)
            if p.shape != lab.shape:
                print(f"  形状不一致跳过 {scene}: {p.shape} vs {lab.shape}")
                continue
            pos_all = lab == 1
            pos_sar = pos_all & sar
            pos_nosar = pos_all & ~sar
            acc["all"].append(stats(p, pos_all, valid))
            acc["sar"].append(stats(p, pos_sar, valid))
            acc["nosar"].append(stats(p, pos_nosar, valid))
        if not acc["all"]:
            continue
        for scope, lst in acc.items():
            tp = sum(s["tp"] for s in lst)
            fp = sum(s["fp"] for s in lst)
            fn = sum(s["fn"] for s in lst)
            npos = sum(s["n_pos"] for s in lst)
            prec = tp / max(tp + fp, 1e-9)
            rec = tp / max(tp + fn, 1e-9)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            rows.append(dict(config=cfg, positive_set=scope, f1=f1, precision=prec,
                             recall=rec, n_pos=npos, tp=tp, fp=fp, fn=fn,
                             scenes=len(lst)))
        print(f"{cfg:20s} all_f1={rows[-3]['f1']:.4f} "
              f"sar_f1={rows[-2]['f1']:.4f} (n={rows[-2]['n_pos']:.0f}) "
              f"nosar_f1={rows[-1]['f1']:.4f} (n={rows[-1]['n_pos']:.0f})")

    csv_path = out / "sar_strat.csv"
    keys = ["config", "positive_set", "f1", "precision", "recall", "n_pos", "tp", "fp", "fn", "scenes"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    (out / "sar_strat.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写出:", csv_path)


if __name__ == "__main__":
    main()
