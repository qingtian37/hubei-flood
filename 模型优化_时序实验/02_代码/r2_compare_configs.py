"""横向比较不同训练预算/标签的模型在同一折上的表现，输出 CSV。

用法：python r2_compare_configs.py --fold 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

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
    raise RuntimeError("无法定位仓库根目录")


def metrics(tp, fp, fn, tn):
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "fpr": fp / max(fp + tn, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.60)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    exp = repo_root() / "模型优化_时序实验"
    lab = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    root = exp / "03_结果" / "farmland_round2"
    cands = [
        ("A0_raw_baseline(4ep8b)", root / "maps" / "A0_raw_baseline", "小预算消融"),
        ("B1_farmland_clean(4ep8b)", root / "maps" / "B1_farmland_clean", "小预算消融"),
        ("B2_farmland_clean_sample(4ep8b)", root / "maps" / "B2_farmland_clean_small_sample", "小预算消融"),
        ("F0_raw_focal(20ep)", root / "full_train" / "maps" / "F0_raw_focal", "真训练"),
        ("F1_farmland_focal(20ep)", root / "full_train" / "maps" / "F1_farmland_focal", "真训练"),
    ]
    rows = []
    for name, d, kind in cands:
        files = sorted(d.glob(f"fold{args.fold}_*.npz")) if d.exists() else []
        if not files:
            continue
        cf = [0, 0, 0, 0]
        ca = [0, 0, 0, 0]
        n = 0
        for f in files:
            scene = f.stem.split(f"fold{args.fold}_", 1)[1]
            lp = lab / f"{scene}.npz"
            if not lp.exists():
                continue
            with np.load(f) as z:
                p = z["p"].astype(np.float32)
            with np.load(lp) as z:
                yf, mf = z["label_farmland_train"], z["farmland_eval_mask"] > 0
                ya, ma = z["label_water_all"], z["eval_all_mask"] > 0
            pred = p >= args.thr
            yfv, yav = yf[mf] > 0, ya[ma] > 0
            pf, pa = pred[mf], pred[ma]
            cf[0] += int((yfv & pf).sum()); cf[1] += int((~yfv & pf).sum())
            cf[2] += int((yfv & ~pf).sum()); cf[3] += int((~yfv & ~pf).sum())
            ca[0] += int((yav & pa).sum()); ca[1] += int((~yav & pa).sum())
            ca[2] += int((yav & ~pa).sum()); ca[3] += int((~yav & ~pa).sum())
            n += 1
        mf_, ma_ = metrics(*cf), metrics(*ca)
        rows.append({"fold": args.fold, "config": name, "kind": kind, "scenes": n,
                     "farmland_f1": mf_["f1"], "farmland_precision": mf_["precision"],
                     "farmland_recall": mf_["recall"], "farmland_fpr": mf_["fpr"],
                     "all_f1": ma_["f1"], "all_recall": ma_["recall"]})
    df = pd.DataFrame(rows)
    out = root / "eval" / "budget_vs_label"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"fold{args.fold}_comparison.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"\n写出 {out / f'fold{args.fold}_comparison.csv'}")


if __name__ == "__main__":
    main()
