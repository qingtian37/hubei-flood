"""把本工作的结果换算成另一套通用协议（事件级 pooled / LOEO / 误报预算 / 洪水占比分层）的指标，便于横向比较。

对齐的四个指标族：
  1. 事件级 pooled F1@0.60：逐事件合并 TP/FP/FN 算 F1，再在事件上平均；
  2. LOEO：留一事件，用其余事件的合并 PR 曲线选最优阈值，再在该事件上算 F1，最后平均；
  3. 误报预算：把该事件 FPR 锁定在 0.25% / 0.50% 下的 F1；
  4. 分层：按事件洪水像元比例 <1% / 1-3% / 3-10% / >10%。

实现：逐景把 (概率, 标签) 投到 256 桶直方图，事件内相加；所有阈值指标都从直方图精确导出。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

NB = 256
THR_GRID = np.arange(NB) / (NB - 1)


def scene_hist(p: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """返回 (2, NB)：行0=负类计数，行1=正类计数。"""
    pv = p[m]
    yv = y[m].astype(bool)
    b = np.clip((pv * (NB - 1)).round().astype(np.int32), 0, NB - 1)
    h = np.zeros((2, NB), np.int64)
    np.add.at(h[0], b[~yv], 1)
    np.add.at(h[1], b[yv], 1)
    return h


def f1_from_hist(h: np.ndarray, thr: float) -> tuple[float, float, float, float, float]:
    """阈值 thr（含）以上判正。返回 f1, precision, recall, fpr, tp。"""
    k = int(np.searchsorted(THR_GRID, thr, side="left"))
    k = max(0, min(k, NB))
    tp = h[1, k:].sum()
    fp = h[0, k:].sum()
    fn = h[1, :k].sum()
    tn = h[0, :k].sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    fpr = fp / max(fp + tn, 1)
    return float(f1), float(prec), float(rec), float(fpr), float(tp)


def best_f1_threshold(h: np.ndarray, fpr_budget: float | None = None) -> float:
    best, bt = -1.0, 0.6
    for t in THR_GRID:
        f1, _, _, fpr, _ = f1_from_hist(h, t)
        if fpr_budget is not None and fpr > fpr_budget:
            continue
        if f1 > best:
            best, bt = f1, float(t)
    return bt


def load_events(maps_dir: Path, ds_dir: Path, scope: str) -> dict[str, np.ndarray]:
    """按事件累加直方图。scope: 'all' 或 'farmland'。"""
    ev: dict[str, np.ndarray] = {}
    ev_fold: dict[str, str] = {}
    files = sorted(maps_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"没有预测文件：{maps_dir}")
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            p = z["p"].astype(np.float32)
            event = str(z["event"])
        scene = f.stem.split("_", 1)[1]
        ds = ds_dir / f"{scene}.npz"
        with np.load(ds, allow_pickle=True) as z:
            if scope == "all":
                y = z["label_water_all"]
                m = z["eval_all_mask"] > 0
            else:
                y = z["label_farmland_train"]
                m = z["farmland_eval_mask"] > 0
        if p.shape != y.shape:
            raise SystemExit(f"形状不一致 {f.name}: {p.shape} vs {y.shape}")
        h = scene_hist(p, y, m)
        ev[event] = h if event not in ev else ev[event] + h
        ev_fold[event] = f.stem.split("_", 1)[0]
    return ev, ev_fold


def evaluate(ev: dict[str, np.ndarray], label: str) -> dict:
    events = sorted(ev)
    rows = []
    pooled = sum(ev[e] for e in events)

    # 1) 事件级 pooled F1@0.60
    f1s = []
    for e in events:
        f1, pr, rc, fpr, tp = f1_from_hist(ev[e], 0.60)
        n_pos = ev[e][1].sum()
        n_all = ev[e].sum()
        f1s.append((e, f1, pr, rc, fpr, int(tp), int(n_pos), n_pos / max(n_all, 1)))
    macro = float(np.mean([r[1] for r in f1s]))
    glob = f1_from_hist(pooled, 0.60)

    # 2) LOEO：两种汇总方式
    #    a) macro：逐事件 F1 再平均（严格）
    #    b) global：逐事件用他事件选出的阈值，把所有事件的 TP/FP/FN 合并算一个 F1
    loeo = []
    g_tp = g_fp = g_fn = 0.0
    for e in events:
        others = sum(ev[o] for o in events if o != e)
        t = best_f1_threshold(others)
        f1, pr, rc, fpr, tp = f1_from_hist(ev[e], t)
        loeo.append(f1)
        k = int(np.searchsorted(THR_GRID, t, side="left"))
        k = max(0, min(k, NB))
        g_tp += ev[e][1, k:].sum()
        g_fp += ev[e][0, k:].sum()
        g_fn += ev[e][1, :k].sum()
    loeo_global = 2 * g_tp / max(2 * g_tp + g_fp + g_fn, 1e-12)

    # 3) 误报预算
    bud = {}
    for b in (0.0025, 0.0050):
        vals = []
        for e in events:
            t = best_f1_threshold(ev[e], fpr_budget=b)
            f1, *_ = f1_from_hist(ev[e], t)
            vals.append(f1)
        bud[b] = float(np.mean(vals))

    # 4) 分层（按事件洪水像元比例）
    strata = {"<1%": [], "1-3%": [], "3-10%": [], ">10%": []}
    for e, f1, *_rest, frac in [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])
                                for r in f1s]:
        if frac < 0.01:
            strata["<1%"].append(f1)
        elif frac < 0.03:
            strata["1-3%"].append(f1)
        elif frac < 0.10:
            strata["3-10%"].append(f1)
        else:
            strata[">10%"].append(f1)

    # 全事件一个阈值的最优（参考）
    t_best = best_f1_threshold(pooled)
    f1_best = f1_from_hist(pooled, t_best)[0]

    return {
        "label": label,
        "n_events": len(events),
        "macro_f1@0.60": macro,
        "pooled_f1@0.60": float(glob[0]),
        "pooled_precision@0.60": float(glob[1]),
        "pooled_recall@0.60": float(glob[2]),
        "pooled_fpr@0.60": float(glob[3]),
        "LOEO_macro": float(np.mean(loeo)),
        "LOEO_global": float(loeo_global),
        "f1@fpr0.25%": bud[0.0025],
        "f1@fpr0.50%": bud[0.0050],
        "strata:<1%": float(np.mean(strata["<1%"])) if strata["<1%"] else float("nan"),
        "strata:1-3%": float(np.mean(strata["1-3%"])) if strata["1-3%"] else float("nan"),
        "strata:3-10%": float(np.mean(strata["3-10%"])) if strata["3-10%"] else float("nan"),
        "strata:>10%": float(np.mean(strata[">10%"])) if strata[">10%"] else float("nan"),
        "n_events_<1%": len(strata["<1%"]),
        "pooled_f1@best_thr": f1_best,
        "best_thr": float(t_best),
        "per_event": [
            {"event": r[0], "f1@0.60": r[1], "precision": r[2], "recall": r[3],
             "fpr": r[4], "tp": r[5], "n_pos": r[6], "pos_frac": r[7]}
            for r in f1s
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--configs", default="F0_raw_focal,F1_farmland_focal")
    ap.add_argument("--maps-sub", default="full_train/maps")
    ap.add_argument("--dataset", default="mmflood_temporal_farmland_npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    exp = Path(a.exp)
    ds_dir = exp / "01_数据" / a.dataset
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for cfg in a.configs.split(","):
        mp = exp / "03_结果" / "farmland_round2" / a.maps_sub / cfg
        if not mp.exists():
            print("缺预测目录，跳过:", mp)
            continue
        for scope in ("all", "farmland"):
            ev, _ = load_events(mp, ds_dir, scope)
            res = evaluate(ev, f"{cfg}|{scope}")
            all_rows.append(res)
            print(f"{cfg:>.20s} {scope:9s} "
                  f"macro@0.60={res['macro_f1@0.60']:.4f} pooled@0.60={res['pooled_f1@0.60']:.4f} "
                  f"LOEO={res['LOEO_macro']:.4f}/{res['LOEO_global']:.4f} "
                  f"fpr25={res['f1@fpr0.25%']:.4f} "
                  f"fpr50={res['f1@fpr0.50%']:.4f} <1%={res['strata:<1%']:.3f}",
                  flush=True)

    flat = [{k: v for k, v in r.items() if k != "per_event"} for r in all_rows]
    pd.DataFrame(flat).to_csv(out / "aligned_metrics.csv", index=False, encoding="utf-8-sig")
    for r in all_rows:
        tag = r["label"].replace("|", "_")
        pd.DataFrame(r["per_event"]).to_csv(out / f"per_event_{tag}.csv",
                                            index=False, encoding="utf-8-sig")
    (out / "protocol.json").write_text(json.dumps({
        "bins": NB,
        "fixed_threshold": 0.60,
        "loco": "留一事件，其余事件合并直方图选 F1 最优阈值",
        "fpr_budget": [0.0025, 0.005],
        "strata": ["<1%", "1-3%", "3-10%", ">10%"],
        "scopes": {"all": "label_water_all + eval_all_mask",
                   "farmland": "label_farmland_train + farmland_eval_mask"},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("写出:", out / "aligned_metrics.csv", flush=True)


if __name__ == "__main__":
    main()

