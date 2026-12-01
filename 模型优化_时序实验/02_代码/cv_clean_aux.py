"""清洗标签 + 永久水辅助头 + 小目标损失的 5 折筛选脚本。

用法示例：
  # 2 折基线：只用清洗标签
  python cv_clean_aux.py --folds 0,3 --tag clean_base
  # 2 折：清洗标签 + 永久水辅助头
  python cv_clean_aux.py --folds 0,3 --aux --tag clean_aux
  # 2 折：清洗标签 + 辅助头 + Focal（小目标）
  python cv_clean_aux.py --folds 0,3 --aux --focal --tag clean_aux_focal
  # 有效后跑 5 折
  python cv_clean_aux.py --folds 0,1,2,3,4 --aux --focal --tag clean_aux_focal_5f

评估同时报告：
  - 原始标签（与 0.3646 同口径，最重要）
  - 清洗标签（看标签噪声还剩多少）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "模型优化_时序实验"
BEST = ROOT / "最有效方案_冻结BN微调"
DATA = BEST / "03_数据包"
sys.path.insert(0, str(EXP / "02_代码"))
sys.path.insert(0, str(BEST / "04_代码"))

from train_temporal import (  # noqa: E402
    PATCH, Sen1AsTemporal, TemporalDS, load_init, load_json, metrics_at,
    predict, resolve, search_thr,
)
from data_global import group_split  # noqa: E402
from models import UNet  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def predict_main(model, ds, batch=16):
    """兼容 aux 模型：只取主头输出。"""
    model.eval()
    ps, ys, ws = [], [], []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=batch, shuffle=False):
            out = model(b["x"].to(DEVICE))
            if isinstance(out, tuple):
                out = out[0]
            ps.append(torch.sigmoid(out).squeeze(1).cpu().numpy().ravel())
            ys.append(b["y"].squeeze(1).numpy().ravel())
            ws.append(b["w"].squeeze(1).numpy().ravel())
    return np.concatenate(ps), np.concatenate(ys).astype(np.uint8), np.concatenate(ws)


def focal_bce(logits, target, weight, pos_weight, gamma=2.0, alpha=0.75):
    bce = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none",
        pos_weight=torch.tensor([pos_weight], dtype=logits.dtype, device=logits.device),
    )
    p = torch.sigmoid(logits)
    pt = p * target + (1.0 - p) * (1.0 - target)
    at = alpha * target + (1.0 - alpha) * (1.0 - target)
    loss = at * (1.0 - pt).pow(gamma) * bce
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


def dice_loss(logits, target, weight):
    p = torch.sigmoid(logits) * weight
    t = target * weight
    return 1.0 - (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,3")
    ap.add_argument("--aux", action="store_true")
    ap.add_argument("--focal", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pos-repeat", type=int, default=0,
                    help="含洪水 patch 额外重复次数，用于小目标过采样")
    ap.add_argument("--extra-manifest", default="",
                    help="额外训练 tile 的 manifest；只加入训练事件，测试集保持不变")
    ap.add_argument("--tag", default="clean_base")
    args = ap.parse_args()

    stats = load_json(DATA / "stats.json")
    mm = resolve(load_json(EXP / "01_数据" / "mmflood_temporal_clean_manifest.json")["recs"], ROOT)
    extra = []
    if args.extra_manifest:
        extra = resolve(load_json(EXP / args.extra_manifest)["recs"], ROOT)
        # EMSR502-3 是独立小洪水测试事件，不能进入训练
        extra = [r for r in extra if r["event"] != "EMSR502-3"]
        log(f"额外训练 tile：{len(extra)} 景；按折只加入训练事件")
    med8 = np.array([stats["mm"]["med"][0], stats["mm"]["med"][1]] * 4, np.float32)
    sc8 = np.array([stats["mm"]["scale"][0], stats["mm"]["scale"][1]] * 4, np.float32)

    sen = resolve(load_json(DATA / "manifest_sen1.json"), DATA)
    sp = group_split(sen, seed=7)
    med_s8 = stats["sen1"]["med"]
    sc_s8 = stats["sen1"]["scale"]

    events = sorted({r["event"] for r in mm})
    kf = KFold(n_splits=5, shuffle=True, random_state=7)
    folds = list(kf.split(events))
    wanted = [int(x) for x in args.folds.split(",") if x.strip()]

    out_dir = EXP / "04_权重" / "clean_aux"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    fold_rows = []

    for fi in wanted:
        tr_idx, te_idx = folds[fi]
        train_ev = {events[i] for i in tr_idx}
        test_ev = {events[i] for i in te_idx}
        tr_recs = [r for r in mm if r["event"] in train_ev]
        te_recs = [r for r in mm if r["event"] in test_ev]
        extra_tr = [r for r in extra if r["event"] in train_ev]
        tr_recs = tr_recs + extra_tr
        log(f"fold{fi}: 训练 {len(tr_recs)} 景（含额外 {len(extra_tr)}）/ 测试 {len(te_recs)} 景，测试事件 {sorted(test_ev)}")

        torch.manual_seed(fi)
        model = UNet(8, 24, aux=args.aux).to(DEVICE)
        load_init(model, DATA / "权重" / "multi_A_sen1.pt")
        if args.aux:
            with torch.no_grad():
                model.aux_head.weight.copy_(model.head.weight)
                model.aux_head.bias.copy_(model.head.bias)

        train_ds = TemporalDS(tr_recs, med8, sc8, PATCH, train=True, seed=fi, repeat=6,
                              label_key="label_clean", ignore_key="ignore_clean",
                              aux=args.aux, pos_repeat=args.pos_repeat)
        # 正类权重（按清洗标签统计）
        pos = tot = 0
        step = max(1, len(train_ds) // 300)
        for i in range(0, len(train_ds), step):
            _, y, ig = train_ds._scene(train_ds.index[i][0])
            yy, xx = train_ds.index[i][1], train_ds.index[i][2]
            yb = y[yy:yy + PATCH, xx:xx + PATCH]
            ib = ig[yy:yy + PATCH, xx:xx + PATCH]
            tot += int((ib == 0).sum())
            pos += int(((yb > 0) & (ib == 0)).sum())
        pw = min(max((tot - pos) / max(pos, 1), 1.0), 5.0)
        log(f"  pos_weight={pw:.2f}，训练 patch={len(train_ds)}")

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
        for ep in range(args.epochs):
            model.train()
            for m in model.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.eval()
            run = 0.0
            for b in loader:
                x = b["x"].to(DEVICE)
                y = b["y"].to(DEVICE)
                w = b["w"].to(DEVICE)
                opt.zero_grad()
                out = model(x)
                if args.aux:
                    main_logits, aux_logits = out
                else:
                    main_logits, aux_logits = out, None
                if args.focal:
                    main = focal_bce(main_logits, y, w, pw) + dice_loss(main_logits, y, w)
                else:
                    bce = F.binary_cross_entropy_with_logits(
                        main_logits, y, reduction="none",
                        pos_weight=torch.tensor([pw], device=DEVICE))
                    bce = (bce * w).sum() / w.sum().clamp(min=1.0)
                    main = bce + dice_loss(main_logits, y, w)
                loss = main
                if args.aux:
                    aw = b["aw"].to(DEVICE)
                    abce = F.binary_cross_entropy_with_logits(
                        aux_logits, b["a"].to(DEVICE), reduction="none")
                    abce = (abce * aw).sum() / aw.sum().clamp(min=1.0)
                    loss = main + 0.25 * abce
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                lv = float(loss.item())
                if not np.isfinite(lv):
                    raise RuntimeError(f"loss 非有限值：{lv}")
                run += lv
            log(f"  ep{ep + 1}/{args.epochs} loss={run / max(len(loader), 1):.4f}")

        weight_path = out_dir / f"fold{fi}_{args.tag}.pt"
        torch.save(model.state_dict(), weight_path)

        # 源阈值：每折在 Sen1 验证事件上重选
        pv, yv, wv = predict_main(model, Sen1AsTemporal(sp["val"], med_s8, sc_s8))
        src_thr = search_thr(pv, yv, wv)
        log(f"  fold{fi} 源阈值={src_thr:.2f}")

        fold_metrics = {"fold": fi, "source_thr": float(src_thr), "test_events": sorted(test_ev)}
        for label_name, lk, ik in [("original", "label", "ignore"),
                                   ("cleaned", "label_clean", "ignore_clean")]:
            buf_p, buf_y, buf_w = [], [], []
            for thr_name, thr in [("source", src_thr), ("fixed60", 0.60)]:
                tp = fp = fn = tn = 0.0
                for ev in sorted(test_ev):
                    recs = [r for r in te_recs if r["event"] == ev]
                    p, y, w = predict_main(model, TemporalDS(
                        recs, med8, sc8, PATCH, train=False,
                        label_key=lk, ignore_key=ik))
                    m = metrics_at(p, y, w, thr)
                    mmask = w > 0.5
                    pred = p[mmask] >= thr
                    true = y[mmask] > 0
                    tp += float((pred & true).sum())
                    fp += float((pred & ~true).sum())
                    fn += float((~pred & true).sum())
                    tn += float((~pred & ~true).sum())
                    all_rows.append({"fold": fi, "event": ev, "label": label_name,
                                     "threshold": thr_name, "thr": float(thr),
                                     "f1": m["f1"], "precision": m["precision"],
                                     "recall": m["recall"]})
                    if thr_name == "source":
                        buf_p.append(p); buf_y.append(y); buf_w.append(w)
                f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
                fold_metrics[f"{label_name}_{thr_name}_f1"] = float(f1)
                log(f"  {label_name:8s} {thr_name:7s} fold{fi} F1={f1:.4f}")
            # 测试折最优阈值：只作为上限参考，不用于选模型
            p_all = np.concatenate(buf_p); y_all = np.concatenate(buf_y); w_all = np.concatenate(buf_w)
            best_thr = search_thr(p_all, y_all, w_all)
            best_f1 = metrics_at(p_all, y_all, w_all, best_thr)["f1"]
            fold_metrics[f"{label_name}_best_thr"] = float(best_thr)
            fold_metrics[f"{label_name}_best_f1"] = float(best_f1)
            log(f"  {label_name:8s} best={best_thr:.2f} fold{fi} F1={best_f1:.4f}（上限参考）")
        fold_rows.append(fold_metrics)

    df = pd.DataFrame(all_rows)
    df.to_csv(EXP / "03_结果" / f"clean_aux_{args.tag}_逐事件.csv", index=False, encoding="utf-8-sig")

    summary = {}
    for label_name in ["original", "cleaned"]:
        for thr_name in ["source", "fixed60"]:
            vals = [r[f"{label_name}_{thr_name}_f1"] for r in fold_rows]
            summary[f"{label_name}_{thr_name}"] = {
                "fold_mean": float(np.mean(vals)),
                "fold_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
    result = {"config": vars(args), "folds": fold_rows, "summary": summary}
    (EXP / "03_结果" / f"clean_aux_{args.tag}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== 汇总（5 折口径：每折像素级 F1 再平均） ===")
    for k, v in summary.items():
        print(f"{k:18s}: {v['fold_mean']:.4f} ± {v['fold_std']:.4f}")


if __name__ == "__main__":
    main()

