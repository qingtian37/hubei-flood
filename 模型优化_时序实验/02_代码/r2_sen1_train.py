"""线 A：用 Sen1Floods11 手工干净标签验证「0.32~0.35 是标签天花板」的假设。

协议（尽量与 MMFlood 侧对齐）：
  * 结构：同一 UNet（base=24），仅 in_ch 由 8 降为 2（Sen1Floods11 只有单期 SAR）
  * 损失：同一 focal loss + 正类权重上限
  * 预算：同一 20 epoch / batch 8 / AdamW 1e-4 / cosine
  * 划分：留区域（leave-region-out），fold0 = Bolivia + Ghana（官方 blind test 区）
  * 指标：水体 F1 / precision / recall / 误报率（与 MMFlood 侧同定义）

用法：
  python r2_sen1_train.py --exp <EXP> --build
  python r2_sen1_train.py --exp <EXP> --train --epochs 20 --threads 8
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import zlib
from dataclasses import dataclass

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

CACHE_NAME = "sen1_cache"


# ---------------------------------------------------------------- 缓存构建
def build_cache(exp: str) -> None:
    import glob
    import rasterio

    root = os.path.join(exp, "01_数据", "sen1floods11")
    out = os.path.join(exp, "01_数据", "sen1floods11_work")
    os.makedirs(out, exist_ok=True)

    s1 = sorted(glob.glob(os.path.join(root, "S1Hand", "*_S1Hand.tif")))
    recs = []
    for i, p in enumerate(s1):
        name = os.path.basename(p)[: -len("_S1Hand.tif")]
        lp = os.path.join(root, "LabelHand", f"{name}_LabelHand.tif")
        if not os.path.exists(lp):
            continue
        with rasterio.open(p) as ds:
            a = ds.read().astype(np.float32)
        with rasterio.open(lp) as ds:
            lab = ds.read(1)
        if a.shape[1] != 512 or a.shape[2] != 512:
            continue
        if lab.shape != (512, 512):
            continue
        fin = np.isfinite(a)
        if fin.mean() < 0.5:
            continue  # 下载残缺
        a = np.where(fin, a, np.nan)
        recs.append((name, name.split("_")[0], int((lab == 1).sum()), int((lab == 0).sum())))

    n = len(recs)
    print(f"可用 chip: {n}")
    arr = np.zeros((n, 2, 512, 512), np.float16)
    lab_arr = np.full((n, 512, 512), -1, np.int8)
    for i, (name, _reg, _p, _q) in enumerate(recs):
        p = os.path.join(root, "S1Hand", f"{name}_S1Hand.tif")
        lp = os.path.join(root, "LabelHand", f"{name}_LabelHand.tif")
        with rasterio.open(p) as ds:
            a = ds.read().astype(np.float32)
        with rasterio.open(lp) as ds:
            lab = ds.read(1)
        arr[i] = np.where(np.isfinite(a), a, np.nan).astype(np.float16)
        lab_arr[i] = lab.astype(np.int8)
        if (i + 1) % 100 == 0:
            print(f"  读取 {i+1}/{n}")

    np.save(os.path.join(out, f"{CACHE_NAME}.npy"), arr)
    np.save(os.path.join(out, f"{CACHE_NAME}_label.npy"), lab_arr)
    with open(os.path.join(out, f"{CACHE_NAME}_index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["idx", "name", "region", "pos_px", "neg_px"])
        for i, r in enumerate(recs):
            w.writerow([i, *r])
    # 归一化统计（dB 域）
    vals = arr.reshape(n, 2, -1).astype(np.float32)
    med = [float(np.nanmedian(vals[:, c])) for c in range(2)]
    std = [float(np.nanmedian(np.abs(vals[:, c] - med[c]))) * 1.4826 for c in range(2)]
    meta = {"n": n, "med_db": med, "scale_db": std, "note": "dB 域，随 Sen1Floods11 S1Hand 原始单位"}
    with open(os.path.join(out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("归一化:", meta)
    print("缓存目录:", out)


# ---------------------------------------------------------------- 数据
class Sen1:
    def __init__(self, exp, idx, med, scale, patch=256):
        work = os.path.join(exp, "01_数据", "sen1floods11_work")
        self.x = np.load(os.path.join(work, f"{CACHE_NAME}.npy"), mmap_mode="r")
        self.y = np.load(os.path.join(work, f"{CACHE_NAME}_label.npy"), mmap_mode="r")
        self.idx = np.asarray(idx)
        self.med = np.asarray(med, np.float32).reshape(2, 1, 1)
        self.scale = np.asarray(scale, np.float32).reshape(2, 1, 1)
        self.patch = patch
        self.rng = np.random.default_rng(0)

    def __len__(self):
        return len(self.idx)

    def sample(self, batch, rng=None, train=True):
        rng = rng or self.rng
        B, P = batch, self.patch
        xb = np.zeros((B, 2, P, P), np.float32)
        yb = np.zeros((B, P, P), np.float32)
        mb = np.zeros((B, P, P), np.float32)
        for b in range(B):
            i = int(self.idx[rng.integers(len(self.idx))])
            a = self.x[i].astype(np.float32)       # 2,512,512
            l = self.y[i].astype(np.int16)
            if train:
                r0 = int(rng.integers(0, 512 - P + 1))
                c0 = int(rng.integers(0, 512 - P + 1))
            else:
                r0 = c0 = (512 - P) // 2
            a = a[:, r0:r0 + P, c0:c0 + P]
            l = l[r0:r0 + P, c0:c0 + P]
            if train and rng.random() < 0.5:
                a = a[:, :, ::-1].copy()
                l = l[:, ::-1].copy()
            if train and rng.random() < 0.5:
                a = a[:, ::-1, :].copy()
                l = l[::-1, :].copy()
            ok = np.isfinite(a)
            a = np.where(ok, a, self.med)
            xb[b] = (a - self.med) / self.scale
            yb[b] = (l == 1).astype(np.float32)
            mb[b] = (l >= 0).astype(np.float32)
        return xb, yb, mb


def split_regions(exp, holdout=("Bolivia", "Ghana")):
    import pandas as pd

    work = os.path.join(exp, "01_数据", "sen1floods11_work")
    df = pd.read_csv(os.path.join(work, f"{CACHE_NAME}_index.csv"))
    te = df[df["region"].isin(holdout)]["idx"].values
    tr = df[~df["region"].isin(holdout)]["idx"].values
    return tr, te, df


# ---------------------------------------------------------------- 训练
def focal_loss(logits, target, mask, alpha=0.25, gamma=2.0, pos_weight=5.0):
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, p, 1 - p)
    w = torch.where(target > 0.5, torch.full_like(p, pos_weight), torch.ones_like(p))
    loss = (w * (1 - pt) ** gamma * bce * mask).sum() / mask.sum().clamp_min(1)
    return loss


def make_model(in_ch=2, base=24):
    return None  # 保留占位，实际模型由 train() 导入


def train(exp, epochs=20, batch=8, threads=8, lr=1e-4, out_sub="aligned"):
    import torch

    torch.set_num_threads(threads)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    # r2_ablation 在导入期就解析仓库根目录，必须先设置
    os.environ.setdefault("FARMLAND_ROOT", os.path.dirname(exp))
    from r2_ablation import UNet  # 与 MMFlood 侧同一实现

    work = os.path.join(exp, "01_数据", "sen1floods11_work")
    with open(os.path.join(work, "stats.json"), encoding="utf-8") as f:
        meta = json.load(f)
    tr_idx, te_idx, df = split_regions(exp)
    print(f"训练 chip {len(tr_idx)} / 测试 chip {len(te_idx)}（留出 Bolivia+Ghana）")

    model = UNet(in_ch=2, base=24)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, int(np.ceil(len(tr_idx) * 2 / batch)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)

    tr = Sen1(exp, tr_idx, meta["med_db"], meta["scale_db"])
    te = Sen1(exp, te_idx, meta["med_db"], meta["scale_db"])
    rng = np.random.default_rng(7)

    outdir = os.path.join(exp, "03_结果", "farmland_round2", "sen1_line_a")
    os.makedirs(outdir, exist_ok=True)
    best = -1.0
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        t0 = time.time()
        for _ in range(steps):
            xb, yb, mb = tr.sample(batch, rng, train=True)
            x = torch.from_numpy(xb)
            y = torch.from_numpy(yb)
            m = torch.from_numpy(mb)
            logits = model(x)[:, 0]
            loss = focal_loss(logits, y, m)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
        # 评估
        model.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for _ in range(max(4, len(te_idx) // 4)):
                xb, yb, mb = te.sample(4, rng, train=False)
                x = torch.from_numpy(xb)
                prob = torch.sigmoid(model(x)[:, 0]).numpy()
                pred = (prob > 0.5) & (mb > 0.5)
                t = (yb > 0.5) & (mb > 0.5)
                tp += int((pred & t).sum()); fp += int((pred & ~t & (mb > 0.5)).sum())
                fn += int((~pred & t).sum()); tn += int((~pred & ~t & (mb > 0.5)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        hist.append(dict(epoch=ep + 1, loss=tot / steps, f1=f1, precision=prec, recall=rec, fpr=fpr))
        print(f"ep{ep+1:03d} loss={tot/steps:.4f} F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} ({time.time()-t0:.0f}s)")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), os.path.join(outdir, "best.pt"))

    torch.save(model.state_dict(), os.path.join(outdir, "last.pt"))
    with open(os.path.join(outdir, "sen1_line_a_history.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader(); w.writerows(hist)
    summary = dict(best_f1=best, final=hist[-1], epochs=epochs, n_train=len(tr_idx), n_test=len(te_idx),
                   holdout=("Bolivia", "Ghana"), note="Sen1Floods11 手工标签，留区域测试")
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n最佳 F1:", round(best, 4))
    print("输出:", outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    if a.build:
        build_cache(a.exp)
    if a.train:
        train(a.exp, epochs=a.epochs, batch=a.batch, threads=a.threads)


if __name__ == "__main__":
    main()
