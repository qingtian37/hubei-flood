"""真正训练（不再是小预算消融）：全 epoch、Focal、小洪水中心采样、余弦退火。

背景：前两步的 4 epochs × 8 batches 只用于同口径公平比较，远未收敛。本脚本训练一个
"真正训练出来的"模型，用来说明在同等数据下农田标签清洗能做到什么、以及小洪水能检到什么程度。

配置（两两对照，唯一差别是训练标签）：
  F0_raw_focal        原始 label/ignore + Focal + 小洪水采样
  F1_farmland_focal   第二轮 farmland 标签 + Focal + 小洪水采样
训练：全 epoch、batch 16、patch 192、AdamW(1e-4)、余弦退火、BN 冻结、multi_A_sen1 初始化。
划分：single = 复用 fold0 的留出集（18 景）；5fold = 第一轮冻结五折。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_ablation as RA  # noqa: E402
from r2_ablation import (PatchDS, SceneBatchSampler, UNet, load_init, compute_loss,  # noqa: E402
                         estimate_pos_weight, infer_scene)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIGS = {
    "F0_raw_focal": {"manifest": "mmflood_temporal_manifest.json",
                     "label": "label", "ignore": "ignore"},
    "F1_farmland_focal": {"manifest": "mmflood_temporal_farmland_manifest.json",
                          "label": "label_farmland_train",
                          "ignore": "ignore_farmland_train"},
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def train(name, cfg, fold, train_recs, med, scale, args, out_root):
    wdir = out_root / "weights"
    mdir = out_root / "maps" / name
    wdir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    weight = wdir / f"fold{fold}_{name}.pt"
    seed = args.seed * 100 + fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = PatchDS(train_recs, med, scale, args.patch, True, seed, args.repeat,
                 cfg["label"], cfg["ignore"], small_sample=True)
    pw = estimate_pos_weight(ds)
    pw = min(pw, args.pos_weight_cap)
    log(f"{name} fold{fold}: scenes={len(train_recs)} patches={len(ds)} "
        f"extra_centers={ds.extra_centers} pos_weight={pw:.2f} epochs={args.epochs} "
        f"steps/epoch≈{math.ceil(len(ds)/args.batch)}")
    model = UNet(8, args.base).to(DEVICE)
    load_init(model, RA.BEST / "03_数据包" / "权重" / "multi_A_sen1.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = math.ceil(len(ds) / args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps,
                                                       eta_min=args.lr * 0.05)
    loader = DataLoader(ds, batch_sampler=SceneBatchSampler(ds.index, args.batch, seed),
                        num_workers=0)
    step = 0
    start = time.time()
    for ep in range(args.epochs):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        run = 0.0
        nb = 0
        for b in loader:
            x, y, w = b["x"].to(DEVICE), b["y"].to(DEVICE), b["w"].to(DEVICE)
            opt.zero_grad()
            loss = compute_loss(model(x), y, w, pw, focal=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            lv = float(loss.item())
            if not np.isfinite(lv):
                raise RuntimeError(f"非有限损失 {name} fold{fold} ep{ep+1}")
            run += lv
            nb += 1
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            log(f"{name} fold{fold} ep{ep+1}/{args.epochs}: loss={run/max(nb,1):.5f} "
                f"lr={sched.get_last_lr()[0]:.2e} elapsed={(time.time()-start)/60:.1f}min")
            if args.save_checkpoints:
                torch.save(model.state_dict(), wdir / f"fold{fold}_{name}_ep{ep+1}.pt")
    torch.save(model.state_dict(), weight)
    (wdir / f"fold{fold}_{name}.json").write_text(json.dumps(
        {"experiment": name, "fold": fold, "seed": seed, "epochs": args.epochs,
         "batch": args.batch, "patch": args.patch, "lr": args.lr, "base": args.base,
         "focal": True, "small_sample": True, "pos_weight": pw,
         "patches": len(ds), "train_scenes": len(train_recs),
         "train_seconds": time.time() - start}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return weight


def infer(name, fold, weight, test_recs, med, scale, args, out_root):
    mdir = out_root / "maps" / name
    model = UNet(8, args.base).to(DEVICE)
    model.load_state_dict(torch.load(weight, map_location=DEVICE))
    model.eval()
    start = time.time()
    for i, r in enumerate(test_recs, 1):
        scene = Path(r["path"]).stem
        out_path = mdir / f"fold{fold}_{scene}.npz"
        if args.resume and out_path.exists():
            continue
        with np.load(r["path"], allow_pickle=True) as z:
            f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0,
                              neginf=-40.0)
        p = infer_scene(model, f, med, scale, args.patch, args.stride, args.batch)
        np.savez_compressed(out_path, p=p, scene=scene, event=r["event"], fold=fold)
        log(f"{name} fold{fold}: 推理 {i}/{len(test_recs)} {scene}")
    log(f"{name} fold{fold}: 推理完成 {(time.time()-start)/60:.1f}min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "5fold"], default="single")
    ap.add_argument("--folds", default="", help="指定折，如 1,2,3,4；留空按 mode 决定")
    ap.add_argument("--only-configs", default="", help="只跑指定配置，逗号分隔")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--pos-weight-cap", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save-checkpoints", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    out_root = RA.EXP / "03_结果" / "farmland_round2" / "full_train"
    out_root.mkdir(parents=True, exist_ok=True)
    stats = json.loads((RA.BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    med = np.array([stats["mm"]["med"][0], stats["mm"]["med"][1]] * 4, np.float32)[:, None, None]
    scale = np.array([stats["mm"]["scale"][0], stats["mm"]["scale"][1]] * 4,
                     np.float32)[:, None, None]
    raw = RA.load_recs("mmflood_temporal_manifest.json")
    folds, _ = RA.load_folds(raw)
    names = list(CONFIGS)
    if args.only_configs:
        names = [n for n in args.only_configs.split(",") if n in CONFIGS]
    fl = [int(x) for x in args.folds.split(",")] if args.folds else \
        ([0] if args.mode == "single" else [0, 1, 2, 3, 4])
    (out_root / "run_config.json").write_text(json.dumps({
        "mode": args.mode, "epochs": args.epochs, "base": args.base, "lr": args.lr,
        "focal": True, "small_sample": True, "pos_weight_cap": args.pos_weight_cap,
        "configs": names, "device": str(DEVICE)}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    for name in names:
        cfg = CONFIGS[name]
        recs = RA.load_recs(cfg["manifest"])
        for fold in fl:
            test_events = folds[fold]
            train_recs = [r for r in recs if r["event"] not in test_events]
            test_recs = [r for r in recs if r["event"] in test_events]
            log(f"===== {name} fold{fold}: train={len(train_recs)} test={len(test_recs)} =====")
            w = train(name, cfg, fold, train_recs, med, scale, args, out_root)
            infer(name, fold, w, test_recs, med, scale, args, out_root)
    log("完成")


if __name__ == "__main__":
    main()
