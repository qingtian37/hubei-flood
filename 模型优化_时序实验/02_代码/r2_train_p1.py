"""P1 小洪水专项：正样本块过采样（positive-patch oversampling）。

## 为什么做这个实验

诊断结论（2026-11-30，见 diag_small_flood）：
  小洪水 13 事件的正类像元共 73,315 个，模型给出的概率分布：
      p < 0.1        43.7%
      0.1 <= p < 0.3 11.8%
      0.3 <= p < 0.6 16.9%
      p >= 0.6       27.5%
  而大洪水事件 p >= 0.6 占 48.5%。
  小洪水在**任意阈值**下的最优 F1 只有 0.129（当前 0.60 阈值下 0.1225）。

因此小洪水识别失败**不是阈值问题**，是模型根本没学会看见这些像元。
最可能的原因是采样：patch=192、网格步长=192，一个小洪水斑块（中位 9-51 像元）
在一个场景里只落在极少数 patch 中，训练时被海量背景 patch 淹没。

## 本实验改动（只改一件事）

保持与 F1（农田清洗基线）完全相同的配置：8 通道、focal、pos_weight<=5、
BN 冻结、Sen1Floods11 初始化、20 epoch、同样五折。

唯一改动：**构造 patch 索引时，把含正样本的 patch 按比例重复**
  - 枚举每景 stride=96 网格上所有"含有效正样本"的 patch
  - 每个正样本 patch 重复 k 次，k = clamp(round(pos_boost * n_all / n_pos), 1, pos_cap)
  - 这样每个 batch 里约 pos_boost 比例的块是含正样本的块

用法：
  python r2_train_p1.py --exp <EXP> --mode 5fold --epochs 20 --threads 6 --pos-boost 0.5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))


def build_modules(exp: str):
    os.environ.setdefault("FARMLAND_ROOT", str(Path(exp).resolve().parent))
    import r2_ablation as RA

    return RA


def build_pos_index(RA, recs, patch, repeat, label_key, ignore_key,
                    stride=96, pos_boost=0.5, pos_cap=8, small_sample=True):
    """构造带正样本块过采样的索引。"""
    index = []
    stat = {"base": 0, "pos_patch": 0, "pos_added": 0, "small_center": 0}
    from skimage.measure import label as cc_label, regionprops

    for r in recs:
        with np.load(r["path"], allow_pickle=True) as z:
            _, h, w = z["features"].shape
            pos = (z[label_key] > 0) & (z[ignore_key] == 0)
            lab = z[label_key] > 0
            ig = z[ignore_key] > 0

        # 1) 基础网格（与原实现一致：步长 = patch，不重叠）
        base = []
        for y in range(0, max(1, h - patch + 1), patch):
            for x in range(0, max(1, w - patch + 1), patch):
                base.append((r["path"], min(y, max(0, h - patch)), min(x, max(0, w - patch))))
        for _ in range(repeat):
            index.extend(base)
        stat["base"] += len(base) * repeat

        # 2) 含正样本的块（stride=96 枚举）——这是本实验的核心
        pos_patches = []
        ys = list(range(0, max(1, h - patch + 1), stride)) or [0]
        xs = list(range(0, max(1, w - patch + 1), stride)) or [0]
        for y in ys:
            for x in xs:
                if pos[y:y + patch, x:x + patch].any():
                    pos_patches.append((r["path"], y, x))
        if pos_patches:
            n_all = len(ys) * len(xs)
            k = int(round(pos_boost * n_all / max(1, len(pos_patches))))
            k = max(1, min(k, pos_cap))
            for pp in pos_patches:
                for _ in range(k):
                    index.append(pp)
            stat["pos_patch"] += len(pos_patches)
            stat["pos_added"] += len(pos_patches) * k

        # 3) 小斑块中心（沿用原 small_sample 思路，但覆盖全部 <=1024 px 斑块）
        if small_sample:
            cc = cc_label(pos, connectivity=2)
            props = [p for p in regionprops(cc) if p.area <= 1024]
            props.sort(key=lambda p: (p.area, p.label))
            for p in props[:24]:
                cy, cx = p.centroid
                y = int(np.clip(round(cy - patch / 2), 0, max(0, h - patch)))
                x = int(np.clip(round(cx - patch / 2), 0, max(0, w - patch)))
                index.append((r["path"], y, x))
                stat["small_center"] += 1
        del pos, lab, ig
    return index, stat


def train_fold(RA, cfg, fold, train_recs, med, scale, args, out_root):
    import torch
    from torch.utils.data import DataLoader

    wdir = out_root / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    weight = wdir / f"fold{fold}.pt"
    ckpt = wdir / f"fold{fold}_last.pt"
    ckpt_state = wdir / f"fold{fold}_state.json"
    seed = args.seed * 100 + fold
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = RA.PatchDS(train_recs, med, scale, args.patch, True, seed, args.repeat,
                    cfg["label"], cfg["ignore"], False)
    idx, stat = build_pos_index(RA, train_recs, args.patch, args.repeat,
                                cfg["label"], cfg["ignore"], args.stride,
                                args.pos_boost, args.pos_cap, True)
    ds.index = idx
    pw = RA.estimate_pos_weight(ds)
    RA.log(f"P1 fold{fold}: scenes={len(train_recs)} patches={len(ds)} "
           f"base={stat['base']} pos_patch={stat['pos_patch']} "
           f"pos_added={stat['pos_added']} small_center={stat['small_center']} "
           f"pos_weight={pw:.3f}")
    model = RA.UNet(8, 24).to(RA.DEVICE)
    start_ep = 0
    if args.resume and ckpt.exists() and ckpt_state.exists():
        model.load_state_dict(torch.load(ckpt, map_location=RA.DEVICE))
        start_ep = int(json.loads(ckpt_state.read_text(encoding="utf-8"))["epoch"])
        RA.log(f"P1 fold{fold}: 断点续训，已完成 {start_ep} 轮")
    else:
        RA.load_init(model, RA.BEST / "03_数据包" / "权重" / "multi_A_sen1.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(ds, batch_sampler=RA.SceneBatchSampler(ds.index, args.batch, seed),
                        num_workers=0)
    t0 = time.time()
    steps = len(loader)
    for ep in range(start_ep, args.epochs):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        run = 0.0
        for b in loader:
            x, y, w = b["x"].to(RA.DEVICE), b["y"].to(RA.DEVICE), b["w"].to(RA.DEVICE)
            opt.zero_grad()
            loss = RA.compute_loss(model(x), y, w, pw, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += float(loss.item())
        torch.save(model.state_dict(), ckpt)
        ckpt_state.write_text(json.dumps({"epoch": ep + 1}), encoding="utf-8")
        RA.log(f"P1 fold{fold} ep{ep+1}/{args.epochs}: loss={run/max(steps,1):.5f} "
               f"elapsed={(time.time()-t0)/60:.1f}min")
    torch.save(model.state_dict(), weight)
    (wdir / f"fold{fold}.json").write_text(json.dumps({
        "config": "P1_pos_oversample", "fold": fold, "epochs": args.epochs,
        "batch": args.batch, "patch": args.patch, "lr": args.lr, "pos_weight": pw,
        "patches": len(ds), "train_scenes": len(train_recs),
        "pos_boost": args.pos_boost, "pos_cap": args.pos_cap, **stat,
        "train_seconds": time.time() - t0, **cfg,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return weight


def infer_fold(RA, fold, weight, test_recs, med, scale, args, out_root):
    import torch

    mdir = out_root / "maps"
    mdir.mkdir(parents=True, exist_ok=True)
    model = RA.UNet(8, 24).to(RA.DEVICE)
    model.load_state_dict(torch.load(weight, map_location=RA.DEVICE))
    model.eval()
    t0 = time.time()
    for i, r in enumerate(test_recs, 1):
        scene = Path(r["path"]).stem
        out_path = mdir / f"fold{fold}_{scene}.npz"
        if args.resume and out_path.exists():
            continue
        with np.load(r["path"], allow_pickle=True) as z:
            f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0,
                              neginf=-40.0)
        p = RA.infer_scene(model, f, med[:, None, None], scale[:, None, None],
                           args.patch, args.stride, args.batch)
        np.savez_compressed(out_path, p=p, scene=scene, event=r["event"], fold=fold)
        RA.log(f"P1 fold{fold}: 推理 {i}/{len(test_recs)} {scene}")
    RA.log(f"P1 fold{fold}: 推理完成 {(time.time()-t0)/60:.1f}min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--mode", default="single", choices=["single", "5fold"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--pos-boost", type=float, default=0.5)
    ap.add_argument("--pos-cap", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    RA = build_modules(args.exp)
    import torch

    torch.set_num_threads(args.threads)
    out_root = RA.OUT / "full_train_p1"
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {"manifest": "mmflood_temporal_farmland_manifest.json",
           "label": "label_farmland_train", "ignore": "ignore_farmland_train"}
    raw = RA.load_recs("mmflood_temporal_farmland_manifest.json")
    folds, _ = RA.load_folds(raw)
    stats = json.loads((RA.BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    vv, vh = stats["mm"]["med"]
    svv, svh = stats["mm"]["scale"]
    med = np.array([vv, vh] * 4, np.float32)
    scale = np.array([svv, svh] * 4, np.float32)

    wanted = [int(x) for x in args.folds.split(",")]
    if args.mode == "single":
        wanted = wanted[:1]
    for fold in wanted:
        test_events = folds[fold]
        train_recs = [r for r in raw if r["event"] not in test_events]
        test_recs = [r for r in raw if r["event"] in test_events]
        RA.log(f"===== P1 fold{fold}: test_events={len(test_events)} "
               f"train={len(train_recs)} test={len(test_recs)} =====")
        weight = out_root / "weights" / f"fold{fold}.pt"
        if not args.eval_only:
            weight = train_fold(RA, cfg, fold, train_recs, med, scale, args, out_root)
        infer_fold(RA, fold, weight, test_recs, med, scale, args, out_root)
    print("完成:", out_root)


if __name__ == "__main__":
    main()
