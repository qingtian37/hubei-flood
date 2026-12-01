"""10 通道「水体先验」实验：把 SAR 物理阈值显式喂给网络。

## 动机（2026-11-30 诊断）

小洪水 13 事件的正类像元里：
    VV < -15 dB            31.7%      （大洪水 55.6%）
    VV<-15 且 VH<-22       22.0%      （大洪水 44.8%）
    ΔVV >= 2 dB            42.1%      （大洪水 63.9%）
仅用「SAR 一致」子集重算，F1@0.60 反而更低（0.0655 vs 0.0949），
最优 F1 也只有 0.159（阈值 0.834）——说明不是标签噪声单方面造成的，
模型对**细小线性水体**（灌渠、窄河道、田埂积水）本身就不敏感：
4 次下采样到 1/16 分辨率，1-3 像元宽的条带在特征图里已经消失。

## 本实验改动（只加 2 个通道，其余全不变）

  8 通道原始输入 +
  ch8  = 1[事件期 VV<-15 且 VH<-22]     事件期「像水」先验
  ch9  = 1[灾前期 VV<-15 且 VH<-22]     灾前「就是水」先验

ch9 直接回答「灾害前这里是不是已经是水体」，是区分永久水体/常年灌水
与真正新增洪水的物理依据；把它作为显式输入而不是让网络自己从 dB 里
反推，理论上对细小水体更友好（先验是全分辨率二值的，不经过下采样消失）。

其余配置与 F1 基线完全一致：focal、pos_weight<=5、BN 冻结、
Sen1Floods11 初始化、20 epoch、五折、patch192/stride96。

用法：
  python r2_train_prior.py --exp <EXP> --mode 5fold --epochs 20 --threads 6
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

IN_CH = 10
WATER_VV = -15.0
WATER_VH = -22.0
DIFF_PAIRS = [(0, 2), (1, 3), (0, 4), (1, 5)]
_WITH_DIFF = False


def in_ch() -> int:
    return 14 if _WITH_DIFF else 10


def tag() -> str:
    return "combo14" if _WITH_DIFF else "prior10"


def build_modules(exp: str):
    os.environ.setdefault("FARMLAND_ROOT", str(Path(exp).resolve().parent))
    import r2_ablation as RA

    return RA


def add_prior(f: np.ndarray) -> np.ndarray:
    """f: (8,h,w) dB 原始特征 -> (10,h,w)，末 2 通道是二值水体先验。"""
    ev = ((f[0] < WATER_VV) & (f[1] < WATER_VH)).astype(np.float32)
    pre = ((f[2] < WATER_VV) & (f[3] < WATER_VH)).astype(np.float32)
    return np.concatenate([f, ev[None], pre[None]], axis=0)


def add_diff(f: np.ndarray) -> np.ndarray:
    """(8,h,w) -> (12,h,w)：追加 事件-灾前、事件-灾前月 的 VV/VH 差分。"""
    d = np.stack([f[a] - f[b] for a, b in DIFF_PAIRS], axis=0)
    return np.concatenate([f, d], axis=0)


def add_feats(f: np.ndarray) -> np.ndarray:
    """按开关拼装最终输入：8 原始 (+4 差分) + 2 水体先验。"""
    base = add_diff(f) if _WITH_DIFF else f
    ev = ((f[0] < WATER_VV) & (f[1] < WATER_VH)).astype(np.float32)
    pre = ((f[2] < WATER_VV) & (f[3] < WATER_VH)).astype(np.float32)
    return np.concatenate([base, ev[None], pre[None]], axis=0)


class PatchDS10:
    def __init__(self, RA, recs, med, scale, patch=192, train=False, seed=0, repeat=1,
                 label_key="label", ignore_key="ignore", small_sample=False):
        self._base = RA.PatchDS(recs, med, scale, patch, train, seed, repeat,
                                label_key, ignore_key, small_sample)
        self.recs, self.patch, self.train = recs, patch, train
        self.med = np.asarray(med, np.float32).reshape(-1)[:, None, None]
        self.scale = np.asarray(scale, np.float32).reshape(-1)[:, None, None]
        self.label_key, self.ignore_key = label_key, ignore_key
        self.rng = np.random.default_rng(seed)
        self.index = self._base.index
        from collections import OrderedDict

        self.cache = OrderedDict()

    def __len__(self):
        return len(self.index)

    def _scene(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        with np.load(path, allow_pickle=True) as z:
            f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0,
                              neginf=-40.0)
            lab = z[self.label_key].astype(np.float32)
            ig = z[self.ignore_key]
        out = (add_feats(f), lab, ig)
        self.cache[path] = out
        if len(self.cache) > 1:
            self.cache.popitem(last=False)
        return out

    def __getitem__(self, i):
        path, y, x = self.index[i]
        f, lab, ig = self._scene(path)
        sl = np.s_[y:y + self.patch, x:x + self.patch]
        xa = (f[:, sl[0], sl[1]] - self.med) / self.scale
        ya = lab[sl][None]
        wa = (ig[sl] == 0).astype(np.float32)[None]
        if self.train:
            if self.rng.random() < 0.5:
                xa, ya, wa = xa[:, :, ::-1], ya[:, :, ::-1], wa[:, :, ::-1]
            k = int(self.rng.integers(0, 4))
            if k:
                xa = np.rot90(xa, k, (1, 2))
                ya = np.rot90(ya, k, (1, 2))
                wa = np.rot90(wa, k, (1, 2))
        import torch

        return {"x": torch.from_numpy(np.array(xa, dtype=np.float32, copy=True, order="C")),
                "y": torch.from_numpy(np.array(ya, dtype=np.float32, copy=True, order="C")),
                "w": torch.from_numpy(np.array(wa, dtype=np.float32, copy=True, order="C"))}


def get_stats(RA):
    stats = json.loads((RA.BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    vv, vh = stats["mm"]["med"]
    svv, svh = stats["mm"]["scale"]
    if _WITH_DIFF:
        d = [np.hypot(svv, svv), np.hypot(svh, svh), np.hypot(svv, svv), np.hypot(svh, svh)]
        med = np.array([vv, vh] * 4 + [0.0] * 4 + [0.0, 0.0], np.float32)
        scl = np.array([svv, svh] * 4 + d + [1.0, 1.0], np.float32)
    else:
        med = np.array([vv, vh] * 4 + [0.0, 0.0], np.float32)
        scl = np.array([svv, svh] * 4 + [1.0, 1.0], np.float32)
    return med, scl


def load_init10(RA, model, path):
    import torch

    state = torch.load(path, map_location=RA.DEVICE)
    old = state["enc1.net.0.weight"]
    model.load_state_dict({k: v for k, v in state.items() if k != "enc1.net.0.weight"},
                          strict=False)
    with torch.no_grad():
        # 前 8 通道是 VV,VH 重复 4 次 -> 交错 tile（见 r2_ablation.load_init 注释）
        idx = [j % old.shape[1] for j in range(8)]
        w = old[:, idx]
        if _WITH_DIFF:
            # 差分通道与 VV/VH 同向，给全权重；先验通道仍小权重起步
            d_idx = [j % old.shape[1] for j in range(4)]
            pri = old[:, :1].mean(1, keepdim=True).repeat(1, 2, 1, 1) * 0.1
            model.enc1.net[0].weight.copy_(torch.cat([w, old[:, d_idx], pri], dim=1))
        else:
            pri = old[:, :1].mean(1, keepdim=True).repeat(1, 2, 1, 1) * 0.1
            model.enc1.net[0].weight.copy_(torch.cat([w, pri], dim=1))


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
    ds = PatchDS10(RA, train_recs, med, scale, args.patch, True, seed, args.repeat,
                   cfg["label"], cfg["ignore"], True)
    from r2_train_p1 import build_pos_index

    if args.pos_boost > 0:
        idx, stat = build_pos_index(RA, train_recs, args.patch, args.repeat,
                                    cfg["label"], cfg["ignore"], 96,
                                    args.pos_boost, args.pos_cap, True)
        ds.index = idx
    else:
        stat = {"base": len(ds.index), "pos_patch": 0, "pos_added": 0, "small_center": 0}
    pw = RA.estimate_pos_weight(ds._base)
    RA.log(f"{tag()} fold{fold}: scenes={len(train_recs)} patches={len(ds)} "
           f"pos_added={stat['pos_added']} pos_weight={pw:.3f}")
    model = RA.UNet(in_ch(), 24).to(RA.DEVICE)
    start_ep = 0
    if args.resume and ckpt.exists() and ckpt_state.exists():
        model.load_state_dict(torch.load(ckpt, map_location=RA.DEVICE))
        start_ep = int(json.loads(ckpt_state.read_text(encoding="utf-8"))["epoch"])
        RA.log(f"{tag()} fold{fold}: 断点续训，已完成 {start_ep} 轮")
    else:
        load_init10(RA, model, RA.BEST / "03_数据包" / "权重" / "multi_A_sen1.pt")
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
        RA.log(f"{tag()} fold{fold} ep{ep+1}/{args.epochs}: loss={run/max(steps,1):.5f} "
               f"elapsed={(time.time()-t0)/60:.1f}min")
    torch.save(model.state_dict(), weight)
    (wdir / f"fold{fold}.json").write_text(json.dumps({
        "config": tag(), "in_ch": in_ch(), "fold": fold,
        "epochs": args.epochs, "batch": args.batch, "patch": args.patch,
        "lr": args.lr, "pos_weight": pw, "patches": len(ds),
        "train_scenes": len(train_recs), "train_seconds": time.time() - t0, **stat, **cfg,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return weight


def infer_fold(RA, fold, weight, test_recs, med, scale, args, out_root):
    import torch

    mdir = out_root / "maps"
    mdir.mkdir(parents=True, exist_ok=True)
    model = RA.UNet(in_ch(), 24).to(RA.DEVICE)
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
        f10 = add_feats(f)
        p = RA.infer_scene(model, f10, med[:, None, None], scale[:, None, None],
                           args.patch, args.stride, args.batch)
        np.savez_compressed(out_path, p=p, scene=scene, event=r["event"], fold=fold)
        RA.log(f"{tag()} fold{fold}: 推理 {i}/{len(test_recs)} {scene}")
    RA.log(f"{tag()} fold{fold}: 推理完成 {(time.time()-t0)/60:.1f}min")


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
    ap.add_argument("--pos-boost", type=float, default=0.0)
    ap.add_argument("--pos-cap", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--with-diff", action="store_true", help="额外拼 4 个差分通道 -> 14 通道")
    ap.add_argument("--out-sub", default="full_train_prior10")
    args = ap.parse_args()
    global _WITH_DIFF
    _WITH_DIFF = bool(args.with_diff)

    RA = build_modules(args.exp)
    import torch

    torch.set_num_threads(args.threads)
    out_root = RA.OUT / args.out_sub
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {"manifest": "mmflood_temporal_farmland_manifest.json",
           "label": "label_farmland_train", "ignore": "ignore_farmland_train"}
    raw = RA.load_recs("mmflood_temporal_farmland_manifest.json")
    folds, _ = RA.load_folds(raw)
    med, scale = get_stats(RA)

    wanted = [int(x) for x in args.folds.split(",")]
    if args.mode == "single":
        wanted = wanted[:1]
    for fold in wanted:
        test_events = folds[fold]
        train_recs = [r for r in raw if r["event"] not in test_events]
        test_recs = [r for r in raw if r["event"] in test_events]
        RA.log(f"===== {tag()} fold{fold}: test_events={len(test_events)} "
               f"train={len(train_recs)} test={len(test_recs)} =====")
        weight = out_root / "weights" / f"fold{fold}.pt"
        if not args.eval_only:
            weight = train_fold(RA, cfg, fold, train_recs, med, scale, args, out_root)
        infer_fold(RA, fold, weight, test_recs, med, scale, args, out_root)
    print("完成:", out_root)


if __name__ == "__main__":
    main()

