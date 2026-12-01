"""12 通道显式差分实验：在 8 通道基础上加入 4 个灾前-事件期差分通道。

8 通道原始输入（RV 序列：event / pre_event / pre_month / post_event）
  ch0..1  VV,VH 事件期
  ch2..3  VV,VH 灾前
  ch4..5  VV,VH 灾前月
  ch6..7  VV,VH 灾后
追加 4 个显式差分：
  ch8..9   event - pre_event
  ch10..11 pre_month - event（差分方向统一取 event 减 pre_month）

其余完全沿用 MMFlood 农田五折配置：ESMR 激活隔离五折、focal loss、
BN 冻结、Sen1Floods11 初始化、20 epoch、patch192/stride96。

用法：
  python r2_train_12ch.py --exp <EXP> --mode 5fold --epochs 20 --threads 8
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


class PatchDS12:
    """在 8 通道原始特征上就地追加 4 个差分通道。"""

    RAW = 8
    DIFF_PAIRS = [(0, 2), (1, 3), (0, 4), (1, 5)]  # event - (pre_event / pre_month)

    def __init__(self, RA, recs, med, scale, patch=192, train=False, seed=0, repeat=1,
                 label_key="label", ignore_key="ignore", small_sample=False):
        from collections import OrderedDict

        self._base = RA.PatchDS(recs, med, scale, patch, train, seed, repeat,
                                label_key, ignore_key, small_sample)
        self.recs, self.patch, self.train = recs, patch, train
        self.med = np.asarray(med, np.float32).reshape(-1)[:, None, None]
        self.scale = np.asarray(scale, np.float32).reshape(-1)[:, None, None]
        self.label_key, self.ignore_key = label_key, ignore_key
        self.rng = np.random.default_rng(seed)
        self.index = self._base.index
        self.extra_centers = self._base.extra_centers
        # 自带 1 景缓存，不吃 RA 的缓存（12 通道比 8 通道更占内存）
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
        d = np.stack([f[a] - f[b] for a, b in self.DIFF_PAIRS])
        out = (np.concatenate([f, d], axis=0), lab, ig)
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


def stats12(RA):
    stats = json.loads((RA.BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    vv, vh = stats["mm"]["med"]
    svv, svh = stats["mm"]["scale"]
    med = np.array([vv, vh] * 4, np.float32)
    scl = np.array([svv, svh] * 4, np.float32)
    d_med = np.zeros(4, np.float32)
    d_scl = np.array([
        np.hypot(svv, svv), np.hypot(svh, svh),
        np.hypot(svv, svv), np.hypot(svh, svh),
    ], np.float32)
    return np.concatenate([med, d_med]), np.concatenate([scl, d_scl])


def load_init12(RA, model, path, in_ch):
    import torch

    state = torch.load(path, map_location=RA.DEVICE)
    old = state["enc1.net.0.weight"]
    model.load_state_dict({k: v for k, v in state.items() if k != "enc1.net.0.weight"},
                          strict=False)
    # 交错 tile：输入前 8 通道是 VV,VH 重复 4 次，后 4 个差分通道是
    # (事件−灾前) 与 (事件−灾前月) 的 VV/VH，物理上与 VV/VH 同向。
    # 因此第 j 个卷积输入通道一律取预训练第 j%2 个通道。
    # 旧实现 old.repeat(1, rep, 1, 1) 会把 ch0-5 全接 VV、ch6-11 全接 VH，
    # 12 个通道里错配 6 个，fold0 因此退化到 0.186（基线 0.565）。
    with torch.no_grad():
        idx = [j % old.shape[1] for j in range(in_ch)]
        model.enc1.net[0].weight.copy_(old[:, idx])


def train_fold(RA, cfg, fold, train_recs, med, scale, args, out_root, in_ch=12):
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
    ds = PatchDS12(RA, train_recs, med, scale, args.patch, True, seed, args.repeat,
                   cfg["label"], cfg["ignore"], cfg["sample"])
    pw = RA.estimate_pos_weight(ds._base)
    RA.log(f"12ch fold{fold}: train_scenes={len(train_recs)} patches={len(ds)} "
           f"pos_weight={pw:.3f} in_ch={in_ch}")
    model = RA.UNet(in_ch, 24).to(RA.DEVICE)
    start_ep = 0
    if args.resume and ckpt.exists() and ckpt_state.exists():
        model.load_state_dict(torch.load(ckpt, map_location=RA.DEVICE))
        start_ep = int(json.loads(ckpt_state.read_text(encoding="utf-8"))["epoch"])
        RA.log(f"12ch fold{fold}: 断点续训，已完成 {start_ep} 轮")
    else:
        load_init12(RA, model, RA.BEST / "03_数据包" / "权重" / "multi_A_sen1.pt", in_ch)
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
        RA.log(f"12ch fold{fold} ep{ep+1}/{args.epochs}: loss={run/max(steps,1):.5f} "
               f"elapsed={(time.time()-t0)/60:.1f}min")
    torch.save(model.state_dict(), weight)
    (wdir / f"fold{fold}.json").write_text(json.dumps({
        "in_ch": in_ch, "fold": fold, "epochs": args.epochs, "batch": args.batch,
        "patch": args.patch, "lr": args.lr, "pos_weight": pw, "patches": len(ds),
        "train_scenes": len(train_recs), "train_seconds": time.time() - t0, **cfg,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return weight


def infer_fold(RA, fold, weight, test_recs, med, scale, args, out_root, in_ch=12):
    import torch

    mdir = out_root / "maps"
    mdir.mkdir(parents=True, exist_ok=True)
    model = RA.UNet(in_ch, 24).to(RA.DEVICE)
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
        d = np.stack([f[a] - f[b] for a, b in PatchDS12.DIFF_PAIRS])
        f12 = np.concatenate([f, d], axis=0)
        p = RA.infer_scene(model, f12, med[:, None, None], scale[:, None, None],
                           args.patch, args.stride, args.batch)
        np.savez_compressed(out_path, p=p, scene=scene, event=r["event"], fold=fold)
        RA.log(f"12ch fold{fold}: 推理 {i}/{len(test_recs)} {scene}")
    RA.log(f"12ch fold{fold}: 推理完成 {(time.time()-t0)/60:.1f}min")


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
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--out-sub", default="full_train_12ch")
    args = ap.parse_args()

    RA = build_modules(args.exp)
    import torch

    torch.set_num_threads(args.threads)
    out_root = RA.OUT / args.out_sub
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = {"manifest": "mmflood_temporal_farmland_manifest.json",
           "label": "label_farmland_train", "ignore": "ignore_farmland_train",
           "sample": True}
    raw = RA.load_recs("mmflood_temporal_farmland_manifest.json")
    folds, _ = RA.load_folds(raw)
    med, scale = stats12(RA)
    print("12 通道 med:", med.round(3).tolist())
    print("12 通道 scale:", scale.round(3).tolist())

    wanted = [int(x) for x in args.folds.split(",")]
    if args.mode == "single":
        wanted = wanted[:1]
    for fold in wanted:
        test_events = folds[fold]
        train_recs = [r for r in raw if r["event"] not in test_events]
        test_recs = [r for r in raw if r["event"] in test_events]
        RA.log(f"===== 12ch fold{fold}: test_events={len(test_events)} "
               f"train={len(train_recs)} test={len(test_recs)} =====")
        weight = out_root / "weights" / f"fold{fold}.pt"
        if not args.eval_only:
            weight = train_fold(RA, cfg, fold, train_recs, med, scale, args, out_root)
        infer_fold(RA, fold, weight, test_recs, med, scale, args, out_root)
    print("完成:", out_root)


if __name__ == "__main__":
    main()

