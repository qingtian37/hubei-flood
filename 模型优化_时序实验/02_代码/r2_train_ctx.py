"""16 通道上下文模型：直接针对"查准率 4.2%"这个实测瓶颈。

实测诊断（eval/small_object）：
  小洪水事件召回 39.3%，但查准只有 4.2% —— 每 24 个报警只有 1 个是真的。
  召回不缺、缺的是"别乱报"。

输入通道（16）：
   0..1   VV,VH 事件期
   2..3   VV,VH 灾前
   4..5   VV,VH 灾前月
   6..7   VV,VH 灾后
   8..11  显式差分：event-pre, event-premonth（VV/VH）
  12      cropland          WorldCover 农田掩膜
  13      hydro             永久水体/水系二值层
  14      hydro_dist         到水系的归一化距离（远处=1）
  15      permanent_water    灾前灾后均水（SAR 物理推导）

上下文通道的作用：让模型显式知道"这里是农田吗/这里本来就是水吗/离水系多远"，
从而学会压制"永久水体被当成洪水""农田外水体被当成洪水"这两类误报。

用法：
  python r2_train_ctx.py --exp <EXP> --folds 0 --epochs 20 --threads 8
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

VV_FLOOD = -15.0
VH_FLOOD = -22.0


def build_modules(exp: str):
    os.environ.setdefault("FARMLAND_ROOT", str(Path(exp).resolve().parent))
    import r2_ablation as RA

    return RA


def derive_context(f: np.ndarray, cropland: np.ndarray, hydro: np.ndarray):
    """由 8 通道原始特征 + 农田/水系层派生 4 个上下文通道。"""
    from scipy import ndimage as ndi

    w_event = (f[0] < VV_FLOOD) & (f[1] < VH_FLOOD)
    w_pre = (f[2] < VV_FLOOD) & (f[3] < VH_FLOOD)
    w_post = (f[6] < VV_FLOOD) & (f[7] < VH_FLOOD)
    permanent = (w_event & w_pre & w_post).astype(np.float32)
    # 到水系的距离，按 200 像元饱和归一化
    dist = ndi.distance_transform_edt(hydro <= 0).astype(np.float32)
    dist = np.clip(dist / 200.0, 0.0, 1.0)
    return np.stack([
        (cropland > 0).astype(np.float32),
        (hydro > 0).astype(np.float32),
        dist,
        permanent,
    ]).astype(np.float32)


class PatchDSv2:
    """18->16 通道数据集；通道数由 use_diff / use_ctx 决定。"""

    def __init__(self, RA, recs, med, scale, patch=192, train=False, seed=0, repeat=1,
                 label_key="label_farmland_train", ignore_key="ignore_farmland_train",
                 small_sample=True, use_diff=True, use_ctx=True):
        self.patch, self.train = patch, train
        self.use_diff, self.use_ctx = use_diff, use_ctx
        self.med = np.asarray(med, np.float32).reshape(-1)[:, None, None]
        self.scale = np.asarray(scale, np.float32).reshape(-1)[:, None, None]
        self.label_key, self.ignore_key = label_key, ignore_key
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        self.index = []
        self.extra_centers = 0
        from scipy import ndimage as ndi
        from skimage.measure import regionprops

        for r in recs:
            with np.load(r["path"], allow_pickle=True) as z:
                _, h, w = z["features"].shape
                lab = z[label_key] > 0
                ig = z[ignore_key] > 0
            base = []
            for y in range(0, h - patch + 1, patch):
                for x in range(0, w - patch + 1, patch):
                    base.append((r["path"], y, x))
                    for _ in range(repeat - 1):
                        self.index.append((r["path"], y, x))
                    if small_sample and np.any(lab[y:y + patch, x:x + patch]
                                               & ~ig[y:y + patch, x:x + patch]):
                        self.index.append((r["path"], y, x))
            self.index.extend(base)
            if small_sample:
                cc = ndi.label(lab & ~ig, structure=np.ones((3, 3), bool))[0]
                props = [p for p in regionprops(cc) if p.area <= 1024]
                props.sort(key=lambda p: (p.area, p.label))
                for p in props[:16]:
                    cy, cx = p.centroid
                    y = int(np.clip(round(cy - patch / 2), 0, h - patch))
                    x = int(np.clip(round(cx - patch / 2), 0, w - patch))
                    self.index.append((r["path"], y, x))
                    self.extra_centers += 1

    def _scene(self, path):
        if path in self.cache:
            return self.cache[path]
        with np.load(path, allow_pickle=True) as z:
            f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0,
                              neginf=-40.0)
            lab = z[self.label_key].astype(np.float32)
            ig = z[self.ignore_key]
            crop = z["cropland"] if self.use_ctx else None
            hyd = z["hydro"] if self.use_ctx else None
        parts = [f]
        if self.use_diff:
            d = np.stack([f[0] - f[2], f[1] - f[3], f[0] - f[4], f[1] - f[5]])
            parts.append(d.astype(np.float32))
        if self.use_ctx:
            parts.append(derive_context(f, crop, hyd))
        out = (np.concatenate(parts, axis=0), lab, ig)
        self.cache[path] = out
        if len(self.cache) > 2:
            self.cache.pop(next(iter(self.cache)))
        return out

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import torch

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
        return {"x": torch.from_numpy(np.array(xa, dtype=np.float32, copy=True, order="C")),
                "y": torch.from_numpy(np.array(ya, dtype=np.float32, copy=True, order="C")),
                "w": torch.from_numpy(np.array(wa, dtype=np.float32, copy=True, order="C"))}


def stats_v2(RA, use_diff, use_ctx):
    stats = json.loads((RA.BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    vv, vh = stats["mm"]["med"]
    svv, svh = stats["mm"]["scale"]
    med = [vv, vh] * 4
    scl = [svv, svh] * 4
    if use_diff:
        med += [0.0] * 4
        scl += [float(np.hypot(svv, svv)), float(np.hypot(svh, svh)),
                float(np.hypot(svv, svv)), float(np.hypot(svh, svh))]
    if use_ctx:
        med += [0.0, 0.0, 0.0, 0.0]      # cropland / hydro / dist / permanent 已是 0..1
        scl += [1.0, 1.0, 1.0, 1.0]
    return np.array(med, np.float32), np.array(scl, np.float32)


def load_init_v2(RA, model, path, in_ch):
    import torch

    state = torch.load(path, map_location=RA.DEVICE)
    old = state["enc1.net.0.weight"]
    model.load_state_dict({k: v for k, v in state.items() if k != "enc1.net.0.weight"},
                          strict=False)
    rep = max(1, -(-in_ch // old.shape[1]))
    with torch.no_grad():
        model.enc1.net[0].weight.copy_(old.repeat(1, rep, 1, 1)[:, :in_ch])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--folds", default="0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-diff", action="store_true")
    ap.add_argument("--no-ctx", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="ctx16")
    args = ap.parse_args()

    RA = build_modules(args.exp)
    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(args.threads)
    use_diff = not args.no_diff
    use_ctx = not args.no_ctx
    in_ch = 8 + (4 if use_diff else 0) + (4 if use_ctx else 0)
    out_root = RA.OUT / f"full_train_{args.tag}"
    (out_root / "weights").mkdir(parents=True, exist_ok=True)
    (out_root / "maps").mkdir(parents=True, exist_ok=True)

    raw = RA.load_recs("mmflood_temporal_farmland_manifest.json")
    folds, _ = RA.load_folds(raw)
    med, scale = stats_v2(RA, use_diff, use_ctx)
    print(f"in_ch={in_ch} use_diff={use_diff} use_ctx={use_ctx}")
    print("med:", med.round(2).tolist())
    print("scale:", scale.round(2).tolist())

    for fold in [int(x) for x in args.folds.split(",")]:
        test_events = folds[fold]
        train_recs = [r for r in raw if r["event"] not in test_events]
        test_recs = [r for r in raw if r["event"] in test_events]
        RA.log(f"===== {args.tag} fold{fold}: train={len(train_recs)} test={len(test_recs)} =====")
        weight = out_root / "weights" / f"fold{fold}.pt"
        seed = args.seed * 100 + fold
        if not (args.resume and weight.exists()):
            torch.manual_seed(seed)
            np.random.seed(seed)
            ds = PatchDSv2(RA, train_recs, med, scale, args.patch, True, seed, args.repeat,
                           use_diff=use_diff, use_ctx=use_ctx)
            pw = RA.estimate_pos_weight(RA.PatchDS(train_recs, med, scale, args.patch, False, seed,
                                                   1, "label_farmland_train",
                                                   "ignore_farmland_train", False))
            RA.log(f"{args.tag} fold{fold}: patches={len(ds)} extra={ds.extra_centers} pw={pw:.2f}")
            model = RA.UNet(in_ch, 24).to(RA.DEVICE)
            load_init_v2(RA, model, RA.BEST / "03_数据包" / "权重" / "multi_A_sen1.pt", in_ch)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            loader = DataLoader(ds, batch_sampler=RA.SceneBatchSampler(ds.index, args.batch, seed),
                                num_workers=0)
            t0 = time.time()
            for ep in range(args.epochs):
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
                RA.log(f"{args.tag} fold{fold} ep{ep+1}/{args.epochs}: "
                       f"loss={run/max(len(loader),1):.5f} elapsed={(time.time()-t0)/60:.1f}min")
            torch.save(model.state_dict(), weight)
        # 推理
        model = RA.UNet(in_ch, 24).to(RA.DEVICE)
        model.load_state_dict(torch.load(weight, map_location=RA.DEVICE))
        model.eval()
        for i, r in enumerate(test_recs, 1):
            scene = Path(r["path"]).stem
            outp = out_root / "maps" / f"fold{fold}_{scene}.npz"
            with np.load(r["path"], allow_pickle=True) as z:
                f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0,
                                  neginf=-40.0)
                crop = z["cropland"] if use_ctx else None
                hyd = z["hydro"] if use_ctx else None
            parts = [f]
            if use_diff:
                parts.append(np.stack([f[0] - f[2], f[1] - f[3], f[0] - f[4], f[1] - f[5]]))
            if use_ctx:
                parts.append(derive_context(f, crop, hyd))
            fv = np.concatenate(parts, axis=0).astype(np.float32)
            p = RA.infer_scene(model, fv, med[:, None, None], scale[:, None, None],
                               args.patch, args.stride, args.batch)
            np.savez_compressed(outp, p=p, scene=scene, event=r["event"], fold=fold)
            RA.log(f"{args.tag} fold{fold}: 推理 {i}/{len(test_recs)} {scene}")
    print("完成:", out_root)


if __name__ == "__main__":
    main()
