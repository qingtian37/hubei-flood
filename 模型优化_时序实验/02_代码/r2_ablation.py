"""第二轮（农田专属）清洗消融训练与推理。

三组配置共用同一 EMSR 激活隔离五折、同一初始化、同一预算：
  A0_raw_baseline                 原始 label/ignore
  B1_farmland_clean               第二轮 farmland 训练标签
  B2_farmland_clean_small_sample  B1 + 小洪水中心/正类采样
推理为整景重叠滑窗；评价统一使用第二轮农田核验标签（见 r2_evaluate.py）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.measure import label as cc_label, regionprops
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT_CACHE = None


def repo_root() -> Path:
    """定位仓库根目录。

    优先环境变量 FARMLAND_ROOT；否则向上查找同时含"最有效方案_冻结BN微调"和
    "模型优化_时序实验/01_数据/mmflood_temporal_npz"的目录（避免同名目录误判）。
    """
    global ROOT_CACHE
    if ROOT_CACHE is not None:
        return ROOT_CACHE
    env = os.environ.get("FARMLAND_ROOT")
    if env:
        ROOT_CACHE = Path(env)
        return ROOT_CACHE
    marker = Path("模型优化_时序实验") / "01_数据" / "mmflood_temporal_npz"
    for p in Path(__file__).resolve().parents:
        if (p / "最有效方案_冻结BN微调").exists() and (p / marker).exists():
            ROOT_CACHE = p
            return p
    raise RuntimeError("无法定位仓库根目录，请设置环境变量 FARMLAND_ROOT")


ROOT = repo_root()
EXP = ROOT / "模型优化_时序实验"
BEST = ROOT / "最有效方案_冻结BN微调"
sys.path.insert(0, str(BEST / "04_代码"))
from models import UNet  # noqa: E402

OUT = EXP / "03_结果" / "farmland_round2"
WEIGHTS = EXP / "04_权重" / "farmland_round2"
MAPS = OUT / "maps"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIGS = {
    "A0_raw_baseline": {"manifest": "mmflood_temporal_manifest.json",
                        "label": "label", "ignore": "ignore", "sample": False},
    "B1_farmland_clean": {"manifest": "mmflood_temporal_farmland_manifest.json",
                          "label": "label_farmland_train", "ignore": "ignore_farmland_train",
                          "sample": False},
    "B2_farmland_clean_small_sample": {"manifest": "mmflood_temporal_farmland_manifest.json",
                                       "label": "label_farmland_train",
                                       "ignore": "ignore_farmland_train", "sample": True},
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_recs(name: str) -> list[dict]:
    return json.loads((EXP / "01_数据" / name).read_text(encoding="utf-8"))["recs"]


def load_folds(recs: list[dict]) -> tuple[list[set[str]], pd.DataFrame]:
    """沿用第一轮已冻结的 EMSR 激活隔离五折划分，保证可比。"""
    fm = OUT.parent / "mine_smallflood" / "fold_map_activation_balanced.csv"
    df = pd.read_csv(fm)
    folds = [set(df.loc[df.fold == k, "event"]) for k in sorted(df.fold.unique())]
    covered = set().union(*folds)
    missing = {r["event"] for r in recs} - covered
    if missing:
        raise RuntimeError(f"折划分缺少事件：{sorted(missing)}")
    return folds, df


class SceneBatchSampler(Sampler[list[int]]):
    def __init__(self, index: list[tuple], batch_size: int, seed: int):
        self.by_scene = defaultdict(list)
        for i, item in enumerate(index):
            self.by_scene[item[0]].append(i)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        scenes = list(self.by_scene)
        rng.shuffle(scenes)
        batches = []
        for s in scenes:
            ids = np.array(self.by_scene[s])
            rng.shuffle(ids)
            batches.extend(ids[i:i + self.batch_size].tolist()
                           for i in range(0, len(ids), self.batch_size))
        return iter(batches)

    def __len__(self):
        return sum((len(v) + self.batch_size - 1) // self.batch_size
                   for v in self.by_scene.values())


class PatchDS(Dataset):
    def __init__(self, recs, med, scale, patch=192, train=False, seed=0, repeat=1,
                 label_key="label", ignore_key="ignore", small_sample=False):
        self.recs, self.patch, self.train = recs, patch, train
        self.med = np.asarray(med, np.float32).reshape(-1)[:, None, None]
        self.scale = np.asarray(scale, np.float32).reshape(-1)[:, None, None]
        self.label_key, self.ignore_key = label_key, ignore_key
        self.rng = np.random.default_rng(seed)
        self.cache = OrderedDict()
        self.index = []
        self.extra_centers = 0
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
                cc = cc_label(lab & ~ig, connectivity=2)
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
            self.cache.move_to_end(path)
            return self.cache[path]
        with np.load(path, allow_pickle=True) as z:
            f = np.nan_to_num(z["features"].astype(np.float32), nan=-40.0, posinf=0.0,
                              neginf=-40.0)
            item = (f, z[self.label_key].astype(np.float32), z[self.ignore_key])
        self.cache[path] = item
        if len(self.cache) > 2:
            self.cache.popitem(last=False)
        return item

    def __len__(self):
        return len(self.index)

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
        return {"x": torch.from_numpy(np.array(xa, dtype=np.float32, copy=True, order="C")),
                "y": torch.from_numpy(np.array(ya, dtype=np.float32, copy=True, order="C")),
                "w": torch.from_numpy(np.array(wa, dtype=np.float32, copy=True, order="C"))}


def load_init(model, path):
    state = torch.load(path, map_location=DEVICE)
    old = state["enc1.net.0.weight"]
    model.load_state_dict({k: v for k, v in state.items() if k != "enc1.net.0.weight"},
                          strict=False)
    with torch.no_grad():
        model.enc1.net[0].weight.copy_(old.repeat(1, 4, 1, 1))


def dice_loss(logits, y, w):
    p = torch.sigmoid(logits) * w
    t = y * w
    return 1.0 - (2.0 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)


def compute_loss(logits, y, w, pw, focal):
    bce = F.binary_cross_entropy_with_logits(
        logits, y, reduction="none",
        pos_weight=torch.tensor([pw], dtype=logits.dtype, device=logits.device))
    if focal:
        p = torch.sigmoid(logits)
        pt = p * y + (1 - p) * (1 - y)
        alpha = 0.75 * y + 0.25 * (1 - y)
        bce = alpha * (1 - pt).clamp(min=0).pow(2.0) * bce
    bce = (bce * w).sum() / w.sum().clamp(min=1.0)
    return bce + dice_loss(logits, y, w)


def estimate_pos_weight(ds: PatchDS) -> float:
    pos = tot = 0
    step = max(1, len(ds) // 300)
    for i in range(0, len(ds), step):
        path, y, x = ds.index[i]
        _, lab, ig = ds._scene(path)
        sl = np.s_[y:y + ds.patch, x:x + ds.patch]
        pos += int(((lab[sl] > 0) & (ig[sl] == 0)).sum())
        tot += int((ig[sl] == 0).sum())
    return min(max((tot - pos) / max(pos, 1), 1.0), 5.0)


def train_one(name, cfg, fold, train_recs, med, scale, args) -> Path:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    weight = WEIGHTS / f"fold{fold}_{name}.pt"
    config_path = WEIGHTS / f"fold{fold}_{name}.json"
    if args.resume and weight.exists() and config_path.exists():
        log(f"{name} fold{fold}: 复用已有权重")
        return weight
    seed = args.seed * 100 + fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = PatchDS(train_recs, med, scale, args.patch, True, seed, args.repeat,
                 cfg["label"], cfg["ignore"], cfg["sample"])
    pw = estimate_pos_weight(ds)
    log(f"{name} fold{fold}: train_scenes={len(train_recs)} patches={len(ds)} "
        f"extra_centers={ds.extra_centers} pos_weight={pw:.3f} max_batches={args.max_batches}")
    model = UNet(8, 24).to(DEVICE)
    load_init(model, BEST / "03_数据包" / "权重" / "multi_A_sen1.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(ds, batch_sampler=SceneBatchSampler(ds.index, args.batch, seed),
                        num_workers=0)
    start = time.time()
    steps = min(len(loader), args.max_batches)
    for ep in range(args.epochs):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()   # 冻结 BN 统计量
        run = 0.0
        for bi, b in enumerate(loader):
            if bi >= steps:
                break
            x, y, w = b["x"].to(DEVICE), b["y"].to(DEVICE), b["w"].to(DEVICE)
            opt.zero_grad()
            loss = compute_loss(model(x), y, w, pw, False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            lv = float(loss.item())
            if not np.isfinite(lv):
                raise RuntimeError(f"非有限损失：{name} fold{fold} ep{ep+1}")
            run += lv
        log(f"{name} fold{fold} ep{ep+1}/{args.epochs}: loss={run/max(steps,1):.5f} "
            f"elapsed={(time.time()-start)/60:.1f}min")
    torch.save(model.state_dict(), weight)
    config_path.write_text(json.dumps({
        "experiment": name, "fold": fold, "seed": seed, "epochs": args.epochs,
        "batch": args.batch, "max_batches": args.max_batches, "patch": args.patch,
        "repeat": args.repeat, "lr": args.lr, "pos_weight": pw, "patches": len(ds),
        "extra_centers": ds.extra_centers, "train_scenes": len(train_recs),
        "train_seconds": time.time() - start, **cfg}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return weight


def window_starts(n: int, patch: int, stride: int) -> list[int]:
    if n <= patch:
        return [0]
    ans = list(range(0, n - patch + 1, stride))
    if ans[-1] != n - patch:
        ans.append(n - patch)
    return ans


@torch.no_grad()
def infer_scene(model, f, med, scale, patch, stride, batch):
    _, h, w = f.shape
    ph, pw = max(h, patch), max(w, patch)
    f = np.pad(f, ((0, 0), (0, ph - h), (0, pw - w)), mode="reflect")
    acc = np.zeros((ph, pw), np.float32)
    cnt = np.zeros((ph, pw), np.float32)
    windows = [(y, x) for y in window_starts(ph, patch, stride)
               for x in window_starts(pw, patch, stride)]
    for i in range(0, len(windows), batch):
        chunk = windows[i:i + batch]
        xa = np.stack([(f[:, y:y + patch, x:x + patch] - med) / scale for y, x in chunk])
        p = torch.sigmoid(model(torch.from_numpy(xa).to(DEVICE))).squeeze(1).cpu().numpy()
        for j, (y, x) in enumerate(chunk):
            acc[y:y + patch, x:x + patch] += p[j]
            cnt[y:y + patch, x:x + patch] += 1
    return (acc[:h, :w] / np.maximum(cnt[:h, :w], 1)).astype(np.float16)


def infer_one(name, fold, weight, test_recs, med, scale, args):
    out_dir = MAPS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = UNet(8, 24).to(DEVICE)
    model.load_state_dict(torch.load(weight, map_location=DEVICE))
    model.eval()
    start = time.time()
    for i, r in enumerate(test_recs, 1):
        scene = Path(r["path"]).stem
        out_path = out_dir / f"fold{fold}_{scene}.npz"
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
    ap.add_argument("--experiments", default=",".join(CONFIGS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-batches", type=int, default=8)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)

    raw = load_recs("mmflood_temporal_manifest.json")
    folds, fold_df = load_folds(raw)
    if args.prepare_only:
        print(fold_df.groupby("fold").agg(events=("event", "count")).to_string())
        return
    stats = json.loads((BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    med = np.array([stats["mm"]["med"][0], stats["mm"]["med"][1]] * 4, np.float32)[:, None, None]
    scale = np.array([stats["mm"]["scale"][0], stats["mm"]["scale"][1]] * 4,
                     np.float32)[:, None, None]
    names = args.experiments.split(",")
    wanted = [int(x) for x in args.folds.split(",")]
    run_config = vars(args).copy()
    run_config.update({
        "device": str(DEVICE), "torch": torch.__version__, "experiments": names,
        "folds_source": "mine_smallflood/fold_map_activation_balanced.csv",
        "evaluation_reference": "第二轮农田核验标签 label_farmland_train + farmland_eval_mask（所有实验相同）",
        "inference": "整景重叠滑窗 stride=96，反射补边，概率平均",
        "budget": "4 epochs x <=8 batches x batch 16，与第一轮一致"})
    (OUT / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    for name in names:
        cfg = CONFIGS[name]
        recs = load_recs(cfg["manifest"])
        for fold in wanted:
            test_events = folds[fold]
            train_recs = [r for r in recs if r["event"] not in test_events]
            test_recs = [r for r in recs if r["event"] in test_events]
            log(f"===== {name} fold{fold}: test={sorted(test_events)} train={len(train_recs)} =====")
            weight = WEIGHTS / f"fold{fold}_{name}.pt"
            if not args.eval_only:
                weight = train_one(name, cfg, fold, train_recs, med, scale, args)
            if not weight.exists():
                raise FileNotFoundError(weight)
            infer_one(name, fold, weight, test_recs, med, scale, args)


if __name__ == "__main__":
    main()
