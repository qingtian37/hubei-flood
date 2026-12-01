"""4 期时序 U-Net：在 MMFlood 上微调，检验“多看几个时相”是否比 2 期更好。

输入 8 通道：event VV/VH、pre_event VV/VH、pre_month VV/VH、post_event VV/VH。
事件期放最前面，便于复用源域 A 的第一层卷积。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "模型优化_时序实验"
BEST = ROOT / "最有效方案_冻结BN微调"
DATA = BEST / "03_数据包"
TEMP = EXP / "01_数据" / "mmflood_temporal_manifest.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MM_TEST_EVENTS = {"EMSR330-2", "EMSR456-5"}
PATCH, BASE = 192, 24


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def resolve(recs, root):
    for r in recs:
        p = Path(r["path"])
        if not p.is_absolute():
            r["path"] = str(root / p)
    return recs


class TemporalDS(Dataset):
    def __init__(self, recs, med, scale, patch=192, train=False, seed=0, repeat=1,
                 label_key="label", ignore_key="ignore", aux=False, pos_repeat=0):
        self.recs = recs
        self.med = np.asarray(med, np.float32)[:, None, None]
        self.scale = np.asarray(scale, np.float32)[:, None, None]
        self.patch = patch
        self.train = train
        self.repeat = repeat
        self.label_key = label_key
        self.ignore_key = ignore_key
        self.aux = aux
        self.pos_repeat = pos_repeat
        self.rng = np.random.default_rng(seed)
        self.index = []
        self._cache = {}
        for r in recs:
            with np.load(r["path"]) as z:
                _, h, w = z["features"].shape
                lab = z[self.label_key] if pos_repeat > 0 else None
            for y in range(0, h - patch + 1, patch):
                for x in range(0, w - patch + 1, patch):
                    for _ in range(repeat):
                        self.index.append((r["path"], y, x))
                    if pos_repeat > 0 and lab[y:y + patch, x:x + patch].sum() > 0:
                        for _ in range(pos_repeat):
                            self.index.append((r["path"], y, x))

    def _scene(self, p):
        if p not in self._cache:
            with np.load(p) as z:
                f = np.nan_to_num(z["features"].astype(np.float32),
                                  nan=0.0, posinf=0.0, neginf=0.0)
                self._cache[p] = (f, z[self.label_key].astype(np.float32),
                                  z[self.ignore_key])
            if len(self._cache) > 200:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[p]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        p, y, x = self.index[i]
        f, lab, ig = self._scene(p)
        sl = (slice(y, y + self.patch), slice(x, x + self.patch))
        x_arr = (f[:, sl[0], sl[1]] - self.med) / self.scale
        y_arr = lab[sl][None]
        w = (ig[sl] == 0).astype(np.float32)[None]
        a = aw = None
        if self.aux:
            pm = f[4, sl[0], sl[1]]
            pre = f[2, sl[0], sl[1]]
            a = ((pm < -15.0) & (pre < -15.0)).astype(np.float32)[None]
            aw = ((pm > -35.0) & (pre > -35.0)).astype(np.float32)[None]
        if self.train:
            if self.rng.random() < 0.5:
                x_arr, y_arr, w = x_arr[:, :, ::-1], y_arr[:, :, ::-1], w[:, :, ::-1]
                if self.aux:
                    a, aw = a[:, :, ::-1], aw[:, :, ::-1]
            k = int(self.rng.integers(0, 4))
            if k:
                x_arr = np.rot90(x_arr, k, (1, 2))
                y_arr = np.rot90(y_arr, k, (1, 2))
                w = np.rot90(w, k, (1, 2))
                if self.aux:
                    a = np.rot90(a, k, (1, 2))
                    aw = np.rot90(aw, k, (1, 2))
        out = {"x": torch.from_numpy(np.ascontiguousarray(x_arr)),
               "y": torch.from_numpy(np.ascontiguousarray(y_arr)),
               "w": torch.from_numpy(np.ascontiguousarray(w))}
        if self.aux:
            out["a"] = torch.from_numpy(np.ascontiguousarray(a))
            out["aw"] = torch.from_numpy(np.ascontiguousarray(aw))
        return out


class Sen1AsTemporal(Dataset):
    """把 Sen1 的单时相 VV/VH 复制到 4 个时相，用于检查源域是否被毁。"""

    def __init__(self, recs, med2, scale2, patch=192):
        self.recs = recs
        self.med = np.asarray(list(med2) * 4, np.float32)[:, None, None]
        self.scale = np.asarray(list(scale2) * 4, np.float32)[:, None, None]
        self.patch = patch
        self.index = []
        self._cache = {}
        for r in recs:
            with np.load(r["path"]) as z:
                _, h, w = z["features"].shape
            for y in range(0, h - patch + 1, patch):
                for x in range(0, w - patch + 1, patch):
                    self.index.append((r["path"], y, x))

    def _scene(self, p):
        if p not in self._cache:
            with np.load(p) as z:
                f = np.nan_to_num(z["features"].astype(np.float32),
                                  nan=0.0, posinf=0.0, neginf=0.0)
                self._cache[p] = (f, z["label"].astype(np.float32), z["ignore"])
            if len(self._cache) > 200:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[p]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        p, y, x = self.index[i]
        f, lab, ig = self._scene(p)
        sl = (slice(y, y + self.patch), slice(x, x + self.patch))
        vv, vh = f[2, sl[0], sl[1]], f[3, sl[0], sl[1]]
        x_arr = np.stack([vv, vh, vv, vh, vv, vh, vv, vh])
        x_arr = (x_arr - self.med) / self.scale
        return {"x": torch.from_numpy(np.ascontiguousarray(x_arr)),
                "y": torch.from_numpy(np.ascontiguousarray(lab[sl][None])),
                "w": torch.from_numpy(np.ascontiguousarray((ig[sl] == 0).astype(np.float32)[None]))}


@torch.no_grad()
def predict(model, ds, batch=16):
    model.eval()
    ps, ys, ws = [], [], []
    for b in DataLoader(ds, batch_size=batch, shuffle=False):
        ps.append(torch.sigmoid(model(b["x"].to(DEVICE))).squeeze(1).cpu().numpy().ravel())
        ys.append(b["y"].squeeze(1).numpy().ravel())
        ws.append(b["w"].squeeze(1).numpy().ravel())
    return np.concatenate(ps), np.concatenate(ys).astype(np.uint8), np.concatenate(ws)


def search_thr(p, y, w):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.10, 0.91, 0.02):
        m = w > 0.5
        pred, true = p[m] >= t, y[m] > 0
        tp = float((pred & true).sum()); fp = float((pred & ~true).sum())
        fn = float((~pred & true).sum())
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def metrics_at(p, y, w, thr):
    m = w > 0.5
    pred, true = p[m] >= thr, y[m] > 0
    tp = float((pred & true).sum()); fp = float((pred & ~true).sum())
    fn = float((~pred & true).sum()); tn = float((~pred & ~true).sum())
    return {"f1": 2 * tp / (2 * tp + fp + fn + 1e-9),
            "iou": tp / (tp + fp + fn + 1e-9),
            "precision": tp / (tp + fp + 1e-9),
            "recall": tp / (tp + fn + 1e-9),
            "fpr": fp / (fp + tn + 1e-9),
            "threshold": float(thr), "n_pos": int(true.sum())}


def load_init(model, a_path):
    a_state = torch.load(a_path, map_location=DEVICE)
    state = {k: v for k, v in a_state.items() if k != "enc1.net.0.weight"}
    model.load_state_dict(state, strict=False)
    old = a_state["enc1.net.0.weight"]  # [24,2,3,3]
    with torch.no_grad():
        model.enc1.net[0].weight.copy_(old.repeat(1, 4, 1, 1))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-tag", default="temporal_D")
    args = ap.parse_args()

    stats = load_json(DATA / "stats.json")
    mm = resolve(load_json(TEMP)["recs"], ROOT)
    mm_train = [r for r in mm if r["event"] not in MM_TEST_EVENTS]
    mm_test = [r for r in mm if r["event"] in MM_TEST_EVENTS]
    if args.smoke:
        mm_train = mm_train[:8]
        args.epochs = 1
        log("SMOKE 模式：8 景、1 轮")

    med = np.array([stats["mm"]["med"][0], stats["mm"]["med"][1]] * 4, np.float32)
    scale = np.array([stats["mm"]["scale"][0], stats["mm"]["scale"][1]] * 4, np.float32)
    train_ds = TemporalDS(mm_train, med, scale, PATCH, train=True,
                          seed=args.seed, repeat=6)
    test_ds = TemporalDS(mm_test, med, scale, PATCH, train=False)
    log(f"MMFlood 训练 {len(mm_train)} 景 / 测试 {len(mm_test)} 景；"
        f"训练 patch {len(train_ds)}")

    torch.manual_seed(args.seed)
    model = UNet(8, BASE).to(DEVICE)
    load_init(model, DATA / "权重" / "multi_A_sen1.pt")

    pos = tot = 0
    step = max(1, len(train_ds) // 300)
    for i in range(0, len(train_ds), step):
        _, y, ig = train_ds._scene(train_ds.index[i][0])
        yy, ii = train_ds.index[i][1], train_ds.index[i][2]
        yb = y[yy:yy + PATCH, ii:ii + PATCH]
        ib = ig[yy:yy + PATCH, ii:ii + PATCH]
        tot += int((ib == 0).sum()); pos += int(((yb > 0) & (ib == 0)).sum())
    pw = min(max((tot - pos) / max(pos, 1), 1.0), 5.0)
    log(f"pos_weight={pw:.2f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    for ep in range(args.epochs):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        run = 0.0
        for b in loader:
            x, y, w = b["x"].to(DEVICE), b["y"].to(DEVICE), b["w"].to(DEVICE)
            opt.zero_grad()
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(
                logits, y, reduction="none",
                pos_weight=torch.tensor([pw], device=DEVICE))
            bce = (bce * w).sum() / w.sum().clamp(min=1.0)
            p = torch.sigmoid(logits) * w
            t = y * w
            dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
            (bce + dice).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            lv = float((bce + dice).item())
            if not np.isfinite(lv):
                raise RuntimeError(f"loss 非有限值：{lv}（ep{ep+1}）")
            run += lv
        log(f"  ep{ep + 1}/{args.epochs} loss={run / max(len(loader), 1):.4f}")

    weight = EXP / "04_权重" / f"{args.out_tag}.pt"
    torch.save(model.state_dict(), weight)

    # 源域：Sen1 单时相复制成 8 通道
    sen = resolve(load_json(DATA / "manifest_sen1.json"), DATA)
    events = sorted({r["event"] for r in sen})
    rng = np.random.default_rng(7); rng.shuffle(events)
    n_test = max(1, int(round(len(events) * 0.2)))
    n_val = max(1, int(round(len(events) * 0.15)))
    test_ev, val_ev = set(events[:n_test]), set(events[n_test:n_test + n_val])
    sen_val = [r for r in sen if r["event"] in val_ev]
    sen_test = [r for r in sen if r["event"] in test_ev]
    med2 = stats["sen1"]["med"]; scale2 = stats["sen1"]["scale"]
    pv, yv, wv = predict(model, Sen1AsTemporal(sen_val, med2, scale2))
    src_thr = search_thr(pv, yv, wv)
    pt, yt, wt = predict(model, Sen1AsTemporal(sen_test, med2, scale2))
    pm, ym, wm = predict(model, test_ds)
    mm_best = search_thr(pm, ym, wm)

    result = {
        "config": {"epochs": args.epochs, "lr": args.lr, "batch": args.batch,
                   "seed": args.seed, "freeze_bn": True, "input": "8ch-4dates",
                   "n_mm_train": len(mm_train)},
        "sen1_threshold": float(src_thr),
        "sen1_test": {"at_source_thr": metrics_at(pt, yt, wt, src_thr)},
        "mm_test": {"at_source_thr": metrics_at(pm, ym, wm, src_thr),
                    "at_best_thr": metrics_at(pm, ym, wm, mm_best)},
    }
    out = EXP / "03_结果" / f"{args.out_tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Sen1 F1={result['sen1_test']['at_source_thr']['f1']:.4f} | "
        f"MM source F1={result['mm_test']['at_source_thr']['f1']:.4f} | "
        f"MM best F1={result['mm_test']['at_best_thr']['f1']:.4f}")
    log(f"写出 {out} / {weight}")


if __name__ == "__main__":
    sys.path.insert(0, str(BEST / "04_代码"))
    from models import UNet  # noqa: E402
    main()

