"""跨区域迁移实验：欧洲（15 个激活）↔ 中美（2 个激活）。

目的：检验“在某一区域训练、直接用于另一区域农田洪水”的泛化能力，
对应总体目标中的“通过迁移学习识别其他区域异常受淹农田”。

协议：
  * 训练/测试按**地理区域**划分，而不是按折；
  * 三组配置（A0 原始标签 / B1 农田清洗 / B2 农田清洗+小洪水采样）同预算各跑一次；
  * 评价沿用 r2_evaluate（同一套农田核验标签 + 全口径参考），只是预测目录不同。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_ablation as RA  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

REGION = {
    "EMSR141": "Europe", "EMSR147": "Europe", "EMSR151": "Europe", "EMSR154": "Europe",
    "EMSR166": "Europe", "EMSR268": "Europe", "EMSR287": "Europe", "EMSR330": "Europe",
    "EMSR411": "Europe", "EMSR468": "Europe", "EMSR496": "Europe", "EMSR498": "Europe",
    "EMSR502": "Europe", "EMSR520": "Europe", "EMSR548": "Europe",
    "EMSR321": "CentralAmerica", "EMSR456": "CentralAmerica",
}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="eu2ca,ca2eu")
    ap.add_argument("--experiments", default="A0_raw_baseline,B1_farmland_clean,"
                                             "B2_farmland_clean_small_sample")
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
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    exp = RA.EXP
    out_root = exp / "03_结果" / "farmland_round2" / "transfer"
    out_root.mkdir(parents=True, exist_ok=True)

    stats = json.loads((RA.BEST / "03_数据包" / "stats.json").read_text(encoding="utf-8"))
    med = np.array([stats["mm"]["med"][0], stats["mm"]["med"][1]] * 4, np.float32)[:, None, None]
    scale = np.array([stats["mm"]["scale"][0], stats["mm"]["scale"][1]] * 4,
                     np.float32)[:, None, None]
    raw = RA.load_recs("mmflood_temporal_manifest.json")

    def region_of(rec):
        return REGION.get(rec["event"].rsplit("-", 1)[0], "Other")

    regions = sorted({region_of(r) for r in raw})
    counts = {k: sum(region_of(r) == k for r in raw) for k in regions}
    log(f"区域分布：{counts}")

    splits = {
        "eu2ca": ("Europe", "CentralAmerica"),
        "ca2eu": ("CentralAmerica", "Europe"),
    }
    rows = []
    for split in args.splits.split(","):
        train_region, test_region = splits[split]
        log(f"===== {split}: train={train_region} -> test={test_region} =====")
        # 每个配置自己的 manifest（A0 用原始标签，B* 用农田标签）
        for name in args.experiments.split(","):
            cfg = RA.CONFIGS[name]
            recs = RA.load_recs(cfg["manifest"])
            train_recs = [r for r in recs if region_of(r) == train_region]
            test_recs = [r for r in recs if region_of(r) == test_region]
            log(f"{split}/{name}: train={len(train_recs)} scenes, test={len(test_recs)} scenes")
            RA.WEIGHTS = out_root / "weights" / split
            RA.MAPS = out_root / split
            RA.WEIGHTS.mkdir(parents=True, exist_ok=True)
            RA.MAPS.mkdir(parents=True, exist_ok=True)
            weight = RA.train_one(name, cfg, 0, train_recs, med, scale, args)
            RA.infer_one(name, 0, weight, test_recs, med, scale, args)
            rows.append({"split": split, "train_region": train_region,
                         "test_region": test_region, "experiment": name,
                         "train_scenes": len(train_recs), "test_scenes": len(test_recs),
                         "weight": str(weight)})
    pd.DataFrame(rows).to_csv(out_root / "transfer_runs.csv", index=False,
                              encoding="utf-8-sig")
    (out_root / "transfer_config.json").write_text(
        json.dumps({"region_map": REGION, "splits": splits,
                    "region_scene_counts": counts, "args": vars(args)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成，结果在 {out_root}")


if __name__ == "__main__":
    main()
