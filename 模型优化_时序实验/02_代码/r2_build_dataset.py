"""生成第二轮（农田专属）清洗后的 NPZ 数据集，不覆盖第一轮目录。

输入：第一轮清洗 NPZ + work/labels 的 farmland 判读结果
输出：01_数据/mmflood_temporal_farmland_npz/<scene>.npz
      keys: features, label, ignore（原始，未改动）
            label_clean, ignore_clean, clean_action（第一轮，原样复制）
            farmland_label_clean, farmland_eval_mask,
            label_farmland_train, ignore_farmland_train,
            review_action, object_id, cropland, hydro（第二轮新增）
并写出 manifest 与逐景校验表。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COPY_FROM_ROUND1 = ["features", "label", "ignore", "label_clean", "ignore_clean",
                    "clean_action", "cleaning_rule"]
COPY_FROM_REVIEW = ["farmland_label_clean", "farmland_eval_mask", "label_farmland_train",
                    "ignore_farmland_train", "label_water_all", "ignore_water_all",
                    "eval_all_mask", "review_action", "object_id", "cropland", "hydro"]


def digest(a: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    src = exp / "01_数据" / "mmflood_temporal_clean_mine_npz"
    dst = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    dst.mkdir(parents=True, exist_ok=True)
    lab_dir = work / "labels"
    files = sorted(src.glob("*.npz"))
    rows, recs = [], []
    for p in files:
        stem = p.stem
        lp = lab_dir / f"{stem}.npz"
        with np.load(p, allow_pickle=True) as z:
            base = {k: z[k] for k in z.files if k in COPY_FROM_ROUND1}
        if not lp.exists():
            rows.append({"scene": stem, "status": "missing_review"})
            continue
        with np.load(lp, allow_pickle=True) as z:
            rev = {k: z[k] for k in z.files if k in COPY_FROM_REVIEW}
        missing = [k for k in COPY_FROM_REVIEW if k not in rev]
        if missing:
            rows.append({"scene": stem, "status": f"missing_keys:{','.join(missing)}"})
            continue
        out = dict(base)
        out.update(rev)
        out["rule_version"] = np.array("farmland_round2_v1")
        np.savez_compressed(dst / f"{stem}.npz", **out)
        r = {"scene": stem, "status": "ok",
             "event": stem.split("_")[0],
             "activation": stem.split("_")[0].rsplit("-", 1)[0],
             "label_md5": digest(out["label"]),
             "features_md5": digest(out["features"]),
             "px_farmland_pos": int((out["label_farmland_train"] > 0).sum()),
             "px_eval": int(out["farmland_eval_mask"].sum()),
             "px_farmland_confirmed": int((out["farmland_label_clean"] == 1).sum()),
             "px_farmland_suspected": int((out["farmland_label_clean"] == 2).sum()),
             "bytes": (dst / f"{stem}.npz").stat().st_size}
        rows.append(r)
        recs.append({"event": r["event"], "activation": r["activation"], "scene": stem,
                     "path": str((dst / f"{stem}.npz").resolve()),
                     "label_source": "farmland_round2_v1"})
    df = pd.DataFrame(rows)
    df.to_csv(work / "tables" / "dataset_build_check.csv", index=False, encoding="utf-8-sig")
    (exp / "01_数据" / "mmflood_temporal_farmland_manifest.json").write_text(
        json.dumps({"recs": recs, "rule_version": "farmland_round2_v1",
                    "source": "mmflood_temporal_clean_mine_npz + farmland review",
                    "note": "原始 label/ignore 与第一轮 label_clean/ignore_clean 均原样保留"},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    ok = int((df.status == "ok").sum())
    print(f"写出 {ok}/{len(files)} 景 -> {dst}")
    if ok:
        print(df[df.status == "ok"][["px_farmland_confirmed", "px_farmland_suspected", "px_eval"]]
              .sum().to_string())
    bad = df[df.status != "ok"]
    if len(bad):
        print("未完成：")
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
