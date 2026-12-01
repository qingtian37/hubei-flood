"""第二轮数据自动校验：与第一轮逐像元一致性、标签与掩膜自洽性、表-数据交叉核对。

用法：python r2_validate.py --exp <模型优化_时序实验> --work <farmland_work>
输出：<work>/tables/validation_round2.json（同时打印摘要）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")


def md5(a: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    exp, work = Path(args.exp), Path(args.work)
    r1 = exp / "01_数据" / "mmflood_temporal_clean_mine_npz"
    r2 = exp / "01_数据" / "mmflood_temporal_farmland_npz"
    files = sorted(r2.glob("*.npz"))
    res = {"n_files": len(files), "checks": {}, "errors": [], "warnings": []}

    def err(msg):
        res["errors"].append(msg)

    def warn(msg):
        res["warnings"].append(msg)

    n_feat_same = n_label_same = n_ignore_same = 0
    px_pos = px_pos_in_label = px_pos_in_ignore = 0
    px_eval = px_eval_in_crop = px_eval_pos = px_eval_pos_in_label = 0
    bad_class = 0
    all_scope_bad = 0
    scene_px = {}
    for p in files:
        stem = p.stem
        p1 = r1 / f"{stem}.npz"
        if not p1.exists():
            err(f"{stem}: 缺第一轮文件")
            continue
        with np.load(p1, allow_pickle=True) as z1:
            f1, l1, i1 = z1["features"], z1["label"], z1["ignore"]
        with np.load(p, allow_pickle=True) as z2:
            keys = set(z2.files)
            need = {"features", "label", "ignore", "label_clean", "ignore_clean",
                    "clean_action", "farmland_label_clean", "farmland_eval_mask",
                    "label_farmland_train", "ignore_farmland_train", "label_water_all",
                    "ignore_water_all", "eval_all_mask", "review_action", "object_id",
                    "cropland", "hydro"}
            miss = need - keys
            if miss:
                err(f"{stem}: 缺字段 {sorted(miss)}")
                continue
            f2, l2, i2 = z2["features"], z2["label"], z2["ignore"]
            cls = z2["farmland_label_clean"]
            ev = z2["farmland_eval_mask"] > 0
            yt = z2["label_farmland_train"] > 0
            it = z2["ignore_farmland_train"] > 0
            crop = z2["cropland"] > 0
            yw = z2["label_water_all"] > 0
            ew = z2["eval_all_mask"] > 0
        n_feat_same += int(md5(f1) == md5(f2))
        n_label_same += int(md5(l1) == md5(l2))
        n_ignore_same += int(md5(i1) == md5(i2))
        pos = int(yt.sum())
        px_pos += pos
        px_pos_in_label += int((yt & (l2 > 0)).sum())
        px_pos_in_ignore += int((yt & it).sum())
        ev_n = int(ev.sum())
        px_eval += ev_n
        px_eval_in_crop += int((ev & crop).sum())
        px_eval_pos += int((ev & yt).sum())
        px_eval_pos_in_label += int((ev & yt & (l2 > 0)).sum())
        bad_class += int((~np.isin(cls, [0, 1, 2, 3, 4, 5])).sum())
        all_scope_bad += int((yw & (ew == 0)).sum())
        scene_px[stem] = {"pos": pos, "eval": ev_n, "cls1": int((cls == 1).sum()),
                          "cls2": int((cls == 2).sum()), "cls3": int((cls == 3).sum()),
                          "cls4": int((cls == 4).sum()), "cls5": int((cls == 5).sum())}

    res["checks"] = {
        "features_identical_to_round1": f"{n_feat_same}/{len(files)}",
        "label_identical_to_round1": f"{n_label_same}/{len(files)}",
        "ignore_identical_to_round1": f"{n_ignore_same}/{len(files)}",
        "train_positive_px": px_pos,
        "train_positive_inside_original_label_frac": px_pos_in_label / max(px_pos, 1),
        "train_positive_inside_own_ignore": px_pos_in_ignore,
        "eval_px": px_eval,
        "eval_inside_cropland_frac": px_eval_in_crop / max(px_eval, 1),
        "eval_positive_px": px_eval_pos,
        "eval_positive_in_original_label_frac": px_eval_pos_in_label / max(px_eval_pos, 1),
        "invalid_class_px": bad_class,
        "all_scope_positive_outside_mask": all_scope_bad,
    }
    if n_feat_same != len(files):
        err("features 与第一轮不一致")
    if n_label_same != len(files):
        err("label 与第一轮不一致")
    if n_ignore_same != len(files):
        err("ignore 与第一轮不一致")
    if px_pos_in_label < px_pos:
        err("农田训练正类越出原始正类")
    if px_pos_in_ignore > 0:
        err("农田训练正类与 ignore 重叠")
    if px_eval_in_crop < px_eval:
        err("评价掩膜越出农田掩膜")
    if px_eval_pos and px_eval_pos_in_label < px_eval_pos:
        err("评价正类越出原始正类")
    if bad_class:
        err("类别编码越界")
    if all_scope_bad:
        err("全口径正类落在评价掩膜之外")

    # 表与数据交叉核对
    tab = work / "tables" / "scene_review_summary.csv"
    if tab.exists():
        t = pd.read_csv(tab).set_index("scene")
        mismatch = []
        for s, v in scene_px.items():
            if s not in t.index:
                mismatch.append(f"{s}: 缺汇总行")
                continue
            if int(t.loc[s, "px_train_positive"]) != v["pos"]:
                mismatch.append(f"{s}: 训练正类不符")
            if int(t.loc[s, "px_eval"]) != v["eval"]:
                mismatch.append(f"{s}: 评价掩膜不符")
            for c, col in ((1, "px_confirmed"), (2, "px_suspected"), (3, "px_permanent"),
                           (4, "px_outside"), (5, "px_unevaluable")):
                if int(t.loc[s, col]) != v[f"cls{c}"]:
                    mismatch.append(f"{s}: 类别{c}统计不符")
        res["checks"]["table_matches_npz"] = f"{len(scene_px)-len(mismatch)}/{len(scene_px)}"
        if mismatch:
            res["errors"].extend(mismatch[:50])
    else:
        warn("未找到 scene_review_summary.csv，跳过表-数据核对")

    res["ok"] = len(res["errors"]) == 0
    out = work / "tables" / "validation_round2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["checks"], ensure_ascii=False, indent=2))
    print("errors:", len(res["errors"]), "warnings:", len(res["warnings"]))
    for e in res["errors"][:20]:
        print("  ERR", e)
    for w in res["warnings"][:10]:
        print("  WARN", w)
    print("通过" if res["ok"] else "未通过", "->", out)


if __name__ == "__main__":
    main()
