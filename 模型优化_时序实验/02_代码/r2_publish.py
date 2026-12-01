"""发布第二轮成果到 模型优化_时序实验 目录（代码、核验表、图、缓存摘要）。

只做复制与清点，不修改任何源数据；第一轮目录不受影响。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

DELIVER_CODE = ["r2_inventory.py", "r2_cog.py", "r2_fetch_optical.py", "r2_fetch_cropland.py",
                "r2_review_labels.py", "r2_build_dataset.py", "r2_ablation.py",
                "r2_evaluate.py", "r2_figures.py", "r2_report.py", "r2_publish.py",
                "r2_validate.py", "r2_dw_sensitivity.py", "r2_transfer.py",
                "r2_optical_crosscheck.py", "r2_build_clean_labels.py",
                "r2_abnormal_eval.py", "r2_abnormal_eval2.py", "r2_two_stage.py",
                "r2_pipeline_fig.py", "r2_train_full.py",
                "run_farmland_round2.ps1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--copy-cache", action="store_true")
    args = ap.parse_args()
    exp, code, work = Path(args.exp), Path(args.code), Path(args.work)
    out = exp / "03_结果" / "farmland_round2"
    out.mkdir(parents=True, exist_ok=True)

    # 1) 代码
    dst_code = exp / "02_代码"
    dst_code.mkdir(parents=True, exist_ok=True)
    for name in DELIVER_CODE:
        src = code / name
        if src.exists():
            shutil.copy2(src, dst_code / name)
            print(f"代码 -> {dst_code / name}")

    # 2) 核验表与汇总
    dst_tab = out / "tables"
    dst_tab.mkdir(parents=True, exist_ok=True)
    for src in sorted((work / "tables").glob("*.csv")):
        shutil.copy2(src, dst_tab / src.name)
        print(f"表 -> {dst_tab / src.name}")
    for name in ("raw_inventory_scene.csv", "raw_inventory_event.csv",
                 "raw_inventory_summary.json", "raw_inventory_focus.csv"):
        src = work / "inventory" / name
        if src.exists():
            shutil.copy2(src, dst_tab / name)
            print(f"表 -> {dst_tab / name}")

    # 3) 清洗对比图（逐景）
    dst_fig = out / "cleaning_panels"
    dst_fig.mkdir(parents=True, exist_ok=True)
    figs = sorted((work / "figs" / "review").glob("*.png"))
    for src in figs:
        shutil.copy2(src, dst_fig / src.name)
    print(f"对比图 {len(figs)} 张 -> {dst_fig}")

    # 4) 光学元数据（选择依据）
    opt_meta = work / "optical" / "optical_meta.jsonl"
    if opt_meta.exists():
        rows = [json.loads(l) for l in opt_meta.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        keep = []
        for r in rows:
            if r.get("status") != "ok":
                keep.append({"scene": r["scene"], "event": r.get("event"),
                             "status": r.get("status"), "error": r.get("error")})
                continue
            keep.append({"scene": r["scene"], "event": r.get("event"),
                         "status": "ok",
                         "pre": r.get("pre_item"), "pre2": r.get("pre2_item"),
                         "post": r.get("post_item"), "post2": r.get("post2_item"),
                         "search_mode": r.get("search_mode"),
                         "selection_rule": r.get("selection_rule"),
                         "worldcover_crop_frac_on_land": r.get("worldcover_crop_frac_on_land"),
                         "cache_bytes": r.get("cache_bytes")})
        (out / "optical_selection.json").write_text(
            json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"光学选择记录 -> {out / 'optical_selection.json'}")

    # 5) 规则文件
    rules = {
        "rule_id": "farmland_round2_v1",
        "classes": {"0": "背景", "1": "农田内确认洪水", "2": "疑似洪水",
                    "3": "永久水体", "4": "农田外水体", "5": "不可评价"},
        "farmland_mask": "ESA WorldCover 2021 v200 类别 40 = Cropland（Dynamic World 需 GEE 鉴权，本环境不可达，以此替代）",
        "optical_source": "AWS Open Data sentinel-cogs / e84-earth-search-sentinel-data 的 Sentinel-2 L2A COG，"
                          "经 Earth Search STAC 检索，按 AOI 内 SCL 云量选片",
        "selection": "灾前取最接近事件的可用清晰影像；灾后取最早可用影像（洪水范围随时间衰减）；"
                     "云多时补一景最低云量影像做逐像元互补；灾前另取更早一景判永久水体",
        "decision_rules": [
            "光学可用像元 <25%：SAR 强水体则记疑似，否则记不可评价",
            "无光学：农田占比 <15% 记农田外；水系占比 >=60% 且三期均为水记永久水体；"
            "SAR 强水体记疑似；第一轮保留且非常年水体记事疑似；其余记不可评价",
            "有光学：农田占比 <15% 记农田外水体；水系主导记永久水体；"
            "灾前灾后均水且无提升记永久水体；",
            "有光学：新增水体比例 >=25%（或强新增 >=15% 且灾后水体 >=35%）时，"
            "若农田占比 >=30% 且距水系/农田外水体 <=50 像元，记农田内确认洪水；"
            "距水源较远则记疑似（可能为灌溉/蓄水）；农田占比不足记农田外水体",
            "有光学：灾后水体 >=50% 且新增 >=15%，或灾后水体 >=60% 且 SAR 强，记疑似",
            "有光学且可评价比例 >=50%，灾后水体 <=15% 且新增 <=10% 且 SAR 弱，记背景（降级）",
        ],
        "training_label": "label_farmland_train = 1 当类别 1/2；忽略类别 3/4/5、云、无数据、原始 ignore",
        "eval_mask": "farmland_eval_mask = 农田内 且 类别 0/1/2 且 无云 且 非无数据 且 非原始 ignore",
        "all_scope": "label_water_all = 1 当类别 1/2/4；eval_all_mask 用于小洪水全口径比较",
        "limitation": "冻结版标签仍是 CEMS 派生；光学复核受重访与云量限制，2015-2016 年 6 个事件无 Sentinel-2 存档",
    }
    (out / "cleaning_rules.json").write_text(json.dumps(rules, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"规则 -> {out / 'cleaning_rules.json'}")

    if args.copy_cache:
        dst_cache = exp / "01_数据" / "farmland_optical_cache"
        dst_cache.mkdir(parents=True, exist_ok=True)
        n = 0
        for src in sorted((work / "optical").glob("*.npz")):
            shutil.copy2(src, dst_cache / src.name)
            n += 1
        print(f"光学缓存 {n} 个 -> {dst_cache}")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"结果目录体积 {total/1e6:.1f} MB")


if __name__ == "__main__":
    main()
