"""交叉核对：本会话用 AWS STAC 选出的成像日期 vs 并行流程用 Copernicus Browser/GEE 选出的日期。

只做一致性核对，不改变任何标签。输出 03_结果/farmland_round2/optical_selection_crosscheck.csv
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
EXP = Path(r"D:\10329\Videos\2027大创\hubei-flood-temporal-unet-master\hubei-flood-temporal-unet-master\模型优化_时序实验")
OUT = EXP / "03_结果" / "farmland_round2"

mine = {}
meta = OUT / "optical_selection.json"
for r in json.loads(meta.read_text(encoding="utf-8")):
    if r.get("status") != "ok":
        continue
    mine[r["scene"]] = {
        "my_pre": (r.get("pre") or {}).get("date"),
        "my_post": (r.get("post") or {}).get("date"),
        "my_pre_cloud": (r.get("pre") or {}).get("aoi_cloud"),
        "my_post_cloud": (r.get("post") or {}).get("aoi_cloud"),
    }

theirs = {}
base = EXP / "01_数据" / "external_s2"
if base.exists():
    for scene in sorted(os.listdir(base)):
        rec = {}
        for period in ("pre", "post"):
            files = sorted(glob.glob(os.path.join(str(base), scene, period, "*B03*")))
            if files:
                m = re.match(r"(\d{4}-\d{2}-\d{2})", os.path.basename(files[0]))
                rec[f"their_{period}"] = m.group(1) if m else None
            mask = os.path.join(str(base), scene, period, "derived", "cloud_shadow_mask.tif")
            rec[f"their_{period}_masked_frac"] = None
            if os.path.exists(mask):
                import rasterio
                import numpy as np
                with rasterio.open(mask) as ds:
                    a = ds.read(1)
                rec[f"their_{period}_masked_frac"] = round(float((a == 1).mean()), 3)
        theirs[scene] = rec

base_ee = EXP / "01_数据" / "external_s2_ee"
if base_ee.exists():
    for p in sorted(glob.glob(str(base_ee / "*" / "*" / "selection_metadata.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        rec = theirs.setdefault(d["scene"], {})
        rec[f"their_{d['period']}"] = d["date"]
        rec[f"their_{d['period']}_usable_pct"] = d.get("usable_percent_of_product")
        rec[f"their_{d['period']}_cloud_pct"] = d.get("cloud_percent_of_product")

rows = []
for scene in sorted(set(mine) | set(theirs)):
    r = {"scene": scene}
    r.update(mine.get(scene, {}))
    r.update(theirs.get(scene, {}))
    r["pre_date_match"] = (r.get("my_pre") == r.get("their_pre")) if (r.get("my_pre") and r.get("their_pre")) else None
    r["post_date_match"] = (r.get("my_post") == r.get("their_post")) if (r.get("my_post") and r.get("their_post")) else None
    rows.append(r)
df = pd.DataFrame(rows).sort_values("scene")
df.to_csv(OUT / "optical_selection_crosscheck.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(df[["scene", "my_pre", "their_pre", "my_post", "their_post", "post_date_match"]].to_string(index=False))
both = df.dropna(subset=["post_date_match"])
print(f"\n可比较 {len(both)} 景：post 日期一致 {int(both.post_date_match.sum())} 景，"
      f"pre 日期一致 {int(both.pre_date_match.fillna(False).sum())} 景")
