"""下载 Sen1Floods11 v1.1 手工标注子集（HandLabeled）。

来源：https://storage.googleapis.com/sen1floods11/（匿名可读，实测 2026-11-30）
内容：446 个 512x512 chip，覆盖 11 国 446 场洪水事件，由地貌学家逐像元手工标注。
      S1Hand 双极化 SAR / S2Hand 光学 / LabelHand 标签(-1无效,0无水,1有水)
用法：python r2_fetch_sen1floods11.py [--out DIR] [--workers 8] [--dry-run]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import sys
import time
import urllib.parse
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
BASE = "https://storage.googleapis.com/sen1floods11/"
SUBSETS = ["S1Hand", "S2Hand", "LabelHand"]


def listall(prefix: str) -> list[tuple[str, int]]:
    tok, keys = None, []
    while True:
        url = BASE + "?list-type=2&max-keys=1000&prefix=" + urllib.parse.quote(prefix)
        if tok:
            url += "&continuation-token=" + urllib.parse.quote(tok)
        with urllib.request.urlopen(url, timeout=90) as r:
            x = r.read().decode()
        keys += [(k, int(s)) for k, s in zip(re.findall(r"<Key>(.*?)</Key>", x),
                                             re.findall(r"<Size>(.*?)</Size>", x))]
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not m:
            return keys
        tok = m.group(1)


def fetch_one(key: str, size: int, outdir: str, retries: int = 3) -> tuple[str, bool, float]:
    dst = os.path.join(outdir, os.path.basename(key))
    if os.path.exists(dst) and abs(os.path.getsize(dst) - size) <= 1024:
        return key, True, 0.0
    t0 = time.time()
    for a in range(retries):
        try:
            tmp = dst + ".part"
            req = urllib.request.Request(BASE + urllib.parse.quote(key),
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dst)
            return key, True, time.time() - t0
        except Exception as e:  # noqa: BLE001
            if a == retries - 1:
                print(f"  FAIL {os.path.basename(key)}: {type(e).__name__} {e}", flush=True)
                return key, False, time.time() - t0
            time.sleep(2 * (a + 1))
    return key, False, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\10329\Videos\2027大创\hubei-flood-temporal-unet-master\hubei-flood-temporal-unet-master\模型优化_时序实验\01_数据\sen1floods11")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    plan = []
    for s in SUBSETS:
        p = f"v1.1/data/flood_events/HandLabeled/{s}/"
        ks = listall(p)
        tot = sum(sz for _, sz in ks)
        print(f"{s}: {len(ks)} files, {tot/1e6:.1f} MB", flush=True)
        plan += [(s, k, sz) for k, sz in ks]

    grand = sum(sz for _, _, sz in plan)
    print(f"合计 {len(plan)} 文件 / {grand/1e6:.1f} MB -> {a.out}", flush=True)
    if a.dry_run:
        return

    for s in SUBSETS:
        os.makedirs(os.path.join(a.out, s), exist_ok=True)

    ok = fail = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch_one, k, sz, os.path.join(a.out, s)): (s, k)
                for s, k, sz in plan}
        for i, f in enumerate(cf.as_completed(futs), 1):
            _, good, _ = f.result()
            ok += good
            fail += int(not good)
            if i % 100 == 0 or i == len(plan):
                el = time.time() - t0
                rate = ok / max(el, 1e-6)
                print(f"  {i}/{len(plan)} ok={ok} fail={fail} "
                      f"{el/60:.1f}min {rate:.1f} files/s", flush=True)
    print(f"完成 ok={ok} fail={fail} 用时 {(time.time()-t0)/60:.1f} min", flush=True)

    # 写一份索引，方便后续按国家/事件划分
    idx = os.path.join(a.out, "index.csv")
    with open(idx, "w", encoding="utf-8") as f:
        f.write("subset,file,size\n")
        for s, k, sz in sorted(plan):
            f.write(f"{s},{os.path.basename(k)},{sz}\n")
    print("索引:", idx, flush=True)


if __name__ == "__main__":
    main()
