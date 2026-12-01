"""两阶段流水线结果图（可读版）：放大到"农田积水候选"最密集处，用离散配色显示分类。"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from skimage.measure import label as cc_label, regionprops

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.stdout.reconfigure(encoding="utf-8")
EXP = Path(r"D:\10329\Videos\2027大创\hubei-flood-temporal-unet-master\hubei-flood-temporal-unet-master\模型优化_时序实验")
WORK = EXP / "01_数据" / "farmland_work"
FL = EXP / "01_数据" / "mmflood_temporal_flood_npz"
OUT = EXP / "03_结果" / "farmland_round2" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

sc = pd.read_csv(WORK / "tables" / "flood_pipeline_scenes.csv")
picked = list(dict.fromkeys(sc.sort_values("n_cropland", ascending=False)["scene"].head(2).tolist()
                            + sc.sort_values("n_river", ascending=False)["scene"].head(1).tolist()
                            + ["EMSR502-5_EMSR502-5-2"]))
print("代表性场景:", picked)

CMAP = ListedColormap(["#2b7bba", "#d1495b", "#f0a30a"])   # 2河流 3农田 4其他


def zoom_window(cls, size=260):
    """找 class==3 最大对象中心，返回裁剪窗口。"""
    cc = cc_label(cls == 3, connectivity=2)
    props = regionprops(cc)
    if not props:
        return None
    r = max(props, key=lambda x: x.area)
    cy, cx = r.centroid
    h, w = cls.shape
    y0 = int(np.clip(cy - size // 2, 0, max(h - size, 0)))
    x0 = int(np.clip(cx - size // 2, 0, max(w - size, 0)))
    return y0, min(y0 + size, h), x0, min(x0 + size, w)


fig, axes = plt.subplots(len(picked), 4, figsize=(16, 4.3 * len(picked)))
if len(picked) == 1:
    axes = np.array([axes])
for row, scene in zip(axes, picked):
    with np.load(FL / f"{scene}.npz", allow_pickle=True) as z:
        vv = z["features"][0]
        cls = z["flood_class"]
        we = z["water_event"] > 0
        permw = z["permanent_water"] > 0
    with np.load(EXP / "01_数据" / "mmflood_temporal_farmland_npz" / f"{scene}.npz",
                 allow_pickle=True) as f:
        crop = f["cropland"] > 0
    win = zoom_window(cls) or (0, cls.shape[0], 0, cls.shape[1])
    y0, y1, x0, x1 = win
    sub_vv = vv[y0:y1, x0:x1]
    sub_cls = cls[y0:y1, x0:x1]
    sub_we = we[y0:y1, x0:x1]
    sub_perm = permw[y0:y1, x0:x1]
    sub_crop = crop[y0:y1, x0:x1]
    # 1 事件 VV
    row[0].imshow(sub_vv, cmap="gray", vmin=-25, vmax=0)
    row[0].set_title("事件期 VV (dB)", fontsize=9)
    # 2 水体类型
    wmap = np.where(sub_perm, 1, np.where(sub_we, 2, 0))
    row[1].imshow(wmap, cmap=ListedColormap(["#f0f0f0", "#2b7bba", "#f6d55c"]), vmin=0, vmax=2)
    row[1].set_title("事件期水体：黄=新水 蓝=永久", fontsize=9)
    # 3 分类（只画对象）
    cls_show = np.ma.masked_where(sub_cls == 0, sub_cls)
    row[2].imshow(np.zeros_like(sub_cls), cmap="Greys", vmin=0, vmax=1)
    row[2].imshow(cls_show, cmap=CMAP, vmin=2, vmax=4)
    row[2].set_title("阶段二：红=河流 蓝=农田 橙=其他", fontsize=9)
    # 4 农田 + 对象
    row[3].imshow(sub_crop, cmap="Greys", vmin=0, vmax=1.2, alpha=0.5)
    row[3].imshow(cls_show, cmap=CMAP, vmin=2, vmax=4)
    row[3].set_title("农田掩膜(灰) + 候选对象", fontsize=9)
    for a in row:
        a.axis("off")
    n3 = int((cls == 3).sum()); n2 = int((cls == 2).sum()); n4 = int((cls == 4).sum())
    row[0].text(-0.06, 0.5, f"{scene}\n像元: 农田{n3} 河流{n2} 其他{n4}\n(放大 {x1-x0}×{y1-y0})",
                transform=row[0].transAxes, fontsize=7.5, va="center", ha="right")
handles = [mpatches.Patch(color="#d1495b", label="河流漫溢候选"),
           mpatches.Patch(color="#2b7bba", label="农田积水候选"),
           mpatches.Patch(color="#f0a30a", label="其他新水")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.suptitle("两阶段流水线：事件期水体 → 异常新水 → 候选分类（放大到候选最密集处）", fontsize=12)
fig.tight_layout(rect=[0, 0.03, 1, 0.97])
p = OUT / "two_stage_pipeline_examples.png"
fig.savefig(p, dpi=115, bbox_inches="tight")
print("saved", p)
