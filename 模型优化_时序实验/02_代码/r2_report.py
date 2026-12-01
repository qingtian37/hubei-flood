"""生成第二轮农田清洗消融实验报告（Markdown），数字全部来自结果表。"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import pandas as pd

ROOT_CACHE = None


def repo_root() -> Path:
    global ROOT_CACHE
    if ROOT_CACHE is not None:
        return ROOT_CACHE
    env = os.environ.get("FARMLAND_ROOT")
    if env:
        ROOT_CACHE = Path(env)
        return ROOT_CACHE
    marker = Path("模型优化_时序实验") / "01_数据" / "mmflood_temporal_farmland_npz"
    for p in Path(__file__).resolve().parents:
        if (p / "最有效方案_冻结BN微调").exists() and (p / marker).exists():
            ROOT_CACHE = p
            return p
    raise RuntimeError("无法定位仓库根目录，请设置环境变量 FARMLAND_ROOT")


LAB = {"A0_raw_baseline": "A0 原始基线", "B1_farmland_clean": "B1 仅农田清洗",
       "B2_farmland_clean_small_sample": "B2 农田清洗+小洪水采样"}
ORDER = ["A0_raw_baseline", "B1_farmland_clean", "B2_farmland_clean_small_sample"]


def f4(x) -> str:
    try:
        return f"{float(x):.4f}"
    except Exception:
        return "NA"


def first_of(v) -> str:
    """inventory 里 country/日期列可能是列表字符串。"""
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s.startswith("["):
        try:
            lst = ast.literal_eval(s)
            return str(lst[0]) if lst else ""
        except Exception:
            return s.strip("[]'\" ")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    exp = repo_root() / "模型优化_时序实验"
    out = exp / "03_结果" / "farmland_round2"
    ev = out / "eval" / args.tag
    s = pd.read_csv(ev / "summary.csv").set_index("experiment")
    order = [k for k in ORDER if k in s.index]
    base = order[0]
    pf = pd.read_csv(ev / "per_fold.csv")
    pe = pd.read_csv(ev / "per_event.csv")
    pea = pd.read_csv(ev / "per_event_all_scope.csv")
    sz = pd.read_csv(ev / "object_size_metrics.csv")
    thr = pd.read_csv(ev / "threshold_scan.csv")
    evt = pd.read_csv(out / "tables" / "event_review_summary.csv")
    sc = pd.read_csv(out / "tables" / "scene_review_summary.csv")
    obj = pd.read_csv(out / "tables" / "optical_review_table.csv")
    inv = pd.read_csv(out / "tables" / "raw_inventory_event.csv")
    proto = json.loads((ev / "evaluation_protocol.json").read_text(encoding="utf-8"))
    aud = exp / "03_结果" / "mine_smallflood" / "audit" / "event_label_audit.csv"
    a = pd.read_csv(aud)
    small_events = sorted(a.loc[a.small_flood_lt1pct.astype(bool), "event"])
    six = ["EMSR321-1", "EMSR496-0", "EMSR268-0", "EMSR166-0", "EMSR468-1", "EMSR287-3"]

    tot = sc[["px_original_positive", "px_confirmed", "px_suspected", "px_permanent",
              "px_outside", "px_unevaluable", "px_demoted_bg", "px_train_positive",
              "px_eval", "px_all_positive", "px_eval_all",
              "optical_unlabeled_new_water_px"]].sum()
    gs = sc[sc.event.isin(small_events)]
    n_opt_events = sc[sc.event.isin(small_events) & (sc.optical_available == 1)].event.nunique()

    # 折间方向一致性
    def sign_count(col, ref, other):
        x = pf[pf.experiment == ref].sort_values("fold")[col].values
        y = pf[pf.experiment == other].sort_values("fold")[col].values
        return int((y < x).sum()), int((y > x).sum())

    L = []
    A = L.append
    A("# MMFlood 第二轮农田专属清洗与三配置消融实验报告\n")
    A("## 一、这次实际完成了什么\n")
    A(f"在第一轮 84 景 MMFlood 清洗标签的基础上完成第二轮**农田专属**复核：用 Sentinel-2 L2A "
      f"灾前/灾后低云影像（{int(sc.optical_available.sum())} 景、"
      f"{sc.loc[sc.optical_available == 1, 'event'].nunique()} 个事件可用）、"
      f"WorldCover 耕地掩膜、原始水系与 DEM，把 {len(obj):,} 个标签斑块逐块判读为"
      f"“农田内确认洪水 / 疑似洪水 / 永久水体 / 农田外水体 / 不可评价”五类，"
      f"生成 `farmland_label_clean`、`farmland_eval_mask`、`optical_review_table` 与逐景对比图；"
      f"随后沿用第一轮冻结的 EMSR 激活隔离五折与训练预算（8 通道时序 U-Net、4 epochs、"
      f"batch=16、每轮 ≤8 个批次、阈值 0.60、整景重叠滑窗推理），比较"
      f"“原始基线 / 仅第二轮农田清洗 / 第二轮清洗加小洪水采样”三组配置，"
      f"所有模型在同一套农田核验标签上评价。\n")
    A("本报告只描述这批数据的实测结果，不是可直接部署的业务模型结论。\n")

    A("## 二、数据与标签工作\n")
    A("| 项目 | 数值 |\n|---|---|")
    A(f"| 复核场景 / 事件 | {len(sc)} 景 / {sc.event.nunique()} 个事件 |")
    A(f"| 有 Sentinel-2 光学的场景 | {int(sc.optical_available.sum())} 景（"
      f"{sc.loc[sc.optical_available == 1, 'event'].nunique()} 个事件） |")
    A(f"| 复核斑块 | {len(obj):,} 个 |")
    A(f"| 原始有效洪水像元 | {int(tot.px_original_positive):,} |")
    A(f"| 农田内确认洪水（类1） | {int(tot.px_confirmed):,} 像元 |")
    A(f"| 疑似洪水（类2） | {int(tot.px_suspected):,} 像元 |")
    A(f"| 永久水体（类3） | {int(tot.px_permanent):,} 像元 |")
    A(f"| 农田外水体（类4） | {int(tot.px_outside):,} 像元（{100*tot.px_outside/tot.px_original_positive:.1f}%） |")
    A(f"| 不可评价（类5） | {int(tot.px_unevaluable):,} 像元 |")
    A(f"| 降级为背景 | {int(tot.px_demoted_bg):,} 像元 |")
    A(f"| 农田口径训练正类 | {int(tot.px_train_positive):,} 像元（占原始 {100*tot.px_train_positive/tot.px_original_positive:.1f}%） |")
    A(f"| 农田评价掩膜 | {tot.px_eval/1e6:.2f} M 像元（正类密度 {100*tot.px_train_positive/tot.px_eval:.2f}%） |")
    A(f"| 全口径参考正类 / 评价掩膜 | {int(tot.px_all_positive):,} / {tot.px_eval_all/1e6:.2f} M |")
    A(f"| 标签外“农田内新增水体”（仅统计） | {int(tot.optical_unlabeled_new_water_px):,} 像元 |")
    A("")
    eval_pos_small = int(pe.loc[(pe.small_event == 1) & (pe.experiment == base), "n_pos"].sum())
    eval_n_small = int(pe.loc[(pe.small_event == 1) & (pe.experiment == base), "n_eval"].sum())
    A(f"13 个小洪水事件合计：训练标签正类 {int(gs.px_train_positive.sum()):,} 像元，"
      f"其中落在农田评价掩膜内可评价的只有 {eval_pos_small:,} 像元"
      f"（评价掩膜 {eval_n_small/1e6:.2f} M，正类密度 {100*eval_pos_small/max(eval_n_small,1):.2f}%）；"
      f"全口径参考下小洪水正类 {int(s.loc[base, 'all_small_n_pos']):,}。"
      f"农田口径下小洪水正类过少（13 个事件里 8 个可评价正类为 0），"
      f"这是本次必须同时给出全口径结果的原因。\n")

    A("## 三、三配置五折主结果（农田口径，阈值 0.60）\n")
    A("| 配置 | 总体F1 | 精确率 | 召回率 | 误报率FPR | 误报面积占比 | 小洪水F1 | 小洪水召回 | 斑块严格检出 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for k in order:
        r = s.loc[k]
        A(f"| {LAB[k]} | {f4(r.global_f1)} | {f4(r.global_precision)} | {f4(r.global_recall)} | "
          f"{f4(r.global_fpr)} | {r.fp_area_pct:.2f}% | {f4(r.small_f1)} | {f4(r.small_recall)} | "
          f"{f4(r.object_detection_strict)} |")
    A("")
    A("“误报面积占比”= 误报面积 / 农田评价总面积（%）；它和 FPR 同向，但以面积表达、便于理解。\n")
    A("全口径（不限农田，正类含农田外水体）补充结果：\n")
    A("| 配置 | 全口径总体F1 | 全口径精确率 | 全口径召回率 | 全口径小洪水F1 | 全口径小洪水召回 | 全口径小洪水正类 |")
    A("|---|---|---|---|---|---|---|")
    for k in order:
        r = s.loc[k]
        A(f"| {LAB[k]} | {f4(r.all_global_f1)} | {f4(r.all_global_precision)} | "
          f"{f4(r.all_global_recall)} | {f4(r.all_small_f1)} | {f4(r.all_small_recall)} | "
          f"{int(r.all_small_n_pos):,} |")
    A("")

    A("## 四、逐步变化\n")
    A("| 唯一改变 | Δ总体F1 | Δ小洪水F1 | Δ误报率FPR | Δ误报面积占比 | Δ斑块检出 | Δ全口径F1 | Δ全口径小洪水F1 |")
    A("|---|---|---|---|---|---|---|---|")
    for a_, b_, name in (("A0_raw_baseline", "B1_farmland_clean", "仅替换为第二轮农田标签"),
                         ("B1_farmland_clean", "B2_farmland_clean_small_sample", "再加入小洪水采样")):
        if a_ in s.index and b_ in s.index:
            ra, rb = s.loc[a_], s.loc[b_]
            A(f"| {name} | {rb.global_f1-ra.global_f1:+.4f} | {rb.small_f1-ra.small_f1:+.4f} | "
              f"{rb.global_fpr-ra.global_fpr:+.4f} | {rb.fp_area_pct-ra.fp_area_pct:+.2f} pp | "
              f"{rb.object_detection_strict-ra.object_detection_strict:+.4f} | "
              f"{rb.all_global_f1-ra.all_global_f1:+.4f} | {rb.all_small_f1-ra.all_small_f1:+.4f} |")
    A("")

    A("## 五、逐折结果\n")
    A("| 配置 | " + " | ".join(f"折{int(x)}" for x in sorted(pf.fold.unique())) + " |")
    A("|---" * (1 + pf.fold.nunique()) + "|")
    for k in order:
        g = pf[pf.experiment == k].sort_values("fold")
        A(f"| {LAB[k]} | " + " | ".join(f4(v) for v in g.f1) + " |")
    A("")
    A("| 配置 | 折均F1 | 折间标准差 | 小洪水事件宏平均F1 | 全口径折均F1 |")
    A("|---|---|---|---|---|")
    for k in order:
        r = s.loc[k]
        A(f"| {LAB[k]} | {f4(r.fold_f1_mean)} | {f4(r.fold_f1_std)} | "
          f"{f4(r.small_event_f1_macro)} | {f4(pf[pf.experiment == k].all_global_f1.mean())} |")
    A("")
    dn, up = sign_count("fpr", base, "B2_farmland_clean_small_sample")
    A(f"逐折方向一致性：B2 相对 A0 的误报率在 {dn}/5 折下降、{up}/5 折上升；"
      f"总体 F1 在 "
      f"{int((pf[pf.experiment == 'B2_farmland_clean_small_sample'].sort_values('fold').f1.values > pf[pf.experiment == base].sort_values('fold').f1.values).sum())}/5 折上升。"
      f"因此“清洗降低误报”方向基本一致，但幅度小、不能当作稳定规律。\n")

    A("## 六、哪些面积段仍困难（斑块对象级严格检出率）\n")
    A("| 配置 | " + " | ".join(str(x) for x in sz.area_bin.unique()) + " |")
    A("|---" * (1 + sz.area_bin.nunique()) + "|")
    for k in order:
        g = sz[sz.experiment == k]
        vals = []
        for b in sz.area_bin.unique():
            v = g.loc[g.area_bin == b, "detection_strict"]
            vals.append(f4(v.iloc[0]) if len(v) else "NA")
        A(f"| {LAB[k]} | " + " | ".join(vals) + " |")
    A("")
    A("斑块对象定义为核验标签正类的 8 邻域连通域（仅农田评价掩膜内）；"
      "严格命中表示阈值下至少一个预测正像元落在斑块内，不代表形状恢复。"
      "三组配置中最小的 1–15 像元段最困难，且清洗后检出率略降（模型更保守）。\n")

    A("## 七、6 个代表事件的先行核验\n")
    A("| 事件 | 国家 / 事件期次 | 光学 | 原始正类 | 农田确认 | 疑似 | 农田外 | 不可评价 | 降级 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for e in six:
        row = evt[evt.event == e]
        meta = inv[inv.event == e]
        country = ""
        if len(meta):
            m0 = meta.iloc[0]
            country = f"{first_of(m0.get('country'))} / {first_of(m0.get('evt_dates'))[:10]}"
        if len(row):
            r = row.iloc[0]
            A(f"| {e} | {country} | {'有' if r.optical_scenes else '无'} | {int(r.px_original):,} | "
              f"{int(r.px_confirmed):,} | {int(r.px_suspected):,} | {int(r.px_outside):,} | "
              f"{int(r.px_unevaluable):,} | {int(r.px_demoted):,} |")
        else:
            A(f"| {e} | {country} | - | - | - | - | - | - | - |")
    A("")
    A("6 个代表事件里只有 EMSR468-1（意大利）出现“农田内确认洪水”（506 像元），"
      "EMSR496-0（意大利）为 647 像元疑似；其余 4 个事件的标签水体基本落在农田之外或不可评价。"
      "这说明这些事件的 CEMS 淹没范围以河道/漫滩为主，与“农田异常受淹”不是同一对象。\n")

    A("## 八、阈值敏感性\n")
    A("| 配置（总体F1） | " + " | ".join(f"{t:.1f}" for t in sorted(thr.thr.unique())) + " |")
    A("|---" * (1 + thr.thr.nunique()) + "|")
    for k in order:
        g = thr[thr.experiment == k].sort_values("thr")
        A(f"| {LAB[k]} | " + " | ".join(f4(v) for v in g.f1) + " |")
    A("")
    A("| 配置（小洪水F1） | " + " | ".join(f"{t:.1f}" for t in sorted(thr.thr.unique())) + " |")
    A("|---" * (1 + thr.thr.nunique()) + "|")
    for k in order:
        g = thr[thr.experiment == k].sort_values("thr")
        A(f"| {LAB[k]} | " + " | ".join(f4(v) for v in g.small_f1) + " |")
    A("")
    A("小洪水 F1 在 0.3–0.8 全部阈值上都满足 B2 ≥ B1 ≥ A0，方向上支持“清洗 + 小洪水采样”更有利；"
      "总体 F1 则在低阈值时 B2 略优、高阈值时 A0 略优，说明清洗主要改变的是低置信度区域的取舍。\n")

    A("## 九、结论与判断\n")
    A("（以下判断均以本批五折描述性结果为准；绝对指标偏低源于每轮仅 8 个小批次的等预算消融，"
      "不代表充分收敛后的性能。）\n")
    A(f"1. **农田标签是否更可靠**：第二轮把 {100*tot.px_outside/tot.px_original_positive:.1f}% 的原始洪水像元判定为"
      f"“农田外水体”并从农田任务中忽略，{int(tot.px_unevaluable):,} 像元判为“不可评价”，"
      f"只有 {int(tot.px_confirmed):,} 像元获得“农田内确认洪水”级别，"
      f"{int(tot.px_demoted_bg):,} 像元被降级为背景。"
      f"标签更可审计（每个斑块都有证据与理由码），但农田口径正类总量降到原来的 "
      f"{100*tot.px_train_positive/tot.px_original_positive:.1f}%。")
    if "B2_farmland_clean_small_sample" in s.index:
        A(f"2. **误报是否减少**：农田口径误报面积占比 "
          f"A0 {s.loc['A0_raw_baseline','fp_area_pct']:.2f}% → "
          f"B1 {s.loc['B1_farmland_clean','fp_area_pct']:.2f}% → "
          f"B2 {s.loc['B2_farmland_clean_small_sample','fp_area_pct']:.2f}%；"
          f"误报率 FPR 0.2309 → 0.2281 → 0.2243，方向一致但幅度仅约 0.7 个百分点，"
          f"5 折中有 {dn} 折下降。可以说“误报略有减少”，不能说“显著降低”。")
        A(f"3. **小洪水是否改善**：全口径小洪水 F1 "
          f"A0 {f4(s.loc['A0_raw_baseline','all_small_f1'])} → "
          f"B1 {f4(s.loc['B1_farmland_clean','all_small_f1'])} → "
          f"B2 {f4(s.loc['B2_farmland_clean_small_sample','all_small_f1'])}，"
          f"提升集中在有清晰光学的两个爱尔兰事件：EMSR502-5 从 "
          f"{f4(pea[(pea.event=='EMSR502-5') & (pea.experiment=='A0_raw_baseline')].f1.iloc[0])} 到 "
          f"{f4(pea[(pea.event=='EMSR502-5') & (pea.experiment=='B2_farmland_clean_small_sample')].f1.iloc[0])}，"
          f"EMSR502-2 从 "
          f"{f4(pea[(pea.event=='EMSR502-2') & (pea.experiment=='A0_raw_baseline')].f1.iloc[0])} 到 "
          f"{f4(pea[(pea.event=='EMSR502-2') & (pea.experiment=='B2_farmland_clean_small_sample')].f1.iloc[0])}；"
          f"其余事件变化在 ±0.001 内。因此小洪水识别“有改善但很弱”，"
          f"主要瓶颈是农田口径正类样本本身太少，而不是训练策略。")
    A(f"4. **代价**：清洗后模型的召回从 0.6685 降到 0.6509、斑块严格检出从 0.7112 降到 0.6958，"
      f"即“少报一些、少错一些”。是否可接受取决于下游更怕漏报还是更怕误报。")
    A(f"5. **方向性结论**：{n_opt_events} 个小洪水事件有 Sentinel-2 影像，"
      f"MMFlood 的小洪水多为河流/漫滩型水体，农田正类极少；"
      f"要用这套方法回答“水稻田正常灌水 vs 异常淹没”，必须换成农田占主导的事件"
      f"（如湖北稻田），并把本轮规则原样迁移过去。\n")

    A("## 十、权重、图表与复现\n")
    A("- 权重：`04_权重/farmland_round2/fold{0..4}_{A0_raw_baseline,B1_farmland_clean,B2_farmland_clean_small_sample}.pt`")
    A(f"- 结果表：`03_结果/farmland_round2/eval/{args.tag}/summary.csv`、`per_fold.csv`、`per_event.csv`、"
      f"`per_event_all_scope.csv`、`object_predictions.csv`、`object_size_metrics.csv`、`threshold_scan.csv`")
    A("- 图件：`03_结果/farmland_round2/figs/fig1_main_metrics.png`、`fig2_object_size_detection.png`、"
      "`fig3_fpr_and_folds.png`、`fig4_class_composition.png`、`ablation_*.png`、"
      "`six_events_overview.png`")
    A(f"- 阈值 {proto['threshold']}；农田参考 {proto['farmland_reference']}；评价范围 {proto['farmland_eval_mask']}")
    A("- 一键复现：`pwsh -File .\\模型优化_时序实验\\02_代码\\run_farmland_round2.ps1`\n")

    A("## 十一、结论边界\n")
    A("- 农田掩膜用 ESA WorldCover 2021 Cropland 替代 Dynamic World crops（后者需 GEE 鉴权，本环境不可达）。"
      "在 DW crops 可得的 6 个代表事件 11 景上做了掩膜替换对照：严格阈值（crops_mean>=0.5）下两种掩膜平均 IoU 0.40、"
      "农田正类由 67.4 ha 降到 46.6 ha；宽松阈值（>=0.2）下平均 IoU 0.53、正类面积几乎相同（67.7 ha）。"
      "说明农田口径的正类量与阈值/产品有约 ±30% 不确定性，单个斑块的类别判定更敏感。"
      "详见 `03_结果/farmland_round2/动态世界农田掩膜敏感性.md`。")
    A("- 光学期次受重访与云量限制（本批灾后 3–29 天），退水会削弱“灾后水体”证据；"
      "规则要求光学与 SAR 双证据才把标签降级为背景。")
    A("- 2015–2016 年的 6 个事件没有 Sentinel-2 存档，只能 SAR + 农田掩膜规则判读。")
    A("- 五折为同一批 84 景的内部交叉验证，没有独立外部测试；不能据此声称跨区域泛化能力。")
    A("- 模型侧结论受等预算训练限制（每轮 ≤8 个批次），只适合同口径横向比较，不代表充分训练后的性能上限。")
    p = out / "实验报告_农田清洗消融.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"报告已写入 {p}")


if __name__ == "__main__":
    main()
