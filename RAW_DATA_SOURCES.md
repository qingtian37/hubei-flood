# 原始 EMSR 压缩包说明

`F:\大创2027_mmflood` 中保存的是 **Copernicus EMS Rapid Mapping** 的原始事件压缩包，共 26 个 `.zip`，约 **97.7 GB**。

这些文件**没有直接上传到 GitHub**，原因：

1. GitHub Release 单个资产上限 **2 GB**，26 个原始 zip 中有多个超过 2 GB（如 EMSR470 约 15.9 GB）；
2. 总量 97.7 GB，远超普通 Git 仓库和 Release 的合理使用范围；
3. 26 个事件中只有 10 个进入当前 31 事件训练集，其余 16 个未使用。

## 当前训练实际用到的事件

从 31 事件中对应到原始 zip 的事件前缀：

```text
EMSR147, EMSR151, EMSR154, EMSR268, EMSR321,
EMSR411, EMSR468, EMSR502, EMSR520, EMSR548
```

其余 `EMSR149/167/203/324/358/388/424/441/444/445/465/470/492/504/511/514` 未进入当前最佳模型的 31 事件训练/评估。

## 清单

`RAW_DATA_MANIFEST.csv` 记录了每个 zip 的文件名、大小、事件前缀、是否用于 31 事件，可直接核对。

## 为什么不建议强行分卷上传

如果确实要上传 97.7 GB，需要：

- 把每个 zip 切成 <2 GB 的分卷，约 60–70 个资产；
- 逐个上传，按当前网络约需数小时到十几小时；
- 任何分卷损坏都会导致原始数据不完整；
- GitHub 并不适合作为 100 GB 级原始遥感数据的长期存储。

更推荐：

1. 用 Copernicus EMS Rapid Mapping 按 EMSR 编号重新下载；
2. 只下载当前 31 事件实际使用的 10 个事件；
3. 用 `RAW_DATA_MANIFEST.csv` 核对文件名和大小；
4. 训练直接用已上传的 **处理后原始标签数据**：
   - `mmflood_temporal_npz.zip`：4 期原始标签（推荐）
   - `mmflood_npz_2phase.zip`：2 期原始标签（旧基线）

## 已上传的“原始训练数据”

| 资产 | 内容 | 大小 |
| --- | --- | ---: |
| `mmflood_temporal_npz.zip` | MMFlood 84 景、4 期 8 通道、原始标签 | 约 0.71 GB |
| `mmflood_npz_2phase.zip` | MMFlood 84 景、2 期原始标签 | 约 0.74 GB |
| `sen1floods11_raw.zip` | Sen1Floods11 原始 S1 + Label tif | 约 0.68 GB |

这三个资产覆盖了“原始标签训练数据”和“源域原始影像”，可直接用于复现或重新清洗；97.7 GB 的 EMSR 原始 zip 不再重复上传。
