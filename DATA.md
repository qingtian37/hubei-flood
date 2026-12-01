# 训练数据放置说明

本仓库的完整训练数据通过 GitHub Release **v1.0-best-model** 提供，不直接放进 Git 历史，避免仓库过大。

## 下载

- `sen1floods11_npz.zip`：446 景 Sen1Floods11 源域数据（约 0.97 GB）
- `mmflood_temporal_clean_npz.zip`：84 景 MMFlood 4 期 8 通道清洗数据（约 0.71 GB）

Release 页面：

```text
https://github.com/jingqing-haoran/hubei-flood-temporal-unet/releases/tag/v1.0-best-model
```

## 解压到以下位置

```text
sen1floods11_npz.zip
  -> 最有效方案_冻结BN微调/03_数据包/数据/sen1floods11/npz/

mmflood_temporal_clean_npz.zip
  -> 模型优化_时序实验/01_数据/mmflood_temporal_clean_npz/
```

## 数据内容

- Sen1Floods11：源域，446 景，VV/VH，人工手绘水体标签，用于预训练 A 权重和源阈值。
- MMFlood clean：目标域，84 景，31 个事件，4 期 8 通道，含 `label`、`ignore`、`label_clean`、`ignore_clean`。
- `stats.json`：按域的中位数/IQR 标准化参数。
- `manifest_sen1.json`、`mmflood_temporal_clean_manifest.json`：索引文件。

## 原始/旧版数据（同一 Release）

| 资产 | 内容 | 大小 |
| --- | --- | ---: |
| `mmflood_temporal_npz.zip` | MMFlood 原始标签 4 期 8 通道（清洗前） | 约 0.71 GB |
| `mmflood_npz_2phase.zip` | MMFlood 原始标签 2 期（旧基线） | 约 0.74 GB |
| `sen1floods11_raw.zip` | Sen1Floods11 原始 S1 + Label tif | 约 0.68 GB |

以上三个资产解压位置：

```text
mmflood_temporal_npz.zip -> 模型优化_时序实验/01_数据/mmflood_temporal_npz/
mmflood_npz_2phase.zip   -> 最有效方案_冻结BN微调/03_数据包/数据/mmflood_npz/
sen1floods11_raw.zip     -> data/sen1floods11/raw/
```

`F:\大创2027_mmflood` 的 26 个原始 EMSR zip 约 97.7 GB，未上传 GitHub；原因、事件清单和替代下载方式见 `RAW_DATA_SOURCES.md` 与 `RAW_DATA_MANIFEST.csv`。
