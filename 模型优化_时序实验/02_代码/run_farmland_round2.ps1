# 第二轮（农田专属）清洗 + 三配置五折消融 一键复现脚本
# 用法（在仓库根目录）：
#   pwsh -File .\模型优化_时序实验\02_代码\run_farmland_round2.ps1
#   pwsh -File .\模型优化_时序实验\02_代码\run_farmland_round2.ps1 -SkipDownload   # 离线：只用已保存的光学缓存
#   pwsh -File .\模型优化_时序实验\02_代码\run_farmland_round2.ps1 -SkipTrain      # 只重做标签
# 依赖：.venv 内 numpy/pandas/rasterio/tifffile/scikit-image/torch/matplotlib
# 网络：阶段 1-2 需要访问 AWS Open Data（Sentinel-2 L2A COG、ESA WorldCover）
param(
  [string]$Python = ".\.venv\Scripts\python.exe",
  [string]$Exp = ".\模型优化_时序实验",
  [string]$Work = ".\模型优化_时序实验\01_数据\farmland_work",
  [switch]$SkipDownload,
  [switch]$SkipTrain,
  [switch]$FullOptical
)

$ErrorActionPreference = "Stop"
$code = Join-Path $Exp "02_代码"
$scenes = if ($FullOptical) { "all" } else { "focus" }
$env:PYTHONIOENCODING = "utf-8"

Write-Host "=== 0/6 原始数据清单（CRS/范围/日期/模态） ==="
& $Python (Join-Path $code "r2_inventory.py") --exp $Exp --out (Join-Path $Work "inventory")

if (-not $SkipDownload) {
  Write-Host "=== 1/6 Sentinel-2 L2A 灾前/灾后低云影像 ==="
  & $Python (Join-Path $code "r2_fetch_optical.py") --exp $Exp --out (Join-Path $Work "optical") `
      --work $Work --scenes $scenes --resume
  Write-Host "=== 2/6 农田掩膜（ESA WorldCover Cropland 40） ==="
  & $Python (Join-Path $code "r2_fetch_cropland.py") --exp $Exp --out (Join-Path $Work "cropland") `
      --work $Work --resume
}

Write-Host "=== 3/6 逐斑块光学复核与农田标签分类 ==="
& $Python (Join-Path $code "r2_review_labels.py") --exp $Exp --work $Work --scenes all --figs

Write-Host "=== 4/6 生成第二轮 NPZ 数据集（不覆盖第一轮） ==="
& $Python (Join-Path $code "r2_build_dataset.py") --exp $Exp --work $Work

if (-not $SkipTrain) {
  Write-Host "=== 4.5/6 数据自动校验 ==="
& $Python (Join-Path $code "r2_validate.py") --exp $Exp --work $Work

Write-Host "=== 5/6 三配置 × 五折训练与推理 ==="
  & $Python (Join-Path $code "r2_ablation.py") --resume
  Write-Host "=== 6/6 统一农田标签评价、图件与报告 ==="
  & $Python (Join-Path $code "r2_evaluate.py") --tag main
  & $Python (Join-Path $code "r2_figures.py") --tag main
  & $Python (Join-Path $code "r2_report.py") --tag main
}

Write-Host "完成。结果：$Exp\03_结果\farmland_round2 ；权重：$Exp\04_权重\farmland_round2"
