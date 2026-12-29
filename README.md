# DeBoneBench — 开源去骨 / 动态冠脉造影分层 Benchmark

[![License: MIT-style Collaboration](https://img.shields.io/badge/Task-CXR%20Bone%20Suppression%20%26%20XCA%20Separation-blue)](#)
[![Metrics](https://img.shields.io/badge/Metrics-LPIPS%20%7C%20MSE%20%7C%20PSNR%20%7C%20SSIM%20%7C%20BSR%20%7C%20F1-green)](#)

本项目整理并复现了《[DSA与X光去脊柱增强开源推理方案调研报告](docs/DSA与X光去脊柱增强开源推理方案调研报告.pdf)》中的 **5 个开源去骨 / 动态冠脉造影分层方法**，提供统一 `1024×1024` 量化评测、模型参数与权重审计、CPU/GPU 耗时对比、残差热力图可视化及一键 GPU 全量复现脚本，便于团队协同开发与后续新方法接入。

- **完整测评报告**：[`docs/benchmark_report.md`](docs/benchmark_report.md)
- **榜单原始数据**：[`outputs/leaderboard.csv`](outputs/leaderboard.csv) · [`outputs/benchmark_results.json`](outputs/benchmark_results.json) · [`outputs/model_stats.json`](outputs/model_stats.json) · [`outputs/rpca_unet/rpca_unet_results.json`](outputs/rpca_unet/rpca_unet_results.json)

---

## 核心榜单速览

### 1. 单帧 CXR 去骨 — `SZCH-X-Rays`

> 统一 `1024×1024` 评估口径（对齐 `DeBoneDiT/code/metrics.py` 与 `GL-LCM/codes/metrics.py`）。实测硬件为 4 核 CPU（无 GPU），A800 参考值来自论文 `DeBoneDiT (arXiv:2610.19466)` Table 1/2。

| 口径 | 方法 | 参数量 (M) | 磁盘权重 (MB) | CPU 耗时 (s/img) | A800 参考 (s/img) | LPIPS ↓ | MSE (10⁻³) ↓ | PSNR (dB) ↑ | SSIM (%) ↑ | BSR (%) ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| 实测子集 (N=3) | `Original_CXR` | — | — | — | — | `0.232` | `6.523` | `21.877` | `82.031` | `80.247` |
| 实测子集 (N=3) | `GL-LCM (Global)`\* | `421.308` | `1608.24` | `326.13` | `8.7` | `0.031` | `0.282` | `35.892` | `90.618` | `97.235` |
| 实测子集 (N=3) | `GL-LCM (Fusion)`\* | `447.129` | `1608.24` | `326.94` | `8.7` | `0.037` | `0.464` | `33.538` | `89.705` | `96.056` |
| 实测子集 (N=3) | **`DeBoneDiT`** (`w=1.5`) | **`72.786`** | **`277.83`** | `529.46` | **`3.4`** | **`0.065`** | **`0.946`** | **`30.271`** | **`89.424`** | **`94.325`** |
| 实测子集 (N=3) | `BS-Diff (DDIM-15, x0 S2)` | `254.688` | `4279.06`† | `242.57` | `110.5`‡ | `0.227` | `3.542` | `24.964` | `85.187` | `70.568` |
| 实测全量 (N=75) | `ResNet-BS`（JSRT 零样本） | **`1.220`** | **`14.03`** | **`1.66`** | — | `0.285` | `4.955` | `23.113` | `85.153` | `81.485` |
| 论文统一 (N=75) | **`DeBoneDiT`** | `72.8` | — | — | **`3.4`** | **`0.078`** | **`1.233`** | **`29.620`** | **`88.204`** | **`93.143`** |
| 论文统一 (N=75) | `GL-LCM` | `436.9` | — | — | `8.7` | `0.093` | `1.977` | `28.126` | `80.716` | `92.814` |
| 论文统一 (N=75) | `BS-Diff` | `254.7` | — | `24,001.5`‡ | `110.5` | `0.189` | `1.975` | `27.897` | `87.673` | `92.821` |

- `\*` `GL-LCM` 公开权重（`2024-12-19`）早于新版 `SZCH-X-Rays_testset`（`2025-12-30`），疑似存在训练/测试划分重叠，详见 [`docs/benchmark_report.md`](docs/benchmark_report.md)。
- `†` `Aug_Final_ctrain.pth` 含优化器与 EMA（纯 fp32 权重约 `972 MB`）。
- `‡` `BS-Diff` 原版 `DDPM-1000` 经 5 步校准推算 CPU 耗时约 `24,001.5s ≈ 6.67h/img`。

### 2. 单帧 CXR 去骨 — `JSRT`（摘要）

- `DeBoneDiT`（N=3, `w=1.0`, 50 NFE）：`PSNR 29.965 dB` · `LPIPS 0.025` · `BSR 88.621%` · CPU `257.01s/img`
- `GL-LCM (Fusion)`\*（N=3）：`PSNR 29.605 dB` · `LPIPS 0.050` · `BSR 80.678%` · CPU `316.31s/img`
- `GL-LCM (Global)`\*（N=3）：`PSNR 34.325 dB` · `LPIPS 0.044` · `BSR 87.214%` · CPU `315.30s/img`
- `ResNet-BS`（全量 N=241）：`PSNR 25.354 dB` · `LPIPS 0.131` · `BSR 91.032%` · CPU `1.47s/img`
- `BS-Diff (DDIM-15, x0 S2)`（N=3，SZCH 零样本）：`PSNR 23.275 dB` · `LPIPS 0.153` · `BSR 41.648%` · CPU `247.01s/img`

### 3. 动态冠脉造影 XCA/DSA 分离 — `RPCA-UNet`

- 模型体量：`1.521M` 参数 / `6.19 MB`（`.pkl`）；4 核 CPU 均值 `22.52s/frame`
- 4 序列峰值对比度 20 帧窗口加权汇总（80 帧）：`Macro-F1 = 0.5659` · `Vessel F1 = 0.1626`
  - 高动态充盈窗口 `427-42-1 [0..19]`：`Macro-F1 = 0.7230` · `Vessel F1 = 0.4717` · 最佳帧 `f14` **`0.5935`**
  - 稳态低动态窗口（`538-10-1`, `545-16-1`, `416-21-1`）：静止血管主体归入低秩背景 `L`
- `VoxelMorph / HyperMorph`（Reg-VLE）因无公开预训练 DSA 去骨权重与配对数据集，未纳入量化榜单。

---

## 可视化对比预览

![Benchmark Pareto & Latency](figures/benchmark_pareto.png)

![SZCH-X-Rays Visual Comparison](figures/szch_comparison.png)

更多可视化对比（`JSRT` 残差热力图与 `RPCA-UNet` 血管分离图）请参见 [`docs/benchmark_report.md`](docs/benchmark_report.md)。

---

## 仓库目录结构

```text
DeBoneBench/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── benchmark_report.md                              # 完整测评报告
│   └── DSA与X光去脊柱增强开源推理方案调研报告.pdf         # 原始调研报告
├── datasets/
│   └── splits/                                          # 固定确定性评估清单 (SZCH/JSRT)
├── figures/                                             # 高清对比图与帕累托图
│   ├── benchmark_pareto.png
│   ├── szch_comparison.png
│   ├── jsrt_comparison.png
│   └── rpca_unet_comparison.png
├── outputs/                                             # 已实测推理输出、耗时与汇总指标
│   ├── leaderboard.csv
│   ├── benchmark_results.json
│   ├── model_stats.json
│   ├── gl_lcm_lung_seg_timing.json
│   ├── szch/ / jsrt/ / rpca_unet/
└── scripts/                                             # 可移植独立推理、评测与绘图脚本
    ├── setup_repos_and_data.sh                          # 一键拉取上游仓库/数据集/权重
    ├── run_gpu_full_benchmark.sh                        # 一键 GPU 全量复现
    ├── inspect_models.py                                # 参数量与权重审计
    ├── run_debonedit.py
    ├── run_gl_lcm.py
    ├── run_resnet_bs.py
    ├── run_bs_diff.py
    ├── run_rpca_unet.py
    ├── evaluate_all.py
    └── make_visuals.py
```

> 说明：上游开源仓库（`repos/`）、大体积预训练权重（`checkpoints/`，约 7.9 GB）与原始图像数据集（`datasets/SZCH-X-Rays_testset`、`datasets/JSRTnew-241`、`datasets/RPCA_XCA_test`，约 1.4 GB）均已通过 `.gitignore` 排除，克隆仓库后运行一次 `setup_repos_and_data.sh` 即可自动拉取。

---

## 快速复现指南

### 1. 环境准备

```bash
git clone https://github.com/windrise/DeBoneBench.git
cd DeBoneBench

python3.12 -m venv .venv
source .venv/bin/activate

# 按硬件安装 PyTorch（示例为 CUDA 12.1；纯 CPU 请改用 .../whl/cpu）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2. 拉取上游仓库、数据集与预训练权重

```bash
bash scripts/setup_repos_and_data.sh
```

### 3. 一键 GPU 全量测评（输出至 `outputs_gpu/`）

```bash
bash scripts/run_gpu_full_benchmark.sh
```

> 注：纯 CPU 环境下也可指定 `--device cpu --max_images 1 --threads 4`（`RPCA-UNet` 指定 `--start_frame` 与 `--max_chunks 1`）做断点续跑子集复现；所有推理脚本均已采用隔离进程设计以避免不同仓库同名模块冲突。

### 4. 模型体量审计、统一评测与重新绘图

```bash
python3 scripts/inspect_models.py
python3 scripts/evaluate_all.py \
  --szch_subset datasets/splits/szch_subset3.txt \
  --jsrt_subset datasets/splits/jsrt_subset3.txt
python3 scripts/make_visuals.py
```

---

## 协同开发规范

- 新增方法请参照 `scripts/run_*.py` 编写独立子进程入口脚本，避免直接混入不同上游仓库的 `config.py` / `model.py`。
- 请勿直接提交 `.pth` / `.tar` / `.pkl` 权重文件或原始医疗影像数据，统一在 `setup_repos_and_data.sh` 中补充下载源并保持 `datasets/splits/` 不变以确保横向可比性。
