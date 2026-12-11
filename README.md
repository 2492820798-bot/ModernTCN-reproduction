# ModernTCN 论文复现

本仓库是 ICLR 2024 论文
*ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis*
在长期预测任务上的课程复现项目。项目包含统一的数据管线、ModernTCN 主模型、
三个对照基线、三随机种子主实验、消融实验、输入噪声鲁棒性扩展实验，以及
自动生成的表格与图形。

## 1. 环境

- Python 3.11
- PyTorch 2.5.1 + CUDA 12.1（CPU 亦可运行，但速度较慢）
- 其余依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
pip install -e .
```

## 2. 数据

```bash
python scripts/download_data.py
```

数据下载到 `data/raw/`，来源为 ETT 官方仓库
（https://github.com/zhouhaoyi/ETDataset）。划分沿用官方协议：
小时级数据前 12 个月训练、随后 4 个月验证、再 4 个月测试。验证段与测试段的
输入前缀会向前回退 `seq_len` 个点，使第一个预测目标恰好落在划分边界上，与
作者 `Dataset_ETT_hour` 的实现保持一致。

## 3. 复现实验

```bash
# 单个实验
python -m moderntcn_repro.cli run --config configs/main_etth1_modern_tcn.yaml --seed 42

# 批量运行（2 数据集 x 3 种子 x 4 方法）
python scripts/run_experiments.py --stage main

# 消融实验
python scripts/run_experiments.py --stage ablation

# 噪声鲁棒性扩展实验
python scripts/run_experiments.py --stage noise

# 汇总与绘图
python -m moderntcn_repro.cli aggregate
python -m moderntcn_repro.cli figures
```

结果写入 `results/raw/*.json`、`results/tables/*.csv` 与
`results/figures/*.png`，训练日志在 `results/logs/`。

## 4. 目录结构

```text
configs/                 实验配置（YAML）
data/raw/                原始数据（不入库）
docs/                    架构与实验说明
scripts/                 数据下载与批量运行脚本
src/moderntcn_repro/     核心代码
  config.py              配置数据结构
  data.py                读取、划分、标准化、滑窗
  metrics.py             MSE / MAE
  models/                ModernTCN 与基线
  train.py               训练、早停、评测
  evaluate.py            单实验执行入口
  analysis.py            汇总、绘图、重参数化基准
  extension.py           噪声鲁棒性实验
tests/                   单元测试与集成冒烟测试
results/                 结果、表格、图、日志
runs/                    模型权重与预测（不入库）
```

## 5. 测试与代码检查

```bash
pytest
ruff check .
ruff format --check .
```

## 6. 复现结论

主实验与消融结论见 `REPRODUCTION.md`，完整分析见课程报告。
简而言之：在统一训练协议下，ModernTCN 在 ETTh1 与 ETTh2 的
96 步预测上均优于 DLinear、Linear 与 Persistence，三随机种子的
标准差较小；消融显示 RevIN 带来稳定收益，而大核尺寸在该设置下影响不显著。

## 7. 第三方代码与许可

`src/moderntcn_repro/models/modern_tcn.py` 改编自作者官方实现
（commit 56a9a2c，2024-03-09，MIT 许可），改动清单见 `REPRODUCTION.md`。其余代码为独立实现。
本项目采用 MIT 许可，详见 `LICENSE`。
