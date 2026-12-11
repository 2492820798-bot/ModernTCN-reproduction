# 架构说明

## 1. 设计目标

1. **公平对比**：主模型与所有基线共享同一份数据管线、优化器、学习率调度、
   早停规则与评价函数，避免"各自的训练技巧"污染结论。
2. **可复现**：所有随机源固定；配置与结果一一对应；每条结果都记录
   环境版本、随机种子、参数量与耗时。
3. **可测试**：数据切片、指标、模型形状、重参数化等价性、训练链路均有测试。

## 2. 数据流

```text
CSV (date + 7 变量)
   │  read_series
   ▼
NumPy 矩阵 (n_rows, 7)
   │  make_datasets：训练段拟合 StandardScaler
   ▼
标准化序列 + 三个 WindowDataset（train / val / test）
   │  DataLoader (batch=512)
   ▼
模型 forward: (B, 336, 7) -> (B, 96, 7)
   │
   ├── train_model：MSE 损失、Adam、恒定学习率、早停
   └── evaluate_model：在测试集上收集预测
          │
          ▼
   MSE / MAE（标准化空间）+ 逐变量 MAE + 预测缓存
          │
          ▼
   results/raw/*.json → analysis.py → CSV 表格与 PNG 图
```

## 3. 模块职责

| 模块 | 职责 | 关键接口 |
| --- | --- | --- |
| `config.py` | YAML 配置解析、路径解析 | `ExperimentConfig.from_yaml` |
| `data.py` | 读取、划分、标准化、滑窗 | `build_data`、`WindowDataset` |
| `metrics.py` | MSE、MAE、逐变量 MAE | `mse`、`mae`、`per_channel_mae` |
| `models/modern_tcn.py` | ModernTCN 主模型 | `ModernTCN.forward` |
| `models/dlinear.py` | 强基线 DLinear | `DLinear.forward` |
| `models/linear.py` | 简单线性基线 | `LinearForecast.forward` |
| `models/persistence.py` | 朴素重复基线 | `Persistence.forward` |
| `train.py` | 训练循环、早停、评测 | `train_model`、`evaluate_model` |
| `evaluate.py` | 单实验编排与结果落盘 | `run_experiment` |
| `analysis.py` | 汇总、绘图、重参数化基准 | `aggregate_results`、`make_all_figures` |
| `extension.py` | 噪声鲁棒性实验 | `run_noise_experiment` |
| `cli.py` | 命令行入口 | `run` / `aggregate` / `figures` / `noise` |

## 4. 关键实现约定

- **标准化**：`StandardScaler` 只在训练段拟合，然后应用到整条序列。
  指标在标准化空间计算，与作者官方代码和论文表格口径一致。
- **窗口边界**：验证段与测试段的输入前缀分别向前回退 `seq_len` 个点，
  使第一个预测目标恰好落在官方划分边界（8640 / 11520 / 14400）上，与作者
  `Dataset_ETT_hour` 的实现一致；预测目标本身不跨段，因此不存在未来信息泄漏。
- **早停**：以验证集 MSE 为准，耐心值 20 轮，保存验证集最优权重。
- **学习率**：恒定 `1e-4`。作者代码虽然创建了 OneCycleLR，但 `scheduler.step()`
  只在 `lradj=TST` 分支中调用，而 ETTh1/ETTh2 脚本使用 `lradj=type3`，
  因此官方实际训练使用的是恒定学习率；本项目与之一致。
- **重参数化**：`structural_reparam()` 把"大核卷积 + 小核卷积分支"融合为
  单个卷积，测试中校验融合前后输出一致，并测量推理延迟变化。

## 5. 失败与恢复

- 单个实验异常不会中断批量脚本，失败项会在结束时统一列出。
- `--skip-existing` 支持断点续跑，已有 JSON 结果会被直接复用。
