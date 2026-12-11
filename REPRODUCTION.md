# ModernTCN 复现记录

本文件记录 ICLR 2024 论文 *ModernTCN: A Modern Pure Convolution Structure for
General Time Series Analysis* 的复现范围、真实结果、与官方实现的差异以及复跑方式。
报告中引用的全部数字均来自 `results/raw/` 中的实际运行结果。

## 1. 复现范围

| 项目 | 内容 |
| --- | --- |
| 任务 | 长期时间序列预测（multivariate → multivariate） |
| 数据集 | ETTh1、ETTh2（7 变量，小时级，17420 行） |
| 预测设置 | 输入 336，预测 96 |
| 主方法 | ModernTCN |
| 对照方法 | DLinear、单层 Linear、Persistence |
| 随机种子 | 42、3407、2026 |
| 消融 | large kernel = 3 / 15 / 51；关闭 RevIN |
| 扩展 | 测试期输入高斯噪声鲁棒性 |

## 2. 主结果（3 种子均值 ± 总体标准差，标准化空间）

| 数据集 | 方法 | MSE | MAE |
| --- | --- | --- | --- |
| ETTh1 | ModernTCN | 0.3753 ± 0.0011 | 0.3966 ± 0.0006 |
| ETTh1 | DLinear | 0.3779 ± 0.0002 | 0.4002 ± 0.0002 |
| ETTh1 | Linear | 0.3907 ± 0.0010 | 0.4101 ± 0.0010 |
| ETTh1 | Persistence | 1.2944 ± 0.0000 | 0.7132 ± 0.0000 |
| ETTh2 | ModernTCN | 0.2775 ± 0.0014 | 0.3408 ± 0.0011 |
| ETTh2 | DLinear | 0.2960 ± 0.0025 | 0.3605 ± 0.0029 |
| ETTh2 | Linear | 0.3079 ± 0.0015 | 0.3703 ± 0.0019 |
| ETTh2 | Persistence | 0.4317 ± 0.0000 | 0.4216 ± 0.0000 |

与论文 96 步结果（ETTh1 ModernTCN 0.368 / 0.394，ETTh2 0.263 / 0.332）相比：

- ETTh1 MSE 偏高约 2.0%，MAE 偏高约 0.6%；
- ETTh2 MSE 偏高约 5.5%，MAE 偏高约 2.7%。

ModernTCN 在两个数据集上均取得最低 MSE 与 MAE。ETTh1 上相对 DLinear 的优势
仅约 0.7%，幅度较小；ETTh2 上约 6.2%，优势更明显。

## 3. 消融结果（ETTh1，3 种子）

| 设置 | MSE | MAE |
| --- | --- | --- |
| kernel = 51 | 0.3753 ± 0.0011 | 0.3966 ± 0.0006 |
| kernel = 15 | 0.3752 ± 0.0011 | 0.3966 ± 0.0006 |
| kernel = 3（small = 1） | 0.3751 ± 0.0011 | 0.3966 ± 0.0006 |
| 关闭 RevIN | 0.3848 ± 0.0073 | 0.4071 ± 0.0063 |

结论需要如实说明：

- 在本设置下，把大核从 51 缩小到 15 或 3 没有带来可测的误差变化，三者极差
  约 0.0001，小于种子标准差。这与论文基于有效感受野（ERF）的预期不一致。
  可能原因包括：patch 化已把 336 步压缩为 84 个 token；预测头输入维度很高；
  本实验只使用 1 个 block，大核的累积效应尚未体现。
- 关闭 RevIN 使平均 MSE 上升约 2.5%，且种子间波动增大（标准差 0.0011 →
  0.0073），说明实例归一化在本设置下有更稳定的收益。
- 该负结果不否定论文在更多数据集、更长预测长度上的结论，但说明大核的收益
  依赖具体设置，不能无条件外推。

## 4. 噪声鲁棒性（ETTh1，3 种子平均 MAE）

| 噪声标准差 | ModernTCN | DLinear |
| --- | --- | --- |
| 0.00 | 0.3966 | 0.4002 |
| 0.05 | 0.3971 | 0.4008 |
| 0.10 | 0.3985 | 0.4025 |
| 0.20 | 0.4042 | 0.4092 |
| 0.40 | 0.4247 | 0.4334 |

噪声从 0 增至 0.4 时，ModernTCN 的 MAE 相对增长约 7.1%，DLinear 约 8.3%。
ModernTCN 的误差增长略慢，但幅度有限，只能作为一个侧面观察。

## 5. 结构重参数化

在 ETTh1 ModernTCN（seed=42）权重上测得：

| 指标 | 融合前 | 融合后 |
| --- | --- | --- |
| 参数量 | 659054 | 655470 |
| 单次前向延迟 | 5.714 ms | 3.931 ms |

加速约 1.45 倍，融合前后最大绝对误差 4.77×10⁻⁷（30 次重复，CUDA）。
测试集 `tests/test_models.py` 以 `atol=1e-5` 校验该等价性。

## 6. 与官方实现的主要差异

| 维度 | 官方实现 / 论文 | 本复现 | 说明 |
| --- | --- | --- | --- |
| 数据划分 | `Dataset_ETT_hour` 的 val/test 起点向前回退 `seq_len` | 完全一致 | 修正后 ETTh2 s42 由约 0.306 降至 0.278 |
| 学习率 | 创建 OneCycleLR，但仅在 `lradj=TST` 时 step；ETTh 脚本为 type3 | 恒定 1e-4 | 与官方实际执行路径一致 |
| 预测长度 | 4 个长度平均，并给出 96 步明细 | 仅 96 | 未覆盖 192/336/720 |
| 输入长度 | 为各基线搜索最优设置 | 统一 336 | 控制变量，线性基线可能被低估 |
| 数据集 | 8 个长期预测数据集 | ETTh1、ETTh2 | 结论外推受限 |
| 随机种子 | 未公开逐种子结果 | 42/3407/2026 | 报告均值与总体标准差 |
| 时间特征 | 代码保留 mark 分支，forward 未使用 | 完全移除 | 无实质影响 |
| 评价空间 | 标准化空间 | 标准化空间 | 口径一致 |
| RevIN 实现 | 官方按其内部布局实现 | 适配 (B, C, L) 布局 | 数学等价，形状检查通过 |

ModernTCN 主体结构改编自作者官方仓库（commit 56a9a2c，2024-03-09，MIT 许可），主要改动是：把张量布局
统一为 (B, C, L)、为 RevIN 增加形状适配、补全结构重参数化接口，并接入统一的
训练与评价管线。其余代码为独立实现。

## 7. 复跑方式

```bash
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
python scripts/run_experiments.py --stage main
python scripts/run_experiments.py --stage ablation
python scripts/run_experiments.py --stage noise
python -m moderntcn_repro.cli aggregate
python -m moderntcn_repro.cli figures
python -m moderntcn_repro.cli benchmark
python scripts/make_report.py
```

单次约 100 轮的 ModernTCN 训练在 RTX 4060 Laptop 上约需 2 分钟；24 个主实验
（含 3 个种子）约 20 分钟，消融 9 次约 8 分钟。

## 8. 已知限制

1. 只覆盖 ETTh1/ETTh2 与 96 步预测，未验证更长预测长度与其他数据集。
2. 每个设置仅 3 个种子，未做配对显著性检验。
3. 消融显示核尺寸在本设置下不敏感，需要更多数据集与更长预测长度进一步检验。
4. 噪声实验只考察测试期输入扰动，不涉及训练期噪声或对抗扰动。
