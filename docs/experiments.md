# 实验说明

## 1. 实验矩阵

| 编号 | 目的 | 数据集 | 方法 | 种子 |
| --- | --- | --- | --- | --- |
| E1 | 基线与主方法对比 | ETTh1、ETTh2 | ModernTCN、DLinear、Linear、Persistence | 42、3407、2026 |
| E2 | 主结果（同 E1） | ETTh1、ETTh2 | ModernTCN | 42、3407、2026 |
| E3 | 核对核心结论：大核与 RevIN | ETTh1 | kernel=3/15/51、去掉 RevIN | 42、3407、2026 |
| E4 | 资源消耗 | ETTh1 | 参数量、训练耗时、显存、重参数化延迟 | 以 E2 权重为准 |
| E5 | 扩展：输入噪声鲁棒性 | ETTh1 | ModernTCN、DLinear | 42、3407、2026 |

## 2. 统一训练协议

| 项目 | 取值 |
| --- | --- |
| 输入长度 | 336 |
| 预测长度 | 96 |
| 批大小 | 512 |
| 最大轮数 | 100 |
| 早停耐心 | 20（验证集 MSE） |
| 优化器 | Adam |
| 学习率 | 1e-4，恒定（官方脚本中 OneCycleLR 实际未 step） |
| 梯度裁剪 | 1.0 |
| 损失函数 | MSE |
| 数据划分 | 8640 / 2880 / 2880（小时级 12/4/4 个月） |

所有方法使用完全相同的协议。DLinear 的滑动平均窗口为 25；
Linear 与 DLinear 均采用通道共享参数（`individual=false`）。

## 3. ModernTCN 超参数

| 参数 | 取值 |
| --- | --- |
| patch_size / patch_stride | 8 / 4 |
| ffn_ratio | 1 |
| num_blocks | 1 |
| large_size / small_size | 51 / 5 |
| dims | 64, 64, 64, 64 |
| backbone dropout | 0.3 |
| head dropout | 0.0 |
| RevIN | 开启 |

以上取值与作者仓库 `scripts/ETTh1.sh`、`scripts/ETTh2.sh` 中
`pred_len=96` 的设置一致。

## 4. 评价口径

- MSE、MAE 均在标准化空间计算。
- 主表报告 3 个随机种子的均值与总体标准差。
- 逐变量 MAE 仅用于误差结构分析，不参与模型选择。

## 5. 消融设计

- **大核尺寸**：把 `large_size` 从 51 改为 15 与 3，其余超参数不变。
  该因素直接检验论文"大感受野"的主张。当 `large_size=3` 时，`small_size`
  相应取 1（小核不得大于大核），以保留"大核 + 局部小核"的双分支结构。
- **RevIN**：关闭可逆实例归一化，其余不变。该因素检验分布漂移处理是否必要。

## 6. 扩展设计

向测试输入加入标准差为 0、0.05、0.1、0.2、0.4 的高斯噪声（标准化空间），
使用与主实验相同的权重，不重新训练。对每个种子、每个噪声强度分别记录
MSE 与 MAE，比较两种方法的误差增长斜率。

## 7. 复跑命令

```bash
python scripts/download_data.py
python scripts/run_experiments.py --stage main --skip-existing
python scripts/run_experiments.py --stage ablation --skip-existing
python scripts/run_experiments.py --stage noise --skip-existing
python -m moderntcn_repro.cli aggregate
python -m moderntcn_repro.cli figures
```
