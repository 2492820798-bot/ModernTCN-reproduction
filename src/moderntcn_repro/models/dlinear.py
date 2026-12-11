"""DLinear 基线：趋势-季节分解后的双线性预测器。

参考: Zeng et al., "Are Transformers Effective for Time Series Forecasting?",
AAAI 2023. 本实现按论文描述重写，未复制第三方代码。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    """用滑动平均提取趋势分量，两端使用复制填充。"""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size 必须为正整数")
        self.kernel_size = kernel_size
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, C, L)，输出同形状的趋势分量。"""
        pad = (self.kernel_size - 1) // 2
        front = x[:, :, :1].repeat(1, 1, pad)
        end = x[:, :, -1:].repeat(1, 1, pad)
        padded = torch.cat([front, x, end], dim=-1)
        return self.pool(padded)


class DLinear(nn.Module):
    """DLinear 的分解式线性预测结构。

    Args:
        seq_len: 输入长度。
        pred_len: 预测长度。
        n_vars: 变量数。
        kernel_size: 滑动平均窗口。
        individual: 是否为每个变量单独学习线性层。
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        kernel_size: int = 25,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.individual = individual
        self.decomposition = MovingAverage(kernel_size)
        if individual:
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
            )
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
            )
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, L, C)，输出 (B, pred_len, C)。"""
        series = x.permute(0, 2, 1)
        trend = self.decomposition(series)
        seasonal = series - trend
        if self.individual:
            seasonal_out = torch.stack(
                [self.linear_seasonal[i](seasonal[:, i]) for i in range(self.n_vars)],
                dim=1,
            )
            trend_out = torch.stack(
                [self.linear_trend[i](trend[:, i]) for i in range(self.n_vars)],
                dim=1,
            )
        else:
            seasonal_out = self.linear_seasonal(seasonal)
            trend_out = self.linear_trend(trend)
        return (seasonal_out + trend_out).permute(0, 2, 1)
