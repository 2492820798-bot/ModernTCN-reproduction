"""线性基线：把历史窗口直接映射到预测窗口的通道独立线性层。

这是 Time-Series-Library 中常用的简单基线，用来验证"复杂结构是否真的
比一个线性映射更好"，不包含趋势分解。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearForecast(nn.Module):
    """通道共享的单层线性预测器。

    Args:
        seq_len: 输入长度。
        pred_len: 预测长度。
        n_vars: 变量数（仅用于形状校验）。
        individual: 是否为每个变量单独学习线性层。
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.individual = individual
        if individual:
            self.linear = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(n_vars)]
            )
        else:
            self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, L, C)，输出 (B, pred_len, C)。"""
        series = x.permute(0, 2, 1)
        if self.individual:
            outputs = torch.stack(
                [self.linear[i](series[:, i]) for i in range(self.n_vars)], dim=1
            )
        else:
            outputs = self.linear(series)
        return outputs.permute(0, 2, 1)
