"""朴素基线：重复最后一步观测值（Persistence）。

该基线不需要训练，用来给出"完全不建模"时的误差下界，
同时说明 ETT 数据上简单的持续性预测并不足够。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Persistence(nn.Module):
    """把输入窗口最后一个时间步复制 pred_len 次。

    Args:
        pred_len: 预测长度。
    """

    def __init__(self, pred_len: int) -> None:
        super().__init__()
        self.pred_len = pred_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 (B, L, C)，输出 (B, pred_len, C)。"""
        return x[:, -1:, :].repeat(1, self.pred_len, 1)
