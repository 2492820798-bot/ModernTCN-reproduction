"""ETT 数据读取、划分、标准化与滑动窗口构造。

划分沿用 ETT 官方协议（小时级：12/4/4 个月，共 20 个月），
标准化参数只在训练段上拟合，避免验证集和测试集信息泄漏。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from moderntcn_repro.config import ExperimentConfig


class WindowDataset(Dataset):
    """在固定区间内切分 (历史窗口, 预测窗口) 的数据集。

    Attributes:
        values: 形状为 (n_rows, n_vars) 的标准化序列。
        start: 当前划分的起始行索引（含）。
        end: 当前划分的结束行索引（不含）。
        seq_len: 历史窗口长度。
        pred_len: 预测长度。
    """

    def __init__(
        self,
        values: np.ndarray,
        start: int,
        end: int,
        seq_len: int,
        pred_len: int,
    ) -> None:
        if end - start < seq_len + pred_len:
            raise ValueError(
                f"划分区间过短: {end - start} < seq_len + pred_len"
                f" ({seq_len} + {pred_len})"
            )
        self.values = values
        self.start = start
        self.end = end
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self) -> int:
        """返回该划分可用的样本数量。"""
        return self.end - self.start - self.seq_len - self.pred_len + 1

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """返回第 index 个样本的输入与目标。

        Args:
            index: 样本序号。

        Returns:
            输入张量 (seq_len, n_vars) 与目标张量 (pred_len, n_vars)。
        """
        if index < 0 or index >= len(self):
            raise IndexError(f"样本下标越界: {index}")
        offset = self.start + index
        history = self.values[offset : offset + self.seq_len]
        future = self.values[
            offset + self.seq_len : offset + self.seq_len + self.pred_len
        ]
        return (
            torch.from_numpy(history.astype(np.float32)),
            torch.from_numpy(future.astype(np.float32)),
        )


@dataclass
class DataBundle:
    """三个划分的数据集与数据统计信息。"""

    train: WindowDataset
    val: WindowDataset
    test: WindowDataset
    n_vars: int
    mean: np.ndarray
    scale: np.ndarray
    n_rows: int


def read_series(path: Path) -> np.ndarray:
    """读取 ETT CSV，返回去掉时间列后的浮点矩阵。

    Args:
        path: CSV 路径，首列为 ``date``，其余列为 7 个变量。

    Returns:
        形状为 (n_rows, n_vars) 的 float32 数组。

    Raises:
        FileNotFoundError: 数据文件不存在。
        ValueError: 缺少 ``date`` 列或数值列过少。
    """
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {path}。请先运行 python scripts/download_data.py"
        )
    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise ValueError(f"{path} 缺少 date 列")
    numeric = frame.drop(columns=["date"])
    if numeric.shape[1] == 0:
        raise ValueError(f"{path} 没有可用的数值列")
    return numeric.to_numpy(dtype=np.float32)


def make_datasets(
    values: np.ndarray,
    train_border: int,
    val_border: int,
    test_border: int,
    seq_len: int,
    pred_len: int,
) -> DataBundle:
    """按固定边界划分数据并拟合训练段标准化参数。

    Args:
        values: 原始序列，形状为 (n_rows, n_vars)。
        train_border: 训练段结束行（不含）。
        val_border: 验证段结束行（不含）。
        test_border: 测试段结束行（不含）。
        seq_len: 历史窗口长度。
        pred_len: 预测长度。

    Returns:
        包含三个 WindowDataset 和标准化参数的数据包。

    Raises:
        ValueError: 边界顺序非法或超出数据范围。
    """
    if not 0 < train_border < val_border <= test_border <= values.shape[0]:
        raise ValueError(
            "划分边界非法: "
            f"{train_border}, {val_border}, {test_border}, n_rows={values.shape[0]}"
        )
    scaler = StandardScaler()
    scaler.fit(values[:train_border])
    scaled = scaler.transform(values).astype(np.float32)
    # 与官方 Dataset_ETT_hour 对齐：验证/测试区间向前多取 seq_len 行作为
    # 第一个预测窗口的历史输入，使第一个预测目标恰好落在划分边界上。
    return DataBundle(
        train=WindowDataset(scaled, 0, train_border, seq_len, pred_len),
        val=WindowDataset(
            scaled, train_border - seq_len, val_border, seq_len, pred_len
        ),
        test=WindowDataset(
            scaled, val_border - seq_len, test_border, seq_len, pred_len
        ),
        n_vars=values.shape[1],
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        n_rows=values.shape[0],
    )


def build_data(config: ExperimentConfig) -> DataBundle:
    """根据实验配置构造数据包。"""
    values = read_series(config.resolve_path(config.data.path))
    return make_datasets(
        values=values,
        train_border=config.data.train_border,
        val_border=config.data.val_border,
        test_border=config.data.test_border,
        seq_len=config.data.seq_len,
        pred_len=config.data.pred_len,
    )
