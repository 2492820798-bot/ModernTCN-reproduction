"""评价指标：MSE 与 MAE。

指标在标准化后的空间计算，与作者官方代码（Time-Series-Library 风格）
保持一致，便于和论文表格直接对照。
"""

from __future__ import annotations

import numpy as np
import torch


def _to_numpy(values: np.ndarray | torch.Tensor) -> np.ndarray:
    """把张量或数组统一转换为 float64 NumPy 数组。"""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def mse(
    prediction: np.ndarray | torch.Tensor, target: np.ndarray | torch.Tensor
) -> float:
    """计算均方误差。

    Args:
        prediction: 预测值，形状为 (n_samples, pred_len, n_vars)。
        target: 真实值，形状与 prediction 相同。

    Returns:
        均方误差。

    Raises:
        ValueError: 两个数组形状不一致。
    """
    pred = _to_numpy(prediction)
    true = _to_numpy(target)
    if pred.shape != true.shape:
        raise ValueError(f"预测与真实值形状不一致: {pred.shape} vs {true.shape}")
    return float(np.mean((pred - true) ** 2))


def mae(
    prediction: np.ndarray | torch.Tensor, target: np.ndarray | torch.Tensor
) -> float:
    """计算平均绝对误差。

    Args:
        prediction: 预测值，形状为 (n_samples, pred_len, n_vars)。
        target: 真实值，形状与 prediction 相同。

    Returns:
        平均绝对误差。

    Raises:
        ValueError: 两个数组形状不一致。
    """
    pred = _to_numpy(prediction)
    true = _to_numpy(target)
    if pred.shape != true.shape:
        raise ValueError(f"预测与真实值形状不一致: {pred.shape} vs {true.shape}")
    return float(np.mean(np.abs(pred - true)))


def per_channel_mae(
    prediction: np.ndarray | torch.Tensor, target: np.ndarray | torch.Tensor
) -> np.ndarray:
    """按变量维度计算 MAE，返回形状为 (n_vars,) 的数组。"""
    pred = _to_numpy(prediction)
    true = _to_numpy(target)
    if pred.shape != true.shape:
        raise ValueError(f"预测与真实值形状不一致: {pred.shape} vs {true.shape}")
    return np.mean(np.abs(pred - true), axis=(0, 1))
