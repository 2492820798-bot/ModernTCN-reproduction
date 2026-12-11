"""指标函数的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from moderntcn_repro.metrics import mae, mse, per_channel_mae


def test_mse_known_value() -> None:
    """MSE 应与手算结果一致。"""
    prediction = np.array([[[1.0], [2.0]]])
    target = np.array([[[0.0], [4.0]]])
    assert mse(prediction, target) == pytest.approx(2.5)


def test_mae_known_value() -> None:
    """MAE 应与手算结果一致。"""
    prediction = np.array([[[1.0], [2.0]]])
    target = np.array([[[0.0], [4.0]]])
    assert mae(prediction, target) == pytest.approx(1.5)


def test_per_channel_mae_shape() -> None:
    """逐变量 MAE 的返回长度应等于变量数。"""
    prediction = np.zeros((4, 8, 3))
    target = np.ones((4, 8, 3))
    result = per_channel_mae(prediction, target)
    assert result.shape == (3,)
    assert np.allclose(result, 1.0)


def test_shape_mismatch_raises() -> None:
    """形状不一致时应抛出 ValueError。"""
    with pytest.raises(ValueError):
        mse(np.zeros((2, 3, 1)), np.zeros((2, 4, 1)))
