"""数据划分与滑动窗口的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from moderntcn_repro.data import WindowDataset, make_datasets


def test_window_dataset_shapes_and_values() -> None:
    """窗口内容应严格对齐原始序列。"""
    values = np.arange(20, dtype=np.float32).reshape(20, 1)
    dataset = WindowDataset(values, start=0, end=20, seq_len=5, pred_len=3)
    assert len(dataset) == 13
    x, y = dataset[2]
    assert x.shape == (5, 1)
    assert y.shape == (3, 1)
    assert x[0, 0].item() == 2.0
    assert y[-1, 0].item() == 9.0


def test_window_dataset_rejects_short_range() -> None:
    """区间短于 seq_len + pred_len 时应报错。"""
    values = np.zeros((10, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        WindowDataset(values, start=0, end=7, seq_len=5, pred_len=3)


def test_split_uses_train_statistics_only() -> None:
    """标准化参数必须只来自训练段。"""
    rng = np.random.default_rng(0)
    values = rng.normal(size=(100, 2)).astype(np.float32)
    values[60:] += 100.0
    bundle = make_datasets(
        values,
        train_border=40,
        val_border=60,
        test_border=100,
        seq_len=8,
        pred_len=4,
    )
    assert np.allclose(bundle.mean, values[:40].mean(axis=0), atol=1e-5)
    assert np.allclose(bundle.scale, values[:40].std(axis=0), atol=1e-5)


def test_val_targets_start_at_train_border() -> None:
    """验证集的第一个预测目标应落在训练段结束处，与官方划分一致。"""
    values = np.arange(200, dtype=np.float32).reshape(100, 2)
    bundle = make_datasets(values, 40, 70, 100, seq_len=10, pred_len=5)
    _, target = bundle.val[0]
    scaled = (values - bundle.mean) / bundle.scale
    assert np.allclose(target.numpy(), scaled[40:45], atol=1e-5)
    _, test_target = bundle.test[0]
    assert np.allclose(test_target.numpy(), scaled[70:75], atol=1e-5)


def test_invalid_borders_raise() -> None:
    """非法边界应抛出 ValueError。"""
    values = np.zeros((100, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        make_datasets(values, 60, 40, 100, seq_len=8, pred_len=4)
