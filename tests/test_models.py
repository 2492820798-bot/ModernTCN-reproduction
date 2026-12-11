"""模型结构与形状的单元测试。"""

from __future__ import annotations

import torch

from moderntcn_repro.models import build_model


def test_modern_tcn_forward_shape() -> None:
    """ModernTCN 输出形状应为 (B, pred_len, C)。"""
    model = build_model(
        "modern_tcn",
        {
            "patch_size": 4,
            "patch_stride": 2,
            "num_blocks": [1],
            "large_size": [9],
            "small_size": [3],
            "dims": [8, 8, 8, 8],
            "backbone_dropout": 0.0,
        },
        n_vars=3,
        seq_len=32,
        pred_len=8,
    )
    output = model(torch.randn(2, 32, 3))
    assert output.shape == (2, 8, 3)


def test_baselines_forward_shape() -> None:
    """三个基线都应返回统一的输出形状。"""
    for name, params in [
        ("dlinear", {"kernel_size": 5}),
        ("linear", {}),
        ("persistence", {}),
    ]:
        model = build_model(name, params, n_vars=3, seq_len=32, pred_len=8)
        output = model(torch.randn(2, 32, 3))
        assert output.shape == (2, 8, 3), name


def test_persistence_repeats_last_step() -> None:
    """Persistence 应精确复制最后一个时间步。"""
    model = build_model("persistence", {}, n_vars=2, seq_len=6, pred_len=4)
    x = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
    output = model(x)
    expected = x[:, -1:, :].repeat(1, 4, 1)
    assert torch.allclose(output, expected)


def test_structural_reparam_equivalence() -> None:
    """重参数化前后输出应保持一致。"""
    torch.manual_seed(0)
    model = build_model(
        "modern_tcn",
        {
            "patch_size": 4,
            "patch_stride": 2,
            "num_blocks": [1],
            "large_size": [9],
            "small_size": [3],
            "dims": [8, 8, 8, 8],
            "backbone_dropout": 0.0,
        },
        n_vars=2,
        seq_len=24,
        pred_len=6,
    )
    model.eval()
    x = torch.randn(2, 24, 2)
    with torch.no_grad():
        before = model(x)
    model.structural_reparam()
    with torch.no_grad():
        after = model(x)
    assert torch.allclose(before, after, atol=1e-5)
