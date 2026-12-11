"""模型包：ModernTCN 主方法与三个对照基线。"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from moderntcn_repro.models.dlinear import DLinear
from moderntcn_repro.models.linear import LinearForecast
from moderntcn_repro.models.modern_tcn import ModernTCN
from moderntcn_repro.models.persistence import Persistence

MODEL_REGISTRY = {
    "modern_tcn": ModernTCN,
    "dlinear": DLinear,
    "linear": LinearForecast,
    "persistence": Persistence,
}


def build_model(
    name: str,
    params: dict[str, Any],
    n_vars: int,
    seq_len: int,
    pred_len: int,
) -> nn.Module:
    """根据名称构造模型。

    Args:
        name: 模型名称，需在 ``MODEL_REGISTRY`` 中注册。
        params: 模型额外超参数。
        n_vars: 变量数量。
        seq_len: 输入历史长度。
        pred_len: 预测长度。

    Returns:
        未初始化的 PyTorch 模型。

    Raises:
        ValueError: 模型名称未注册。
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型: {name}，可选: {sorted(MODEL_REGISTRY)}")
    if name == "persistence":
        return Persistence(pred_len=pred_len)
    if name in {"dlinear", "linear"}:
        return MODEL_REGISTRY[name](
            seq_len=seq_len, pred_len=pred_len, n_vars=n_vars, **params
        )
    return MODEL_REGISTRY[name](
        seq_len=seq_len, pred_len=pred_len, n_vars=n_vars, **params
    )
