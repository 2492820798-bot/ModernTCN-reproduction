"""通用工具：随机种子、设备选择与运行目录管理。"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

LOGGER_NAME = "moderntcn_repro"


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 与 PyTorch 的随机种子。

    Args:
        seed: 随机种子。

    Note:
        固定种子只能保证流程可重复，不同硬件与算子仍可能有细微差异。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "cuda") -> torch.device:
    """根据偏好选择计算设备，缺少 GPU 时自动回退到 CPU。"""
    if preference.startswith("cuda") and not torch.cuda.is_available():
        logging.getLogger(LOGGER_NAME).warning("CUDA 不可用，回退到 CPU")
        return torch.device("cpu")
    return torch.device(preference)


def setup_logging(log_file: Path | None = None) -> logging.Logger:
    """配置控制台与文件日志，返回项目根 logger。"""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """把结果字典以 UTF-8 JSON 写入磁盘。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型的可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
