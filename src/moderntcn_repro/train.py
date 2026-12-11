"""训练与评测流程。

所有方法共享同一套优化器、学习率调度、早停规则与评价代码，
确保对比公平。训练损失与报告指标均在标准化空间计算。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from moderntcn_repro.config import TrainConfig
from moderntcn_repro.metrics import mae, mse


def make_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """构造 DataLoader，测试集不丢弃尾部样本。"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        generator=generator,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """在给定数据加载器上预测并返回 (预测, 真值)。

    Args:
        model: 已训练模型。
        loader: 数据加载器。
        device: 计算设备。

    Returns:
        两个形状为 (n_samples, pred_len, n_vars) 的数组。
    """
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        output = model(batch_x)
        predictions.append(output.detach().cpu().numpy())
        targets.append(batch_y.numpy())
    return np.concatenate(predictions), np.concatenate(targets)


@dataclass
class TrainResult:
    """一次训练运行的输出记录。"""

    best_epoch: int
    best_val_loss: float
    train_time_sec: float
    epoch_times_sec: list[float]
    history: list[dict[str, float]]
    peak_memory_mb: float


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
    checkpoint_path: Path,
    logger: logging.Logger,
) -> TrainResult:
    """按统一协议训练模型，并在验证集上早停。

    Args:
        model: 待训练模型。
        train_loader: 训练集加载器。
        val_loader: 验证集加载器。
        config: 训练超参数。
        device: 计算设备。
        checkpoint_path: 最佳权重保存路径。
        logger: 日志记录器。

    Returns:
        训练结果记录。
    """
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # 官方脚本虽然创建了 OneCycleLR，但只在 lradj=TST 时 step；
    # ETTh1/ETTh2 脚本使用 lradj=type3，因此实际训练为恒定学习率。
    logger.info("学习率策略: 恒定 lr=%g", config.learning_rate)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []
    epoch_times: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_pred, val_true = evaluate_model(model, val_loader, device)
        val_loss = mse(val_pred, val_true)
        epoch_seconds = time.perf_counter() - epoch_start
        epoch_times.append(epoch_seconds)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": mae(val_pred, val_true),
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": epoch_seconds,
            }
        )
        logger.info(
            "epoch %03d | train %.6f | val %.6f | val_mae %.6f | %.1fs",
            epoch,
            train_loss,
            val_loss,
            history[-1]["val_mae"],
            epoch_seconds,
        )

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                logger.info("验证集连续 %d 轮未提升，提前停止", config.patience)
                break

    train_time = time.perf_counter() - start
    peak_memory = 0.0
    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated(device) / (1024**2)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return TrainResult(
        best_epoch=best_epoch,
        best_val_loss=best_val,
        train_time_sec=train_time,
        epoch_times_sec=epoch_times,
        history=history,
        peak_memory_mb=peak_memory,
    )


def summarize_training(result: TrainResult) -> dict[str, float]:
    """把训练结果整理为可序列化摘要。"""
    return {
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "train_time_sec": result.train_time_sec,
        "mean_epoch_sec": float(np.mean(result.epoch_times_sec))
        if result.epoch_times_sec
        else 0.0,
        "peak_memory_mb": result.peak_memory_mb,
    }
