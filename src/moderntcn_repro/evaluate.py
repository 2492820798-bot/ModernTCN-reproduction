"""单个实验的执行入口：数据、模型、训练、测试与结果落盘。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from moderntcn_repro import utils
from moderntcn_repro.config import REPO_ROOT, ExperimentConfig
from moderntcn_repro.data import build_data
from moderntcn_repro.metrics import mae, mse, per_channel_mae
from moderntcn_repro.models import build_model
from moderntcn_repro.train import (
    evaluate_model,
    make_loader,
    summarize_training,
    train_model,
)

RAW_DIR = REPO_ROOT / "results" / "raw"
RUNS_DIR = REPO_ROOT / "runs"


def experiment_id(config: ExperimentConfig) -> str:
    """由实验名和种子生成唯一实验编号。"""
    return f"{config.experiment}_s{config.seed}"


def run_experiment(
    config: ExperimentConfig,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """执行一个完整实验并返回结果字典。

    Args:
        config: 实验配置。
        skip_existing: 若对应结果文件已存在则直接复用。

    Returns:
        包含指标、资源与训练历史的字典。
    """
    exp_id = experiment_id(config)
    result_path = RAW_DIR / f"{exp_id}.json"
    if skip_existing and result_path.exists():
        with result_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    logger = utils.setup_logging(REPO_ROOT / "results" / "logs" / f"{exp_id}.log")
    logger.info("开始实验 %s", exp_id)
    utils.seed_everything(config.seed)
    device = utils.get_device(config.train.device)
    bundle = build_data(config)

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = make_loader(
        bundle.train,
        config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        generator=generator,
    )
    val_loader = make_loader(
        bundle.val, config.train.batch_size, shuffle=False, num_workers=0
    )
    test_loader = make_loader(
        bundle.test, config.train.batch_size, shuffle=False, num_workers=0
    )

    model = build_model(
        config.model.name,
        config.model.params,
        n_vars=bundle.n_vars,
        seq_len=config.data.seq_len,
        pred_len=config.data.pred_len,
    )
    n_params = utils.count_parameters(model)
    logger.info("模型 %s，可训练参数 %d", config.model.name, n_params)

    training_summary: dict[str, float] = {}
    history: list[dict[str, float]] = []
    if config.model.name == "persistence":
        logger.info("Persistence 基线无需训练，直接评测")
    else:
        result = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config.train,
            device=device,
            checkpoint_path=RUNS_DIR / exp_id / "best.pt",
            logger=logger,
        )
        training_summary = summarize_training(result)
        history = result.history

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_start = time.perf_counter()
    predictions, targets = evaluate_model(model, test_loader, device)
    inference_seconds = time.perf_counter() - inference_start

    payload: dict[str, Any] = {
        "experiment": exp_id,
        "config": config.to_dict(),
        "metrics": {
            "mse": mse(predictions, targets),
            "mae": mae(predictions, targets),
            "per_channel_mae": per_channel_mae(predictions, targets).tolist(),
            "inference_time_sec": inference_seconds,
        },
        "resources": {"trainable_params": n_params, **training_summary},
        "history": history,
        "data": {
            "name": config.data.name,
            "n_vars": bundle.n_vars,
            "n_rows": bundle.n_rows,
            "train_size": len(bundle.train),
            "val_size": len(bundle.val),
            "test_size": len(bundle.test),
            "seq_len": config.data.seq_len,
            "pred_len": config.data.pred_len,
            "scaler_mean": bundle.mean.tolist(),
            "scaler_scale": bundle.scale.tolist(),
        },
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    utils.write_json(result_path, payload)
    (RUNS_DIR / exp_id).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        RUNS_DIR / exp_id / "test_predictions.npz",
        predictions=predictions,
        targets=targets,
    )
    logger.info(
        "实验 %s 完成: MSE=%.6f MAE=%.6f",
        exp_id,
        payload["metrics"]["mse"],
        payload["metrics"]["mae"],
    )
    return payload


def load_result(exp_id: str) -> dict[str, Any]:
    """读取指定实验的原始结果。

    Args:
        exp_id: 实验编号。

    Returns:
        结果字典。

    Raises:
        FileNotFoundError: 结果文件不存在。
    """
    path = RAW_DIR / f"{exp_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"结果文件不存在: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def result_path(exp_id: str) -> Path:
    """返回实验原始结果路径。"""
    return RAW_DIR / f"{exp_id}.json"
