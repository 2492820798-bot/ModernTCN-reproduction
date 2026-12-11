"""训练流程的集成冒烟测试（CPU，小规模合成数据）。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from moderntcn_repro.config import TrainConfig
from moderntcn_repro.data import make_datasets
from moderntcn_repro.models import build_model
from moderntcn_repro.train import make_loader, train_model


def test_training_smoke(tmp_path: Path) -> None:
    """两轮训练应能保存权重并返回有限误差。"""
    rng = np.random.default_rng(0)
    values = rng.normal(size=(120, 2)).astype(np.float32)
    bundle = make_datasets(values, 60, 90, 120, seq_len=24, pred_len=6)
    train_loader = make_loader(bundle.train, batch_size=16, shuffle=True)
    val_loader = make_loader(bundle.val, batch_size=16, shuffle=False)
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
    logger = logging.getLogger("smoke")
    logger.addHandler(logging.NullHandler())
    checkpoint = tmp_path / "best.pt"
    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=TrainConfig(
            epochs=2, batch_size=16, learning_rate=1e-3, patience=5, device="cpu"
        ),
        device=__import__("torch").device("cpu"),
        checkpoint_path=checkpoint,
        logger=logger,
    )
    assert checkpoint.exists()
    assert np.isfinite(result.best_val_loss)
    assert len(result.history) == 2
