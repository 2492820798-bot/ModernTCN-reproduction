"""扩展实验：输入噪声鲁棒性。

在固定训练权重的前提下，向测试输入加入不同强度的高斯噪声，
比较 ModernTCN 与 DLinear 的误差增长曲线。该实验检验的是
"结构本身对输入扰动的稳定性"，不重新训练模型。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from moderntcn_repro import utils
from moderntcn_repro.config import REPO_ROOT, ExperimentConfig
from moderntcn_repro.data import build_data
from moderntcn_repro.evaluate import RAW_DIR, RUNS_DIR
from moderntcn_repro.metrics import mae, mse
from moderntcn_repro.models import build_model
from moderntcn_repro.train import make_loader

NOISE_LEVELS = (0.0, 0.05, 0.1, 0.2, 0.4)
SEEDS = (42, 3407, 2026)


@torch.no_grad()
def _evaluate_with_noise(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    noise_level: float,
    generator: torch.Generator,
) -> tuple[float, float]:
    """在加噪输入上评测，返回 (MSE, MAE)。"""
    model.eval()
    predictions = []
    targets = []
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        if noise_level > 0:
            noise = (
                torch.randn(batch_x.shape, generator=generator, device=device)
                * noise_level
            )
            batch_x = batch_x + noise
        output = model(batch_x)
        predictions.append(output.detach().cpu().numpy())
        targets.append(batch_y.numpy())
    prediction = np.concatenate(predictions)
    target = np.concatenate(targets)
    return mse(prediction, target), mae(prediction, target)


def run_noise_experiment(skip_existing: bool = True) -> list[Path]:
    """对两个模型在多个噪声强度下评测并保存结果。

    Args:
        skip_existing: 已存在的结果是否跳过。

    Returns:
        新增或复用的结果文件路径列表。
    """
    logger = utils.setup_logging(REPO_ROOT / "results" / "logs" / "noise.log")
    configs = {
        "modern_tcn": ExperimentConfig.from_yaml(
            REPO_ROOT / "configs" / "main_etth1_modern_tcn.yaml"
        ),
        "dlinear": ExperimentConfig.from_yaml(
            REPO_ROOT / "configs" / "main_etth1_dlinear.yaml"
        ),
    }
    paths: list[Path] = []
    for model_name, config in configs.items():
        utils.seed_everything(config.seed)
        device = utils.get_device(config.train.device)
        bundle = build_data(config)
        test_loader = make_loader(
            bundle.test, config.train.batch_size, shuffle=False, num_workers=0
        )
        for seed in SEEDS:
            checkpoint = RUNS_DIR / f"main_etth1_{model_name}_s{seed}" / "best.pt"
            if not checkpoint.exists():
                logger.warning("缺少权重文件，跳过: %s", checkpoint)
                continue
            model = build_model(
                config.model.name,
                config.model.params,
                n_vars=bundle.n_vars,
                seq_len=config.data.seq_len,
                pred_len=config.data.pred_len,
            ).to(device)
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(state["state_dict"])
            for level in NOISE_LEVELS:
                result_path = (
                    RAW_DIR / f"noise_{model_name}_ETTh1_l{level:.2f}_s{seed}.json"
                )
                if skip_existing and result_path.exists():
                    paths.append(result_path)
                    continue
                generator = torch.Generator(device=device)
                generator.manual_seed(seed * 1000 + int(level * 1000))
                mse_value, mae_value = _evaluate_with_noise(
                    model, test_loader, device, level, generator
                )
                payload = {
                    "experiment": result_path.stem,
                    "model": model_name,
                    "dataset": "ETTh1",
                    "noise_level": level,
                    "seed": seed,
                    "metrics": {"mse": mse_value, "mae": mae_value},
                }
                utils.write_json(result_path, payload)
                logger.info(
                    "%s seed=%d noise=%.2f MSE=%.6f MAE=%.6f",
                    model_name,
                    seed,
                    level,
                    mse_value,
                    mae_value,
                )
                paths.append(result_path)
    return paths


if __name__ == "__main__":
    run_noise_experiment()
