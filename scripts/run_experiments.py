"""批量运行论文复现的全部实验阶段。

用法::

    python scripts/run_experiments.py --stage main
    python scripts/run_experiments.py --stage ablation
    python scripts/run_experiments.py --stage noise
    python scripts/run_experiments.py --stage all
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from moderntcn_repro.config import ExperimentConfig  # noqa: E402
from moderntcn_repro.evaluate import run_experiment  # noqa: E402
from moderntcn_repro.extension import run_noise_experiment  # noqa: E402

SEEDS = [42, 3407, 2026]

MAIN_CONFIGS = [
    "configs/main_etth1_modern_tcn.yaml",
    "configs/main_etth1_dlinear.yaml",
    "configs/main_etth1_linear.yaml",
    "configs/main_etth1_persistence.yaml",
    "configs/main_etth2_modern_tcn.yaml",
    "configs/main_etth2_dlinear.yaml",
    "configs/main_etth2_linear.yaml",
    "configs/main_etth2_persistence.yaml",
]

ABLATION_CONFIGS = [
    "configs/ablation_etth1_kernel3.yaml",
    "configs/ablation_etth1_kernel15.yaml",
    "configs/ablation_etth1_no_revin.yaml",
]


def run_stage(stage: str, skip_existing: bool) -> list[str]:
    """运行一个实验阶段，返回失败清单。"""
    failures: list[str] = []
    if stage == "noise":
        run_noise_experiment(skip_existing=skip_existing)
        return failures
    configs = MAIN_CONFIGS if stage == "main" else ABLATION_CONFIGS
    for relative in configs:
        for seed in SEEDS:
            try:
                config = ExperimentConfig.from_yaml(REPO_ROOT / relative)
                config.seed = seed
                payload = run_experiment(config, skip_existing=skip_existing)
                print(
                    f"[ok] {payload['experiment']}: "
                    f"MSE={payload['metrics']['mse']:.6f} "
                    f"MAE={payload['metrics']['mae']:.6f}"
                )
            except Exception:  # noqa: BLE001 - 批处理需要继续执行后续实验
                failures.append(f"{relative} seed={seed}")
                traceback.print_exc()
    return failures


def main() -> int:
    """解析参数并依次执行阶段。"""
    parser = argparse.ArgumentParser(description="批量运行 ModernTCN 复现实验")
    parser.add_argument(
        "--stage", choices=["main", "ablation", "noise", "all"], default="main"
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    stages = ["main", "ablation", "noise"] if args.stage == "all" else [args.stage]
    failures: list[str] = []
    for stage in stages:
        print(f"\n===== 阶段: {stage} =====")
        failures.extend(run_stage(stage, args.skip_existing))
    if failures:
        print("\n失败实验:")
        for item in failures:
            print(" -", item)
        return 1
    print("\n全部实验完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
