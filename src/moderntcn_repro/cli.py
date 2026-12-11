"""命令行入口。

用法示例::

    python -m moderntcn_repro.cli run \
        --config configs/main_etth1_modern_tcn.yaml --seed 42
    python -m moderntcn_repro.cli aggregate
    python -m moderntcn_repro.cli figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from moderntcn_repro.config import ExperimentConfig
from moderntcn_repro.evaluate import run_experiment


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="ModernTCN 复现实验命令行")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="运行单个实验")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--seed", type=int, default=None)
    run_parser.add_argument(
        "--skip-existing", action="store_true", help="已有结果则跳过"
    )

    subparsers.add_parser("aggregate", help="汇总结果为 CSV 表格")
    subparsers.add_parser("figures", help="生成报告用图")
    subparsers.add_parser("noise", help="运行输入噪声鲁棒性实验")
    subparsers.add_parser("benchmark", help="测量结构重参数化的推理收益")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数并执行对应子命令。"""
    args = build_parser().parse_args(argv)
    if args.command == "run":
        config = ExperimentConfig.from_yaml(args.config)
        if args.seed is not None:
            config.seed = args.seed
        run_experiment(config, skip_existing=args.skip_existing)
        return 0
    if args.command == "aggregate":
        from moderntcn_repro.analysis import aggregate_results

        tables = aggregate_results()
        print(f"已生成 {len(tables)} 张汇总表")
        return 0
    if args.command == "figures":
        from moderntcn_repro.analysis import make_all_figures

        figures = make_all_figures()
        print(f"已生成 {len(figures)} 张图: {[str(p.name) for p in figures]}")
        return 0
    if args.command == "noise":
        from moderntcn_repro.extension import run_noise_experiment

        run_noise_experiment()
        return 0
    if args.command == "benchmark":
        from moderntcn_repro.analysis import run_reparam_benchmark

        path = run_reparam_benchmark()
        print(f"重参数化基准已写入: {path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
