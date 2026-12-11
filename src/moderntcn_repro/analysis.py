"""实验结果汇总、表格生成与报告用图。"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from moderntcn_repro import utils
from moderntcn_repro.config import REPO_ROOT, ExperimentConfig
from moderntcn_repro.evaluate import RAW_DIR, RUNS_DIR
from moderntcn_repro.models import build_model

TABLE_DIR = REPO_ROOT / "results" / "tables"
FIGURE_DIR = REPO_ROOT / "results" / "figures"

MODEL_LABELS = {
    "modern_tcn": "ModernTCN",
    "dlinear": "DLinear",
    "linear": "Linear",
    "persistence": "Persistence",
}
MODEL_ORDER = ["modern_tcn", "dlinear", "linear", "persistence"]
SEEDS = [42, 3407, 2026]
COLORS = ["#2E5EAA", "#E07B39", "#4C9F70", "#8C564B"]


def _load_raw(pattern: str) -> list[dict[str, Any]]:
    """读取匹配前缀的所有实验结果。"""
    files = sorted(RAW_DIR.glob(pattern))
    payloads = []
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            payloads.append(json.load(handle))
    return payloads


def _mean_std(values: list[float]) -> tuple[float, float]:
    """返回均值与样本标准差（单值时标准差为 0）。"""
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=0))


def aggregate_results() -> list[Path]:
    """汇总主实验、消融与噪声实验，写入 CSV 表格。

    Returns:
        生成的 CSV 文件路径列表。
    """
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    main_rows = _aggregate_main()
    ablation_rows = _aggregate_ablation()
    outputs = [
        _write_csv(TABLE_DIR / "main_results.csv", main_rows),
        _write_csv(TABLE_DIR / "ablation_results.csv", ablation_rows),
    ]
    noise_rows = _aggregate_noise()
    if noise_rows:
        outputs.append(_write_csv(TABLE_DIR / "noise_results.csv", noise_rows))
    return outputs


def _aggregate_main() -> list[dict[str, Any]]:
    """汇总两个数据集上各方法的均值与标准差。"""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for payload in _load_raw("main_*.json"):
        config = payload["config"]
        grouped[(config["data"]["name"], config["model"]["name"])].append(payload)
    rows: list[dict[str, Any]] = []
    for dataset in ["ETTh1", "ETTh2"]:
        for model in MODEL_ORDER:
            payloads = grouped.get((dataset, model), [])
            if not payloads:
                continue
            mse_mean, mse_std = _mean_std([p["metrics"]["mse"] for p in payloads])
            mae_mean, mae_std = _mean_std([p["metrics"]["mae"] for p in payloads])
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "n_seeds": len(payloads),
                    "mse_mean": round(mse_mean, 6),
                    "mse_std": round(mse_std, 6),
                    "mae_mean": round(mae_mean, 6),
                    "mae_std": round(mae_std, 6),
                    "params": payloads[0]["resources"]["trainable_params"],
                    "train_time_sec_mean": round(
                        float(
                            np.mean(
                                [
                                    p["resources"].get("train_time_sec", 0.0)
                                    for p in payloads
                                ]
                            )
                        ),
                        2,
                    ),
                    "peak_memory_mb_max": round(
                        float(
                            max(
                                p["resources"].get("peak_memory_mb", 0.0)
                                for p in payloads
                            )
                        ),
                        1,
                    ),
                }
            )
    return rows


def _aggregate_ablation() -> list[dict[str, Any]]:
    """汇总大核尺寸与 RevIN 两个因素的消融结果。"""
    groups = {
        "kernel=3": _load_raw("ablation_etth1_kernel3*.json"),
        "kernel=15": _load_raw("ablation_etth1_kernel15*.json"),
        "kernel=51": _load_raw("main_etth1_modern_tcn*.json"),
        "no RevIN": _load_raw("ablation_etth1_no_revin*.json"),
    }
    rows: list[dict[str, Any]] = []
    for setting, payloads in groups.items():
        if not payloads:
            continue
        mse_mean, mse_std = _mean_std([p["metrics"]["mse"] for p in payloads])
        mae_mean, mae_std = _mean_std([p["metrics"]["mae"] for p in payloads])
        rows.append(
            {
                "setting": setting,
                "n_seeds": len(payloads),
                "mse_mean": round(mse_mean, 6),
                "mse_std": round(mse_std, 6),
                "mae_mean": round(mae_mean, 6),
                "mae_std": round(mae_std, 6),
            }
        )
    return rows


def _aggregate_noise() -> list[dict[str, Any]]:
    """汇总噪声鲁棒性实验。"""
    grouped: dict[tuple[str, float], list[float]] = defaultdict(list)
    for payload in _load_raw("noise_*.json"):
        key = (payload["model"], float(payload["noise_level"]))
        grouped[key].append(payload["metrics"]["mae"])
    rows = []
    for (model, level), values in sorted(grouped.items()):
        mean, std = _mean_std(values)
        rows.append(
            {
                "dataset": "ETTh1",
                "model": model,
                "model_label": MODEL_LABELS.get(model, model),
                "noise_level": level,
                "mae_mean": round(mean, 6),
                "mae_std": round(std, 6),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    """把字典行写成 CSV（不依赖 pandas 的列顺序控制）。"""
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read_table(name: str) -> list[dict[str, str]]:
    """读取汇总 CSV。"""
    import csv

    path = TABLE_DIR / name
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_all_figures() -> list[Path]:
    """生成报告所需的全部图形。"""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        figure_main_comparison(),
        figure_training_curves(),
        figure_ablation(),
        figure_noise_robustness(),
        figure_efficiency(),
        figure_prediction_example(),
    ]
    return [path for path in paths if path is not None]


def figure_main_comparison() -> Path | None:
    """主结果分组柱状图（MSE，带标准差误差棒）。"""
    rows = _read_table("main_results.csv")
    if not rows:
        return None
    datasets = ["ETTh1", "ETTh2"]
    models = MODEL_ORDER
    width = 0.2
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for index, model in enumerate(models):
        values, errors = [], []
        for dataset in datasets:
            match = [r for r in rows if r["dataset"] == dataset and r["model"] == model]
            values.append(float(match[0]["mse_mean"]) if match else 0.0)
            errors.append(float(match[0]["mse_std"]) if match else 0.0)
        positions = np.arange(len(datasets)) + (index - 1.5) * width
        bars = axis.bar(
            positions,
            values,
            width,
            yerr=errors,
            capsize=3,
            label=MODEL_LABELS[model],
            color=COLORS[index],
            edgecolor="black",
            linewidth=0.4,
        )
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.3f}",
                ha="center",
                fontsize=7,
            )
    axis.set_xticks(np.arange(len(datasets)), datasets)
    axis.set_ylabel("MSE (standardized)")
    axis.set_title("Long-term forecasting: seq_len=336, pred_len=96")
    axis.legend(fontsize=8, ncol=2)
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = FIGURE_DIR / "fig1_main_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_training_curves() -> Path | None:
    """ETTh1 上 ModernTCN 与 DLinear 的验证误差曲线。"""
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    drawn = False
    for model, color in [("modern_tcn", COLORS[0]), ("dlinear", COLORS[1])]:
        for seed in SEEDS:
            path = RAW_DIR / f"main_etth1_{model}_s{seed}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            history = payload.get("history", [])
            if not history:
                continue
            epochs = [item["epoch"] for item in history]
            losses = [item["val_loss"] for item in history]
            axis.plot(
                epochs,
                losses,
                color=color,
                alpha=0.75,
                linewidth=1.1,
                label=MODEL_LABELS[model] if seed == SEEDS[0] else None,
            )
            drawn = True
    if not drawn:
        plt.close(fig)
        return None
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation MSE")
    axis.set_title("ETTh1 validation curves (3 seeds)")
    axis.legend(fontsize=8)
    axis.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = FIGURE_DIR / "fig2_training_curves.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_ablation() -> Path | None:
    """消融实验柱状图。"""
    rows = _read_table("ablation_results.csv")
    if not rows:
        return None
    settings = [r["setting"] for r in rows]
    values = [float(r["mse_mean"]) for r in rows]
    errors = [float(r["mse_std"]) for r in rows]
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    bars = axis.bar(
        settings,
        values,
        yerr=errors,
        capsize=4,
        color=["#9EB9D4", "#7FA7CB", "#2E5EAA", "#C0504D"],
        edgecolor="black",
        linewidth=0.5,
    )
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.008,
            f"{value:.3f}",
            ha="center",
            fontsize=8,
        )
    axis.set_ylabel("MSE (standardized)")
    axis.set_title("Ablation on ETTh1 (mean ± std over 3 seeds)")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = FIGURE_DIR / "fig3_ablation.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_noise_robustness() -> Path | None:
    """输入噪声鲁棒性曲线。"""
    rows = _read_table("noise_results.csv")
    if not rows:
        return None
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    for model, color, marker in [
        ("modern_tcn", COLORS[0], "o"),
        ("dlinear", COLORS[1], "s"),
    ]:
        selected = [r for r in rows if r["model"] == model]
        if not selected:
            continue
        levels = [float(r["noise_level"]) for r in selected]
        means = [float(r["mae_mean"]) for r in selected]
        stds = [float(r["mae_std"]) for r in selected]
        axis.errorbar(
            levels,
            means,
            yerr=stds,
            marker=marker,
            color=color,
            capsize=3,
            linewidth=1.4,
            label=MODEL_LABELS[model],
        )
    axis.set_xlabel("Input Gaussian noise std (standardized space)")
    axis.set_ylabel("Test MAE")
    axis.set_title("Robustness to input noise on ETTh1")
    axis.legend(fontsize=8)
    axis.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = FIGURE_DIR / "fig4_noise_robustness.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_efficiency() -> Path | None:
    """参数量与 MSE 的关系图（无参数的 Persistence 不展示）。"""
    rows = _read_table("main_results.csv")
    rows = [
        r for r in rows if r["dataset"] == "ETTh1" and int(r["params"]) > 0
    ]
    if not rows:
        return None
    text_styles = {
        "Linear": {"xytext": (8, 2), "ha": "left", "va": "center"},
        "DLinear": {"xytext": (0, -16), "ha": "center", "va": "top"},
        "ModernTCN": {"xytext": (-6, 12), "ha": "right", "va": "bottom"},
    }
    fig, axis = plt.subplots(figsize=(7.0, 4.0))
    for index, row in enumerate(rows):
        params = int(row["params"]) / 1e6
        value = float(row["mse_mean"])
        axis.scatter(params, value, s=80, color=COLORS[index % len(COLORS)], zorder=3)
        style = text_styles.get(row["model_label"], {"xytext": (7, 6)})
        axis.annotate(
            f"{row['model_label']} ({value:.3f})",
            (params, value),
            textcoords="offset points",
            fontsize=9,
            **style,
        )
    axis.set_xlim(-0.02, 0.72)
    axis.set_ylim(0.3725, 0.3928)
    axis.set_xlabel("Trainable parameters (million)", fontsize=10)
    axis.set_ylabel("Test MSE (standardized)", fontsize=10)
    axis.set_title("MSE vs. model size on ETTh1", fontsize=11)
    axis.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = FIGURE_DIR / "fig5_efficiency.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def figure_prediction_example() -> Path | None:
    """测试集最后一个窗口的预测曲线示例。"""
    modern = RUNS_DIR / "main_etth1_modern_tcn_s42" / "test_predictions.npz"
    dlinear = RUNS_DIR / "main_etth1_dlinear_s42" / "test_predictions.npz"
    if not modern.exists() or not dlinear.exists():
        return None
    modern_data = np.load(modern)
    dlinear_data = np.load(dlinear)
    target = modern_data["targets"][-1, :, 6]
    modern_pred = modern_data["predictions"][-1, :, 6]
    dlinear_pred = dlinear_data["predictions"][-1, :, 6]
    fig, axis = plt.subplots(figsize=(7.2, 3.6))
    axis.plot(target, label="Ground truth", color="black", linewidth=1.6)
    axis.plot(modern_pred, label="ModernTCN", color=COLORS[0], linewidth=1.4)
    axis.plot(
        dlinear_pred, label="DLinear", color=COLORS[1], linewidth=1.2, linestyle="--"
    )
    axis.set_xlabel("Forecast step (hours)")
    axis.set_ylabel("OT (standardized)")
    axis.set_title("Example forecast on ETTh1 test set")
    axis.legend(fontsize=8)
    axis.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    path = FIGURE_DIR / "fig6_prediction_example.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


@torch.no_grad()
def benchmark_reparam(
    checkpoint: Path, config_path: Path, repeats: int = 30
) -> dict[str, Any]:
    """测量结构重参数化前后的推理延迟与输出差异。

    Args:
        checkpoint: 训练好的 ModernTCN 权重。
        config_path: 对应实验配置。
        repeats: 重复前向次数。

    Returns:
        包含延迟、最大输出差异与参数量的字典。
    """
    config = ExperimentConfig.from_yaml(config_path)
    device = utils.get_device(config.train.device)
    model = build_model(
        config.model.name,
        config.model.params,
        n_vars=7,
        seq_len=config.data.seq_len,
        pred_len=config.data.pred_len,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["state_dict"])
    model.eval()
    batch = torch.randn(32, config.data.seq_len, 7, device=device)
    with torch.no_grad():
        reference = model(batch)

    def measure() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                model(batch)
            end.record()
            torch.cuda.synchronize(device)
            return float(start.elapsed_time(end) / repeats)
        start_time = time.perf_counter()
        for _ in range(repeats):
            model(batch)
        return (time.perf_counter() - start_time) * 1000 / repeats

    params_before = utils.count_parameters(model)
    latency_before = measure()
    model.structural_reparam()
    with torch.no_grad():
        after = model(batch)
    max_diff = float((after - reference).abs().max().item())
    latency_after = measure()
    return {
        "params_before": params_before,
        "params_after": utils.count_parameters(model),
        "latency_ms_before": round(latency_before, 3),
        "latency_ms_after": round(latency_after, 3),
        "speedup": round(latency_before / latency_after, 3)
        if latency_after > 0
        else 0.0,
        "max_abs_diff": max_abs_diff_display(max_diff),
        "repeats": repeats,
        "device": str(device),
    }


def max_abs_diff_display(value: float) -> str:
    """把数值差异格式化为科学计数法字符串。"""
    return f"{value:.2e}"


def run_reparam_benchmark() -> Path | None:
    """在 ETTh1 主实验权重上运行重参数化基准并写出 CSV。"""
    checkpoint = RUNS_DIR / "main_etth1_modern_tcn_s42" / "best.pt"
    config_path = REPO_ROOT / "configs" / "main_etth1_modern_tcn.yaml"
    if not checkpoint.exists():
        return None
    record = benchmark_reparam(checkpoint, config_path)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "reparam_benchmark.csv"
    _write_csv(path, [record])
    return path
