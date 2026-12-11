"""实验配置的数据结构与 YAML 加载逻辑。

配置只描述"做什么实验"，不包含任何本机绝对路径；数据与输出目录
均相对于仓库根目录解析，保证在其他机器上可以复跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    """数据与滑动窗口设置。

    Attributes:
        name: 数据集名称，例如 ``ETTh1``。
        path: 相对仓库根目录的 CSV 路径。
        seq_len: 输入历史窗口长度。
        pred_len: 预测长度。
        train_border: 训练集结束位置（行索引，不含）。
        val_border: 验证集结束位置（行索引，不含）。
        test_border: 测试集结束位置（行索引，不含）。
    """

    name: str = "ETTh1"
    path: str = "data/raw/ETTh1.csv"
    seq_len: int = 336
    pred_len: int = 96
    train_border: int = 8640
    val_border: int = 11520
    test_border: int = 14400


@dataclass
class ModelConfig:
    """模型选择及其超参数。

    Attributes:
        name: 模型名称，支持 ``modern_tcn``、``dlinear``、``linear``、
            ``persistence``。
        params: 传给模型构造函数的额外参数。
    """

    name: str = "modern_tcn"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    """训练协议，所有对比方法共享同一套设置以保证公平。"""

    epochs: int = 100
    batch_size: int = 512
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    patience: int = 20
    num_workers: int = 0
    device: str = "cuda"


@dataclass
class ExperimentConfig:
    """一个完整实验的配置。"""

    experiment: str
    seed: int
    data: DataConfig
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        """从 YAML 文件加载配置。

        Args:
            path: YAML 配置文件路径。

        Returns:
            解析后的实验配置对象。

        Raises:
            FileNotFoundError: 配置文件不存在。
            KeyError: 缺少必填字段。
        """
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {path}")
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        return cls(
            experiment=str(raw["experiment"]),
            seed=int(raw.get("seed", 42)),
            data=DataConfig(**raw["data"]),
            model=ModelConfig(**raw["model"]),
            train=TrainConfig(**raw.get("train", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """转换为可序列化字典，用于写入结果文件。"""
        return {
            "experiment": self.experiment,
            "seed": self.seed,
            "data": vars(self.data),
            "model": {"name": self.model.name, "params": self.model.params},
            "train": vars(self.train),
        }

    def resolve_path(self, relative: str) -> Path:
        """把配置中的相对路径解析为相对仓库根目录的绝对路径。"""
        candidate = Path(relative)
        if candidate.is_absolute():
            return candidate
        return REPO_ROOT / candidate
