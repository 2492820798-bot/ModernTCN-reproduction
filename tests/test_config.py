"""配置加载的单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from moderntcn_repro.config import REPO_ROOT, ExperimentConfig


def test_load_repository_config() -> None:
    """仓库内置配置应能正确解析。"""
    config = ExperimentConfig.from_yaml(
        REPO_ROOT / "configs" / "main_etth1_modern_tcn.yaml"
    )
    assert config.data.name == "ETTh1"
    assert config.data.seq_len == 336
    assert config.model.name == "modern_tcn"
    assert config.to_dict()["train"]["batch_size"] == 512


def test_missing_config_raises() -> None:
    """不存在的配置文件应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        ExperimentConfig.from_yaml(Path("configs/not_exists.yaml"))


def test_resolve_relative_path() -> None:
    """相对路径应解析到仓库根目录下。"""
    config = ExperimentConfig.from_yaml(
        REPO_ROOT / "configs" / "main_etth1_dlinear.yaml"
    )
    resolved = config.resolve_path(config.data.path)
    assert resolved.is_absolute()
    assert resolved.parent.name == "raw"
