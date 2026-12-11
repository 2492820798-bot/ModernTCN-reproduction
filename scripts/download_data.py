"""下载 ETT 公开数据集到 data/raw 目录。

数据来源: https://github.com/zhouhaoyi/ETDataset
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
BASE_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
DATASETS = {"ETTh1": "ETTh1.csv", "ETTh2": "ETTh2.csv"}
EXPECTED_COLUMNS = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]


def download(name: str, filename: str) -> Path:
    """下载单个数据集并做基本完整性校验。

    Args:
        name: 数据集名称。
        filename: 远程与本地文件名。

    Returns:
        本地文件路径。

    Raises:
        RuntimeError: 下载失败或列结构不符合预期。
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / filename
    if target.exists():
        print(f"[skip] {name} 已存在: {target}")
    else:
        url = f"{BASE_URL}/{filename}"
        print(f"[download] {url}")
        try:
            urllib.request.urlretrieve(url, target)
        except Exception as error:  # noqa: BLE001 - 网络错误需原样报告
            raise RuntimeError(f"下载 {name} 失败: {error}") from error
    frame = pd.read_csv(target)
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise RuntimeError(f"{name} 列结构异常: {list(frame.columns)}")
    print(f"[ok] {name}: {frame.shape[0]} 行, {frame.shape[1] - 1} 个变量")
    return target


def main() -> int:
    """下载全部数据集。"""
    for name, filename in DATASETS.items():
        download(name, filename)
    return 0


if __name__ == "__main__":
    sys.exit(main())
