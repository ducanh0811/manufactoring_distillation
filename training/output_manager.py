"""
Quản lý output directories cho từng category: logs, checkpoints, plots.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any


def get_category_output_dir(output_root: str, category: str) -> Path:
    """
    Trả về đường dẫn thư mục output cho một category.
    
    Args:
        output_root: Root directory (mặc định "outputs")
        category: Tên category (e.g. "bottle")
    
    Returns:
        Path object đến outputs/<category>/
    """
    return Path(output_root) / category


def setup_category_dirs(output_root: str, category: str) -> Dict[str, Path]:
    """
    Tạo các thư mục con cần thiết cho một category.
    
    Returns:
        Dict với keys: "root", "logs", "checkpoints", "plots"
    """
    root = get_category_output_dir(output_root, category)
    dirs = {
        "root": root,
        "logs": root / "logs",
        "checkpoints": root / "checkpoints",
        "plots": root / "plots",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs










