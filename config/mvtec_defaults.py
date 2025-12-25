"""
Default cấu hình và danh sách category cho MVTec AD.
"""

from __future__ import annotations

import copy
import yaml
from typing import Any, Dict, Optional

# Danh sách 15 category chuẩn của MVTec AD
MVTTEC_CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]


def default_config() -> Dict[str, Any]:
    """Trả về dict cấu hình mặc định có thể override bằng YAML."""
    return {
        "dataset_root": "../mvtec_ad",
        "category": "bottle",
        "img_size": 256,
        "batch_size": 8,
        "num_workers": 4,
        "pin_memory": True,
        "epochs": 50,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "momentum": 0.9,
        "optimizer": "adam",  # hoặc "sgd"
        "device": "cuda",
        "output_root": "outputs",  # Root directory cho outputs/<category>/
        "save_dir": "checkpoints",  # Deprecated, dùng output_root
        "log_interval": 10,
        "val_interval": 1,  # số epoch giữa các lần eval nhanh
        "plot_interval": 5,  # số epoch giữa các lần update plots
        "seed": 42,
        "num_samples_viz": 4,
        # Model config
        "teacher_name": "resnet50",
        "student_name": "resnet50",
        "pretrained_teacher": True,
        "pretrained_student": False,
        "extract_layers": ["l2", "l3", "l4"],  # Layers to extract features from
        # Loss config
        "lambda_l2": 1.0,  # Weight for L2 loss in distillation
        "beta_encoder": 0.1,  # Weight for encoder alignment loss (0 = disabled, recommend > 0 để encoder nhận gradient tốt hơn)
        "layer_weights": None,  # Dict with weights per layer, e.g. {"l2": 1.0, "l3": 1.0, "l4": 1.0}
        # Inference config
        "image_score_method": "max",  # "max" or "topk_mean"
        "topk": 10,  # K for topk_mean method
        "apply_gaussian": False,  # Apply Gaussian blur to anomaly map
        "gaussian_sigma": 4.0,  # Standard deviation for Gaussian blur
    }


def load_config(yaml_path: Optional[str] = None) -> Dict[str, Any]:
    """Đọc YAML (nếu có) và merge với default."""
    cfg = default_config()
    if yaml_path:
        with open(yaml_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        # shallow merge cho đơn giản
        cfg.update(loaded)
    return cfg


def clone_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Deepcopy tiện lợi khi lặp nhiều category."""
    return copy.deepcopy(cfg)

