"""
Tiện ích training: seed, optimizer, checkpoint.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(params, cfg: Dict[str, Any]):
    opt_name = cfg.get("optimizer", "adam").lower()
    if opt_name == "adam":
        return torch.optim.Adam(
            params,
            lr=cfg.get("learning_rate", 1e-4),
            weight_decay=cfg.get("weight_decay", 0.0),
        )
    if opt_name == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.get("learning_rate", 1e-4),
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg.get("weight_decay", 0.0),
        )
    raise ValueError(f"Unknown optimizer: {opt_name}")


def save_checkpoint(state: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(model: torch.nn.Module, path: str, device=None):
    """
    Load checkpoint vào model.
    
    Args:
        model: Model instance
        path: Đường dẫn checkpoint
        device: Device string hoặc torch.device (None = auto-detect từ model)
    """
    if device is None:
        device = next(model.parameters()).device
    elif isinstance(device, torch.device):
        device = str(device)
    
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    return ckpt

