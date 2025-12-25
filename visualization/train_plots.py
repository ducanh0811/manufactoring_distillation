"""
Plotting utilities cho training curves: loss, AUROC vs epoch.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np


def plot_loss_curve(history: Dict[str, List[Any]], out_path: Path) -> None:
    """
    Vẽ training loss curve.
    
    Args:
        history: Dict với keys "epoch" và "train_loss"
        out_path: Đường dẫn để lưu PNG
    """
    epochs = history["epoch"]
    losses = history["train_loss"]
    
    if len(epochs) == 0:
        return
    
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, losses, "b-", linewidth=2, label="Train Loss")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training Loss Curve", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_auroc_curve(history: Dict[str, List[Any]], out_path: Path) -> None:
    """
    Vẽ validation AUROC curve (chỉ plot các epoch có giá trị).
    
    Args:
        history: Dict với keys "epoch" và "val_auroc_image"
        out_path: Đường dẫn để lưu PNG
    """
    epochs = history["epoch"]
    aurocs = history["val_auroc_image"]
    
    # Filter out None values
    valid_data = [(e, a) for e, a in zip(epochs, aurocs) if a is not None]
    if len(valid_data) == 0:
        return
    
    valid_epochs, valid_aurocs = zip(*valid_data)
    
    plt.figure(figsize=(8, 5))
    plt.plot(valid_epochs, valid_aurocs, "g-", linewidth=2, marker="o", markersize=4, label="Image-Level AUROC")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("AUROC", fontsize=12)
    plt.title("Validation AUROC Curve", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.ylim([0.0, 1.0])
    plt.legend()
    plt.tight_layout()
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()










