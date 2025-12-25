"""
Plotting utilities cho ROC curves (TPR vs FPR).
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
import numpy as np


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    out_path: Path,
    title: str = "",
) -> None:
    """
    Vẽ ROC curve (TPR vs FPR) và lưu PNG.
    
    Args:
        fpr: False Positive Rate array
        tpr: True Positive Rate array
        roc_auc: AUC score
        out_path: Đường dẫn để lưu PNG
        title: Optional title (nếu rỗng sẽ tự động tạo)
    """
    plt.figure(figsize=(8, 8))
    
    # Plot ROC curve
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    
    # Plot diagonal baseline (random classifier)
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random (AUC = 0.5000)")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    
    if title:
        plt.title(title, fontsize=14, fontweight="bold")
    else:
        plt.title(f"ROC Curve (AUC = {roc_auc:.4f})", fontsize=14, fontweight="bold")
    
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()










