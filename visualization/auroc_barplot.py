"""
Visualization: Vẽ biểu đồ AUROC với x-label là các classes và y-label là chỉ số AUROC.
Hỗ trợ 3 loại metrics: image-level AUROC, pixel-level AUROC, và PRO.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Literal


def plot_auroc_by_classes(
    results: Dict[str, Dict[str, float]],
    metric: Literal["image_auroc", "pixel_auroc", "pro_score"] = "image_auroc",
    out_path: Optional[Path] = None,
    title: Optional[str] = None,
    figsize: tuple = (12, 6),
    bar_color: str = "steelblue",
    show_values: bool = True,
    ylim: Optional[tuple] = None,
) -> None:
    """
    Vẽ biểu đồ bar chart với x-label là classes và y-label là AUROC.
    
    Args:
        results: Dict với key là category name, value là dict chứa metrics
                 Ví dụ: {"bottle": {"image_auroc": 0.95, "pixel_auroc": 0.88, "pro_score": 0.82}, ...}
        metric: Metric cần vẽ ("image_auroc", "pixel_auroc", hoặc "pro_score")
        out_path: Đường dẫn để lưu hình (nếu None thì không lưu)
        title: Title của biểu đồ (nếu None sẽ tự động tạo)
        figsize: Kích thước figure
        bar_color: Màu của bars
        show_values: Có hiển thị giá trị trên mỗi bar không
        ylim: Giới hạn trục y (nếu None thì tự động)
    """
    # Extract categories và values
    categories = sorted(results.keys())
    values = [results[cat].get(metric, 0.0) for cat in categories]
    
    # Tạo figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Vẽ bar chart
    bars = ax.bar(categories, values, color=bar_color, alpha=0.7, edgecolor="black", linewidth=1.2)
    
    # Hiển thị giá trị trên mỗi bar
    if show_values:
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    
    # Labels và title
    metric_labels = {
        "image_auroc": "Image-level AUROC",
        "pixel_auroc": "Pixel-level AUROC",
        "pro_score": "PRO Score",
    }
    metric_label = metric_labels.get(metric, metric)
    
    ax.set_xlabel("Classes", fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_label, fontsize=12, fontweight="bold")
    
    if title is None:
        title = f"{metric_label} by Classes"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    
    # Rotate x-axis labels nếu cần
    plt.xticks(rotation=45, ha="right")
    
    # Set y-axis limits
    if ylim is None:
        # Tự động set với margin nhỏ
        y_min = max(0.0, min(values) - 0.05)
        y_max = min(1.0, max(values) + 0.05)
        ax.set_ylim(y_min, y_max)
    else:
        ax.set_ylim(ylim)
    
    # Grid
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")
    ax.set_axisbelow(True)
    
    # Thêm đường baseline (0.5 cho AUROC)
    if metric in ["image_auroc", "pixel_auroc"]:
        ax.axhline(y=0.5, color="red", linestyle="--", linewidth=1.5, alpha=0.7, label="Random (0.5)")
        ax.legend(loc="lower right", fontsize=10)
    
    plt.tight_layout()
    
    # Lưu file nếu có path
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved AUROC bar plot -> {out_path}")
    
    plt.close()


def plot_all_metrics_by_classes(
    results: Dict[str, Dict[str, float]],
    out_path: Optional[Path] = None,
    figsize: tuple = (16, 5),
) -> None:
    """
    Vẽ 3 biểu đồ cho 3 metrics: image-level AUROC, pixel-level AUROC, và PRO.
    
    Args:
        results: Dict với key là category name, value là dict chứa metrics
        out_path: Đường dẫn để lưu hình
        figsize: Kích thước figure
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    metrics = ["image_auroc", "pixel_auroc", "pro_score"]
    metric_titles = ["Image-level AUROC", "Pixel-level AUROC", "PRO Score"]
    colors = ["steelblue", "forestgreen", "coral"]
    
    categories = sorted(results.keys())
    
    for idx, (metric, title, color) in enumerate(zip(metrics, metric_titles, colors)):
        ax = axes[idx]
        values = [results[cat].get(metric, 0.0) for cat in categories]
        
        bars = ax.bar(categories, values, color=color, alpha=0.7, edgecolor="black", linewidth=1.2)
        
        # Hiển thị giá trị
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        
        ax.set_xlabel("Classes", fontsize=11, fontweight="bold")
        ax.set_ylabel(title, fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")
        ax.set_axisbelow(True)
        
        # Baseline cho AUROC metrics
        if metric in ["image_auroc", "pixel_auroc"]:
            ax.axhline(y=0.5, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
        
        # Set y-axis limits
        y_min = max(0.0, min(values) - 0.05)
        y_max = min(1.0, max(values) + 0.05)
        ax.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved all metrics bar plot -> {out_path}")
    
    plt.close()


def plot_auroc_comparison(
    results_list: List[Dict[str, Dict[str, float]]],
    labels: List[str],
    metric: Literal["image_auroc", "pixel_auroc", "pro_score"] = "image_auroc",
    out_path: Optional[Path] = None,
    title: Optional[str] = None,
    figsize: tuple = (14, 6),
) -> None:
    """
    Vẽ biểu đồ so sánh AUROC giữa nhiều models/experiments.
    
    Args:
        results_list: List các dict results (mỗi dict là kết quả của một model)
        labels: List tên của các models/experiments
        metric: Metric cần so sánh
        out_path: Đường dẫn để lưu hình
        title: Title của biểu đồ
        figsize: Kích thước figure
    """
    # Lấy tất cả categories từ results đầu tiên
    all_categories = sorted(set(cat for results in results_list for cat in results.keys()))
    
    # Tạo data matrix
    data = []
    for results in results_list:
        row = [results.get(cat, {}).get(metric, 0.0) for cat in all_categories]
        data.append(row)
    
    data = np.array(data)
    
    # Vẽ grouped bar chart
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(all_categories))
    width = 0.8 / len(labels)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    
    for idx, (label, color) in enumerate(zip(labels, colors)):
        offset = (idx - len(labels) / 2 + 0.5) * width
        bars = ax.bar(x + offset, data[idx], width, label=label, color=color, alpha=0.7, edgecolor="black")
        
        # Hiển thị giá trị
        for bar, val in zip(bars, data[idx]):
            if val > 0:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    
    metric_labels = {
        "image_auroc": "Image-level AUROC",
        "pixel_auroc": "Pixel-level AUROC",
        "pro_score": "PRO Score",
    }
    metric_label = metric_labels.get(metric, metric)
    
    ax.set_xlabel("Classes", fontsize=12, fontweight="bold")
    ax.set_ylabel(metric_label, fontsize=12, fontweight="bold")
    
    if title is None:
        title = f"{metric_label} Comparison by Classes"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    
    ax.set_xticks(x)
    ax.set_xticklabels(all_categories, rotation=45, ha="right")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y", linestyle="--")
    ax.set_axisbelow(True)
    
    if metric in ["image_auroc", "pixel_auroc"]:
        ax.axhline(y=0.5, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
    
    plt.tight_layout()
    
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"✓ Saved AUROC comparison plot -> {out_path}")
    
    plt.close()


