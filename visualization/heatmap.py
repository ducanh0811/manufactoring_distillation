"""
Tạo overlay heatmap lên ảnh gốc với Gaussian filter để lọc noise.
"""

from __future__ import annotations

import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter


def apply_gaussian_filter(anomaly_map: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """
    Áp dụng Gaussian filter để lọc noise trong anomaly map.
    
    Args:
        anomaly_map: HxW float array
        sigma: Standard deviation của Gaussian filter (default: 4.0)
    
    Returns:
        Filtered anomaly map
    """
    return gaussian_filter(anomaly_map, sigma=sigma)


def overlay_heatmap(
    image_np: np.ndarray, 
    anomaly_map: np.ndarray, 
    alpha: float = 0.5,
    apply_gaussian: bool = True,
    gaussian_sigma: float = 4.0
) -> Image.Image:
    """
    Tạo overlay heatmap lên ảnh gốc với optional Gaussian filtering.
    
    Args:
        image_np: HxWx3 uint8
        anomaly_map: HxW float
        alpha: Transparency của heatmap overlay
        apply_gaussian: Có áp dụng Gaussian filter để lọc noise không
        gaussian_sigma: Standard deviation của Gaussian filter
    
    Returns:
        PIL Image với heatmap overlay
    """
    am = anomaly_map.copy()
    
    # Áp dụng Gaussian filter để lọc noise
    if apply_gaussian:
        am = apply_gaussian_filter(am, sigma=gaussian_sigma)
    
    # Normalize về [0, 1]
    am_norm = (am - am.min()) / (am.max() - am.min() + 1e-8)
    am_uint8 = (am_norm * 255).astype(np.uint8)
    
    # Tạo colormap
    heatmap = cv2.applyColorMap(am_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Resize nếu cần
    if heatmap.shape[:2] != image_np.shape[:2]:
        heatmap = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))
    
    # Overlay
    overlay = cv2.addWeighted(image_np, 1 - alpha, heatmap, alpha, 0)
    return Image.fromarray(overlay)









