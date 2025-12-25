"""
Inference API với model caching cho web UI.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image
import numpy as np
import torch
from torchvision import transforms

from src.models.kd_model import TeacherStudentKDModel
from src.visualization.heatmap import overlay_heatmap, apply_gaussian_filter
from src.data.imagenet_normalize import IMAGENET_MEAN, IMAGENET_STD


# Global cache để tránh reload model nhiều lần
_MODEL_CACHE: Dict[str, Tuple[TeacherStudentKDModel, str]] = {}


def load_model_for_category(
    category: str,
    checkpoint_root: str = "outputs",
    device: Optional[str] = None,
) -> TeacherStudentKDModel:
    """
    Load best checkpoint cho một category (với caching).
    
    Args:
        category: Tên category
        checkpoint_root: Root directory chứa outputs/<category>/checkpoints/
        device: "cuda" hoặc "cpu" (None = auto-detect)
    
    Returns:
        Loaded model ở eval mode
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    cache_key = f"{category}_{device}"
    
    # Check cache
    if cache_key in _MODEL_CACHE:
        model, loaded_device = _MODEL_CACHE[cache_key]
        if loaded_device == device:
            return model
    
    # Load checkpoint
    checkpoint_path = Path(checkpoint_root) / category / "checkpoints" / "best.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    
    # Create model
    model = TeacherStudentKDModel(
        teacher_name=cfg.get("teacher_name", "resnet50"),
        student_name=cfg.get("student_name", "resnet50"),
        img_size=cfg.get("img_size", 256),
        pretrained_teacher=cfg.get("pretrained_teacher", True),
        pretrained_student=cfg.get("pretrained_student", False),
        extract_layers=cfg.get("extract_layers", ["l2", "l3", "l4"]),
        lambda_l2=cfg.get("lambda_l2", 1.0),
        beta_encoder=cfg.get("beta_encoder", 0.0),
        layer_weights=cfg.get("layer_weights", None),
        image_score_method=cfg.get("image_score_method", "max"),
        topk=cfg.get("topk", 10),
        apply_gaussian=cfg.get("apply_gaussian", False),
        gaussian_sigma=cfg.get("gaussian_sigma", 4.0),
    ).to(device)
    
    # Load state dict
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    # Cache
    _MODEL_CACHE[cache_key] = (model, device)
    
    return model


def get_threshold_for_category(category: str, default: float = 0.5) -> float:
    """
    Lấy threshold cho một category (có thể đọc từ config sau).
    
    Args:
        category: Tên category
        default: Default threshold nếu không có config
    
    Returns:
        Threshold value
    """
    # TODO: Có thể đọc từ file config per-category
    return default


def preprocess_image(image: Image.Image, img_size: int = 256) -> torch.Tensor:
    """
    Preprocess PIL Image thành tensor cho model.
    
    Args:
        image: PIL Image (RGB)
        img_size: Target size
    
    Returns:
        Tensor [1, 3, H, W] normalized với ImageNet stats
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    
    tensor = transform(image)
    return tensor.unsqueeze(0)  # Add batch dimension


def infer_single_image(
    category: str,
    image: Image.Image,
    checkpoint_root: str = "outputs",
    device: Optional[str] = None,
    threshold: Optional[float] = None,
    img_size: int = 256,
) -> Dict[str, any]:
    """
    Chạy inference trên một ảnh.
    
    Args:
        category: Tên category
        image: PIL Image (RGB)
        checkpoint_root: Root directory cho checkpoints
        device: Device (None = auto)
        threshold: Threshold để phân loại (None = dùng default)
        img_size: Image size
    
    Returns:
        Dict với keys:
            - "original_image": PIL Image
            - "anomaly_map": numpy array [H, W] normalized 0-1
            - "overlay_image": PIL Image với heatmap overlay
            - "score": float anomaly score
            - "predicted_label": "normal" hoặc "anomaly"
    """
    # Load model (cached)
    model = load_model_for_category(category, checkpoint_root, device)
    
    if device is None:
        device = next(model.parameters()).device
    
    # Preprocess
    image_tensor = preprocess_image(image, img_size).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(image_tensor, mode="eval")
        anomaly_map_raw = outputs["anomaly_map"]  # Raw map (chưa apply Gaussian)
        image_scores_raw = outputs["image_scores"]  # Scores từ raw map
    
    # Apply Gaussian filter nếu config có (giống như trong evaluation)
    apply_gaussian = model.apply_gaussian
    gaussian_sigma = model.gaussian_sigma
    
    if apply_gaussian:
        # Convert to numpy để apply Gaussian filter
        anomaly_map_np = anomaly_map_raw[0].cpu().numpy()  # Remove batch dim
        # Apply Gaussian filter
        anomaly_map_smooth = apply_gaussian_filter(anomaly_map_np, sigma=gaussian_sigma)
        anomaly_map = torch.from_numpy(anomaly_map_smooth).unsqueeze(0).to(anomaly_map_raw.device)
        
        # Recompute image score từ smoothed map (giống như evaluation)
        if model.image_score_method == "max":
            image_score = float(anomaly_map.amax().item())
        elif model.image_score_method == "topk_mean":
            H, W = anomaly_map.shape[1], anomaly_map.shape[2]
            flat_map = anomaly_map.view(-1)
            topk_values, _ = torch.topk(flat_map, k=min(model.topk, H * W))
            image_score = float(topk_values.mean().item())
        else:
            image_score = float(anomaly_map.amax().item())
    else:
        # Dùng score từ model (đã tính từ raw map)
        anomaly_map = anomaly_map_raw
        image_score = float(image_scores_raw[0].item())
    
    # Convert to numpy
    fused_map_np = anomaly_map[0].cpu().numpy()  # Remove batch dim
    
    # Normalize anomaly map to 0-1
    fused_map_norm = (fused_map_np - fused_map_np.min()) / (fused_map_np.max() - fused_map_np.min() + 1e-8)
    
    # Create overlay (không apply Gaussian nữa vì đã apply ở trên nếu cần)
    img_array = np.array(image.resize((img_size, img_size)))
    overlay_pil = overlay_heatmap(
        img_array, 
        fused_map_norm, 
        apply_gaussian=False  # Đã apply Gaussian ở trên (nếu apply_gaussian=True)
    )
    
    # Get threshold
    if threshold is None:
        threshold = get_threshold_for_category(category)
    
    predicted_label = "anomaly" if image_score >= threshold else "normal"
    
    return {
        "original_image": image,
        "anomaly_map": fused_map_norm,
        "overlay_image": overlay_pil,
        "score": image_score,
        "predicted_label": predicted_label,
    }

