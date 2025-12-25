"""
ImageNet normalization constants và helper functions.
Chuẩn ImageNet: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
"""

from __future__ import annotations

import torch
from torchvision import transforms as T

# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Tensor versions (for denormalization)
IMAGENET_MEAN_TENSOR = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
IMAGENET_STD_TENSOR = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def get_imagenet_normalize() -> T.Normalize:
    """
    Trả về transform Normalize với ImageNet statistics.
    
    Returns:
        torchvision.transforms.Normalize instance
    """
    return T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def denormalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Denormalize tensor đã được normalize theo ImageNet.
    
    Args:
        tensor: Tensor [B, 3, H, W] hoặc [3, H, W] đã normalize
    
    Returns:
        Denormalized tensor trong range [0, 1]
    """
    if tensor.dim() == 3:
        # [3, H, W]
        mean = IMAGENET_MEAN_TENSOR.to(tensor.device)
        std = IMAGENET_STD_TENSOR.to(tensor.device)
    else:
        # [B, 3, H, W]
        mean = IMAGENET_MEAN_TENSOR.to(tensor.device).unsqueeze(0)
        std = IMAGENET_STD_TENSOR.to(tensor.device).unsqueeze(0)
    
    return (tensor * std + mean).clamp(0, 1)


