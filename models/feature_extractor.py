"""
Feature extractor wrapper cho ResNet50: trích xuất multi-scale features dạng dict.
Hỗ trợ cả teacher (frozen) và student encoder (trainable).
"""

from __future__ import annotations

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torchvision.models as models

try:
    from torchvision.models import ResNet50_Weights
    TORCHVISION_NEW_API = True
except ImportError:
    TORCHVISION_NEW_API = False


class ResNet50FeatureExtractor(nn.Module):
    """
    Wrapper cho ResNet50 để trích xuất features từ các stage khác nhau.
    Trả về dict với keys: "l1", "l2", "l3", "l4" tương ứng với layer1, layer2, layer3, layer4.
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        frozen: bool = False,
        extract_layers: Optional[List[str]] = None,
    ):
        """
        Args:
            pretrained: Load pretrained weights từ ImageNet
            frozen: Nếu True, freeze tất cả parameters và set eval mode
            extract_layers: List các layer cần extract (mặc định: ["l2", "l3", "l4"])
        """
        super().__init__()
        
        if extract_layers is None:
            extract_layers = ["l2", "l3", "l4"]
        self.extract_layers = extract_layers
        
        # Validate: l4 phải có trong extract_layers để decoder hoạt động
        if "l4" not in extract_layers:
            raise ValueError("extract_layers must include 'l4' (deepest stage required for decoder)")
        
        # Load ResNet50 pretrained
        if TORCHVISION_NEW_API:
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = models.resnet50(weights=weights)
        else:
            # Fallback cho PyTorch cũ
            backbone = models.resnet50(pretrained=pretrained)
        
        # Extract các layers
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # stride 4
        self.layer2 = backbone.layer2  # stride 8
        self.layer3 = backbone.layer3  # stride 16
        self.layer4 = backbone.layer4  # stride 32
        
        # Freeze nếu cần (cho teacher)
        if frozen:
            for p in self.parameters():
                p.requires_grad = False
            self.eval()
            # Đảm bảo BatchNorm và Dropout không update
            for module in self.modules():
                if isinstance(module, (nn.BatchNorm2d, nn.Dropout)):
                    module.eval()
        
        # Cache feature dimensions
        self._feature_dims: Optional[Dict[str, int]] = None
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass trả về dict features.
        
        Args:
            x: Input tensor [B, 3, H, W]
        
        Returns:
            Dict với keys là layer names ("l1", "l2", "l3", "l4") và values là feature tensors
        """
        features = {}
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Layer1: stride 4
        if "l1" in self.extract_layers:
            l1 = self.layer1(x)
            features["l1"] = l1
            x = l1
        else:
            x = self.layer1(x)
        
        # Layer2: stride 8
        if "l2" in self.extract_layers:
            l2 = self.layer2(x)
            features["l2"] = l2
            x = l2
        else:
            x = self.layer2(x)
        
        # Layer3: stride 16
        if "l3" in self.extract_layers:
            l3 = self.layer3(x)
            features["l3"] = l3
            x = l3
        else:
            x = self.layer3(x)
        
        # Layer4: stride 32 (luôn cần để decoder hoạt động)
        l4 = self.layer4(x)
        if "l4" in self.extract_layers:
            features["l4"] = l4
        
        return features
    
    def get_feature_dims(self, input_size: int = 256) -> Dict[str, int]:
        """
        Get feature dimensions cho mỗi layer.
        
        Args:
            input_size: Input image size
        
        Returns:
            Dict với keys là layer names và values là channel dimensions
        """
        if self._feature_dims is not None:
            return self._feature_dims
        
        # Get device safely
        params = list(self.parameters())
        if len(params) > 0:
            device = next(self.parameters()).device
        else:
            device = torch.device("cpu")
        
        dummy = torch.randn(1, 3, input_size, input_size, device=device)
        
        with torch.no_grad():
            feats = self.forward(dummy)
        
        self._feature_dims = {k: v.shape[1] for k, v in feats.items()}
        return self._feature_dims
    
    def get_feature_shapes(self, input_size: int = 256) -> Dict[str, tuple]:
        """
        Get feature shapes (B, C, H, W) cho mỗi layer.
        
        Args:
            input_size: Input image size
        
        Returns:
            Dict với keys là layer names và values là (C, H, W) tuples
        """
        # Get device safely
        params = list(self.parameters())
        if len(params) > 0:
            device = next(self.parameters()).device
        else:
            device = torch.device("cpu")
        
        dummy = torch.randn(1, 3, input_size, input_size, device=device)
        
        with torch.no_grad():
            feats = self.forward(dummy)
        
        return {k: tuple(v.shape[1:]) for k, v in feats.items()}

