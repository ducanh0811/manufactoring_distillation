"""
Teacher backbone: ResNet50 pretrained trên ImageNet, frozen trong quá trình train.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models
from typing import List


class ResNet50Teacher(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
    ):
        super().__init__()
        # Load ResNet50 pretrained trên ImageNet
        backbone = models.resnet50(pretrained=pretrained)
        
        # Extract các layers để lấy multi-scale features
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # stride 4 (không dùng)
        self.layer2 = backbone.layer2  # stride 8
        self.layer3 = backbone.layer3  # stride 16
        self.layer4 = backbone.layer4  # stride 32
        
        # Freeze tất cả parameters
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        self._feature_dims = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass trả về multi-scale features từ layer2, layer3, layer4.
        Returns: [f8, f16, f32] với channels [512, 1024, 2048]
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        
        f8 = self.layer2(x)   # stride 8, channels 512
        f16 = self.layer3(f8)  # stride 16, channels 1024
        f32 = self.layer4(f16) # stride 32, channels 2048
        
        return [f8, f16, f32]

    @torch.no_grad()
    def get_feature_dims(self, input_size: int = 256) -> List[int]:
        if self._feature_dims is not None:
            return self._feature_dims
        dummy = torch.randn(1, 3, input_size, input_size, device=next(self.parameters()).device)
        feats = self.forward(dummy)
        self._feature_dims = [f.shape[1] for f in feats]
        return self._feature_dims









