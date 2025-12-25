"""
Student backbone: ResNet50 encoder đơn giản cho feature extraction.
"""

from __future__ import annotations

from typing import List, Optional
import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50Student(nn.Module):
    def __init__(
        self,
        model_name: str = "resnet50",
        pretrained: bool = False,
        teacher_dims: Optional[List[int]] = None,
    ):
        super().__init__()
        if model_name != "resnet50":
            raise ValueError(f"Unsupported student model: {model_name}")
        
        # Load ResNet50 (có thể pretrained hoặc không)
        backbone = models.resnet50(pretrained=pretrained)

        # Extract các layers cho feature extraction
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # stride 4 (không dùng)
        self.layer2 = backbone.layer2  # stride 8
        self.layer3 = backbone.layer3  # stride 16
        self.layer4 = backbone.layer4  # stride 32

        # ResNet50 channels: [512, 1024, 2048]
        student_dims = [512, 1024, 2048]  # layer2/3/4 channels
        self.student_dims = student_dims
        
        # Alignment layers để khớp với teacher dimensions (nếu cần)
        self.alignment_layers = nn.ModuleList()
        if teacher_dims is None:
            teacher_dims = student_dims
        for s_dim, t_dim in zip(student_dims, teacher_dims):
            if s_dim != t_dim:
                conv = nn.Conv2d(s_dim, t_dim, kernel_size=1, bias=False)
                nn.init.xavier_uniform_(conv.weight)
                self.alignment_layers.append(conv)
            else:
                # Identity layer nếu dimensions đã khớp
                self.alignment_layers.append(nn.Identity())

    def forward(self, x):
        """
        Forward pass trả về multi-scale features từ layer2, layer3, layer4.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)

        f8 = self.layer2(x)   # stride 8, channels 512
        f16 = self.layer3(f8)  # stride 16, channels 1024
        f32 = self.layer4(f16) # stride 32, channels 2048

        feats = [f8, f16, f32]
        # Align features với teacher dimensions nếu cần
        aligned = [layer(f) for f, layer in zip(feats, self.alignment_layers)]
        return aligned

    def get_feature_dims(self) -> List[int]:
        return self.student_dims









