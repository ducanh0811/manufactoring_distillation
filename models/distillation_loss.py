"""
Distillation Loss: Combined L2 + Cosine loss cho feature-level knowledge distillation.
Hỗ trợ multi-scale features và optional encoder alignment loss.
"""

from __future__ import annotations

from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedDistillationLoss(nn.Module):
    """
    Combined distillation loss: L2/MSE + Cosine similarity loss trên multi-scale features.
    
    Cho mỗi layer k:
    - L2 loss: ||F_T_k - F_S_k||^2
    - Cosine loss: 1 - cos(F_T_k, F_S_k)
    - Combined: w_k * (lambda * L2_k + L_cos_k)
    
    Total: sum over all layers
    """
    
    def __init__(
        self,
        layer_weights: Optional[Dict[str, float]] = None,
        lambda_l2: float = 1.0,
        eps: float = 1e-8,
    ):
        """
        Args:
            layer_weights: Dict với weights cho mỗi layer (mặc định: equal weights)
            lambda_l2: Weight cho L2 loss (mặc định: 1.0)
            eps: Epsilon cho numerical stability trong normalization
        """
        super().__init__()
        self.lambda_l2 = lambda_l2
        self.eps = eps
        self.layer_weights = layer_weights if layer_weights is not None else {}
    
    def normalize_features(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Normalize features theo channel dimension tại mỗi pixel.
        
        F_hat = F / (||F||_2 + eps)
        Tính norm theo chiều C (channel dimension).
        
        Args:
            feat: Feature tensor [B, C, H, W]
        
        Returns:
            Normalized feature tensor [B, C, H, W]
        """
        # Compute L2 norm along channel dimension: [B, 1, H, W]
        norm = torch.norm(feat, p=2, dim=1, keepdim=True) + self.eps
        return feat / norm
    
    def compute_l2_loss(self, feat_t: torch.Tensor, feat_s: torch.Tensor) -> torch.Tensor:
        """
        Compute L2/MSE loss: ||F_T - F_S||^2
        
        Args:
            feat_t: Teacher feature [B, C, H, W]
            feat_s: Student feature [B, C, H, W]
        
        Returns:
            Scalar loss value
        """
        # Ensure same shape
        if feat_t.shape != feat_s.shape:
            # Resize student feature to match teacher
            feat_s = F.interpolate(
                feat_s, 
                size=feat_t.shape[2:], 
                mode="bilinear", 
                align_corners=False
            )
        
        return F.mse_loss(feat_t, feat_s)
    
    def compute_cosine_loss(self, feat_t: torch.Tensor, feat_s: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity loss: 1 - cos(F_T, F_S)
        
        Args:
            feat_t: Teacher feature [B, C, H, W]
            feat_s: Student feature [B, C, H, W]
        
        Returns:
            Scalar loss value
        """
        # Ensure same shape
        if feat_t.shape != feat_s.shape:
            feat_s = F.interpolate(
                feat_s, 
                size=feat_t.shape[2:], 
                mode="bilinear", 
                align_corners=False
            )
        
        # Normalize features
        feat_t_norm = self.normalize_features(feat_t)
        feat_s_norm = self.normalize_features(feat_s)
        
        # Compute cosine similarity per spatial location
        # Reshape: [B, C, H, W] -> [B, C, HW]
        B, C, H, W = feat_t_norm.shape
        feat_t_flat = feat_t_norm.view(B, C, -1)  # [B, C, HW]
        feat_s_flat = feat_s_norm.view(B, C, -1)  # [B, C, HW]
        
        # Cosine similarity: dot product of normalized vectors
        cos_sim = (feat_t_flat * feat_s_flat).sum(dim=1)  # [B, HW]
        
        # Loss: 1 - mean(cosine_similarity)
        return 1.0 - cos_sim.mean()
    
    def forward(
        self,
        teacher_features: Dict[str, torch.Tensor],
        student_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute combined distillation loss.
        
        Args:
            teacher_features: Dict với teacher features {"l1": f1, "l2": f2, ...}
            student_features: Dict với student decoder features {"l1": g1, "l2": g2, ...}
        
        Returns:
            Total distillation loss (scalar)
        """
        total_loss = 0.0
        num_layers = 0
        
        # Process each layer
        for layer_name in teacher_features.keys():
            if layer_name not in student_features:
                continue
            
            feat_t = teacher_features[layer_name]
            feat_s = student_features[layer_name]
            
            # Compute L2 and Cosine losses
            l2_loss = self.compute_l2_loss(feat_t, feat_s)
            cos_loss = self.compute_cosine_loss(feat_t, feat_s)
            
            # Combined loss for this layer
            layer_loss = self.lambda_l2 * l2_loss + cos_loss
            
            # Apply layer weight
            weight = self.layer_weights.get(layer_name, 1.0)
            total_loss += weight * layer_loss
            num_layers += 1
        
        if num_layers == 0:
            raise ValueError("No matching layers found between teacher and student features")
        
        return total_loss / num_layers  # Average over layers


class EncoderAlignmentLoss(nn.Module):
    """
    Encoder alignment loss: ép student encoder features bám teacher features.
    Loss phụ để tránh shortcut (student encoder học trực tiếp từ teacher).
    
    L_enc = sum_k alpha_k * ||F_T_k - F_E_k||
    """
    
    def __init__(
        self,
        layer_weights: Optional[Dict[str, float]] = None,
        eps: float = 1e-8,
    ):
        """
        Args:
            layer_weights: Dict với weights cho mỗi layer (mặc định: equal weights)
            eps: Epsilon cho numerical stability
        """
        super().__init__()
        self.layer_weights = layer_weights if layer_weights is not None else {}
        self.eps = eps
    
    def normalize_features(self, feat: torch.Tensor) -> torch.Tensor:
        """Normalize features theo channel dimension."""
        norm = torch.norm(feat, p=2, dim=1, keepdim=True) + self.eps
        return feat / norm
    
    def forward(
        self,
        teacher_features: Dict[str, torch.Tensor],
        encoder_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute encoder alignment loss.
        
        Args:
            teacher_features: Dict với teacher features
            encoder_features: Dict với student encoder features
        
        Returns:
            Encoder alignment loss (scalar)
        """
        total_loss = 0.0
        num_layers = 0
        
        for layer_name in teacher_features.keys():
            if layer_name not in encoder_features:
                continue
            
            feat_t = teacher_features[layer_name]
            feat_e = encoder_features[layer_name]
            
            # Normalize features
            feat_t_norm = self.normalize_features(feat_t)
            feat_e_norm = self.normalize_features(feat_e)
            
            # Ensure same shape
            if feat_t_norm.shape != feat_e_norm.shape:
                feat_e_norm = F.interpolate(
                    feat_e_norm,
                    size=feat_t_norm.shape[2:],
                    mode="bilinear",
                    align_corners=False
                )
            
            # L1 loss (hoặc L2, tùy chọn)
            layer_loss = F.l1_loss(feat_t_norm, feat_e_norm)
            
            # Apply layer weight
            weight = self.layer_weights.get(layer_name, 1.0)
            total_loss += weight * layer_loss
            num_layers += 1
        
        if num_layers == 0:
            return torch.tensor(0.0, device=next(iter(teacher_features.values())).device)
        
        return total_loss / num_layers

