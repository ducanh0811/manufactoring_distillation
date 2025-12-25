"""
Teacher-Student KD model với Encoder-Decoder architecture cho anomaly detection.
Teacher = ResNet50 (frozen) + Student Encoder = ResNet50 (trainable) + Student Decoder (trainable).
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.feature_extractor import ResNet50FeatureExtractor
from src.models.student_decoder import MirrorDecoder
from src.models.distillation_loss import CombinedDistillationLoss, EncoderAlignmentLoss


class TeacherStudentKDModel(nn.Module):
    """
    Teacher-Student Knowledge Distillation model với Encoder-Decoder architecture.
    
    Architecture:
    - Teacher: ResNet50 (frozen, pretrained) -> extracts features {F_T_k}
    - Student Encoder: ResNet50 (trainable) -> extracts features {F_E_k}
    - Student Decoder: Mirror decoder -> decodes F_E_l4 -> {F_S_k}
    
    Loss:
    - Distillation loss: L2 + Cosine trên {F_T_k} vs {F_S_k}
    - Encoder alignment loss (optional): L1 trên {F_T_k} vs {F_E_k}
    """
    
    def __init__(
        self,
        teacher_name: str = "resnet50",
        student_name: str = "resnet50",
        img_size: int = 256,
        pretrained_teacher: bool = True,
        pretrained_student: bool = False,
        extract_layers: Optional[List[str]] = None,
        # Loss config
        lambda_l2: float = 1.0,
        beta_encoder: float = 0.0,  # Weight cho encoder alignment loss (0 = disabled)
        layer_weights: Optional[Dict[str, float]] = None,
        # Inference config
        image_score_method: str = "max",  # "max" or "topk_mean"
        topk: int = 10,
        apply_gaussian: bool = False,
        gaussian_sigma: float = 4.0,
    ):
        """
        Args:
            teacher_name: Teacher model name (mặc định: "resnet50")
            student_name: Student encoder model name (mặc định: "resnet50")
            img_size: Input image size
            pretrained_teacher: Load pretrained weights cho teacher
            pretrained_student: Load pretrained weights cho student encoder
            extract_layers: List các layer cần extract (mặc định: ["l2", "l3", "l4"])
            lambda_l2: Weight cho L2 loss trong distillation
            beta_encoder: Weight cho encoder alignment loss (0 = disabled)
            layer_weights: Dict với weights cho mỗi layer trong loss
            image_score_method: Method để tính image-level score ("max" or "topk_mean")
            topk: K cho topk_mean method
            apply_gaussian: Áp dụng Gaussian blur cho anomaly map
            gaussian_sigma: Standard deviation cho Gaussian blur
        """
        super().__init__()
        
        if extract_layers is None:
            extract_layers = ["l2", "l3", "l4"]
        self.extract_layers = extract_layers
        self.img_size = img_size
        self.image_score_method = image_score_method
        self.topk = topk
        self.apply_gaussian = apply_gaussian
        self.gaussian_sigma = gaussian_sigma
        
        # Teacher: ResNet50 frozen, pretrained
        self.teacher = ResNet50FeatureExtractor(
            pretrained=pretrained_teacher,
            frozen=True,  # Always frozen
            extract_layers=extract_layers,
        )
        
        # Student Encoder: ResNet50 trainable
        self.student_encoder = ResNet50FeatureExtractor(
            pretrained=pretrained_student,
            frozen=False,  # Trainable
            extract_layers=extract_layers,
        )
        
        # Get feature dimensions từ teacher và encoder
        teacher_dims = self.teacher.get_feature_dims(input_size=img_size)
        encoder_dims = self.student_encoder.get_feature_dims(input_size=img_size)
        
        # Validate: encoder phải có l4
        if "l4" not in encoder_dims:
            raise ValueError("Student encoder must extract 'l4' feature for decoder to work")
        
        # Student Decoder: Mirror decoder
        self.student_decoder = MirrorDecoder(
            encoder_dims=encoder_dims,
            decoder_dims=teacher_dims,  # Match teacher dimensions
            extract_layers=extract_layers,
        )
        
        # Loss modules
        self.distill_loss = CombinedDistillationLoss(
            layer_weights=layer_weights,
            lambda_l2=lambda_l2,
        )
        
        self.encoder_loss = None
        if beta_encoder > 0:
            self.encoder_loss = EncoderAlignmentLoss(
                layer_weights=layer_weights,
            )
            self.beta_encoder = beta_encoder
        else:
            self.beta_encoder = 0.0
    
    def forward_features(
        self, 
        x: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Forward pass để lấy features từ teacher, student encoder, và student decoder.
        
        Args:
            x: Input images [B, 3, H, W]
        
        Returns:
            Tuple (teacher_features, encoder_features, decoder_features)
        """
        # Teacher features (frozen, no grad) - đảm bảo luôn ở eval mode
        self.teacher.eval()
        with torch.no_grad():
            teacher_feats = self.teacher(x)
        
        # Student encoder và decoder: set mode theo self.training để đảm bảo gradient flow
        if self.training:
            self.student_encoder.train()
            self.student_decoder.train()
        else:
            self.student_encoder.eval()
            self.student_decoder.eval()
        
        # Student encoder features (trainable) - gradient sẽ flow về đây từ decoder
        encoder_feats = self.student_encoder(x)
        
        # Student decoder features (trainable) - gradient từ loss sẽ flow về đây, sau đó về encoder
        decoder_feats = self.student_decoder(encoder_feats)
        
        return teacher_feats, encoder_feats, decoder_feats
    
    def compute_loss(
        self,
        teacher_feats: Dict[str, torch.Tensor],
        encoder_feats: Dict[str, torch.Tensor],
        decoder_feats: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss: distillation loss + encoder alignment loss.
        
        Lưu ý: Distillation loss (teacher vs decoder) sẽ có gradient flow về encoder
        thông qua decoder (vì decoder nhận encoder_feats làm input).
        Encoder alignment loss cung cấp gradient trực tiếp cho encoder.
        
        Args:
            teacher_feats: Teacher features
            encoder_feats: Student encoder features
            decoder_feats: Student decoder features
        
        Returns:
            Dict với "total", "distill", và "encoder" (nếu có) losses
        """
        # Distillation loss: teacher vs decoder
        # Gradient từ loss này sẽ flow về decoder, sau đó về encoder (vì decoder(encoder_feats))
        loss_distill = self.distill_loss(teacher_feats, decoder_feats)
        
        losses = {
            "total": loss_distill,
            "distill": loss_distill,
        }
        
        # Encoder alignment loss (optional) - cung cấp gradient trực tiếp cho encoder
        # Nên bật (beta_encoder > 0) để encoder nhận gradient tốt hơn
        if self.encoder_loss is not None and self.beta_encoder > 0:
            loss_encoder = self.encoder_loss(teacher_feats, encoder_feats)
            losses["encoder"] = loss_encoder
            losses["total"] = loss_distill + self.beta_encoder * loss_encoder
        else:
            losses["encoder"] = torch.tensor(0.0, device=loss_distill.device)
            # Nếu không có encoder alignment loss, encoder vẫn nhận gradient gián tiếp qua decoder
        
        return losses
    
    def compute_anomaly_map(
        self,
        teacher_feats: Dict[str, torch.Tensor],
        decoder_feats: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Compute anomaly localization map từ teacher và decoder features.
        
        Cho mỗi layer k:
        M_k = lambda * L2_map(F_T_k, F_S_k) + Cos_map(F_T_k, F_S_k)
        
        Upsample về input size, rồi sum/avg theo tầng.
        
        Args:
            teacher_feats: Teacher features dict
            decoder_feats: Student decoder features dict
        
        Returns:
            Tuple (fused_map, list_of_layer_maps)
        """
        maps = {}
        
        for layer_name in sorted(self.extract_layers, key=lambda x: int(x[1])):
            if layer_name not in teacher_feats or layer_name not in decoder_feats:
                continue
            
            feat_t = teacher_feats[layer_name]
            feat_s = decoder_feats[layer_name]
            
            # Ensure same shape
            if feat_t.shape != feat_s.shape:
                feat_s = F.interpolate(
                    feat_s,
                    size=feat_t.shape[2:],
                    mode="bilinear",
                    align_corners=False
                )
            
            # Normalize features (dùng cùng eps như trong distillation_loss để nhất quán)
            eps = self.distill_loss.eps
            norm_t = torch.norm(feat_t, p=2, dim=1, keepdim=True) + eps
            norm_s = torch.norm(feat_s, p=2, dim=1, keepdim=True) + eps
            feat_t_norm = feat_t / norm_t
            feat_s_norm = feat_s / norm_s
            
            # L2 map: ||F_T - F_S||^2 per pixel
            l2_map = F.mse_loss(feat_t_norm, feat_s_norm, reduction='none')  # [B, C, H, W]
            l2_map = l2_map.sum(dim=1)  # [B, H, W]
            
            # Cosine map: 1 - cosine_similarity per pixel
            cos_sim = (feat_t_norm * feat_s_norm).sum(dim=1)  # [B, H, W]
            cos_map = 1.0 - cos_sim
            
            # Combined map per layer
            layer_map = self.distill_loss.lambda_l2 * l2_map + cos_map
            
            # Upsample về input size
            up_map = F.interpolate(
                layer_map.unsqueeze(1),
                size=(self.img_size, self.img_size),
                mode="bilinear",
                align_corners=False
            ).squeeze(1)
            
            maps[layer_name] = up_map
        
        # Fuse multi-scale maps (weighted average nếu có layer_weights, ngược lại simple average)
        if len(maps) == 0:
            raise ValueError("No maps generated")
        
        # Apply layer weights nếu có (giống như trong loss computation để nhất quán)
        if self.distill_loss.layer_weights:
            weighted_maps = []
            total_weight = 0.0
            for layer_name, layer_map in maps.items():
                weight = self.distill_loss.layer_weights.get(layer_name, 1.0)
                weighted_maps.append(weight * layer_map)
                total_weight += weight
            if total_weight > 0:
                fused = sum(weighted_maps) / total_weight
            else:
                fused = sum(maps.values()) / len(maps)
        else:
            fused = sum(maps.values()) / len(maps)
        
        # Convert maps dict to list for backward compatibility (sorted by layer name)
        maps_list = [maps[layer_name] for layer_name in sorted(maps.keys(), key=lambda x: int(x[1]))]
        
        # KHÔNG apply Gaussian filter ở đây
        # Gaussian filter sẽ được apply trong evaluate.py sau khi fuse,
        # trước khi tính image score và metrics
        # Điều này đảm bảo thứ tự đúng: fuse → Gaussian → score/metrics
        
        return fused, maps_list
    
    def compute_image_score(self, anomaly_map: torch.Tensor) -> torch.Tensor:
        """
        Compute image-level anomaly score từ anomaly map.
        
        Args:
            anomaly_map: Anomaly map [B, H, W]
        
        Returns:
            Image scores [B]
        """
        if self.image_score_method == "max":
            return anomaly_map.amax(dim=[1, 2])
        elif self.image_score_method == "topk_mean":
            B, H, W = anomaly_map.shape
            flat_map = anomaly_map.view(B, -1)
            topk_values, _ = torch.topk(flat_map, k=min(self.topk, H * W), dim=1)
            return topk_values.mean(dim=1)
        else:
            raise ValueError(f"Unknown image_score_method: {self.image_score_method}")
    
    def forward(self, x: torch.Tensor, mode: str = "train") -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input images [B, 3, H, W]
            mode: "train" hoặc "eval"/"inference"
        
        Returns:
            - Train mode: Dict với losses
            - Eval mode: Dict với anomaly_map, image_scores, layer_maps
        """
        teacher_feats, encoder_feats, decoder_feats = self.forward_features(x)
        
        if mode == "train":
            losses = self.compute_loss(teacher_feats, encoder_feats, decoder_feats)
            return losses
        else:
            # Eval/Inference mode
            anomaly_map, layer_maps = self.compute_anomaly_map(teacher_feats, decoder_feats)
            image_scores = self.compute_image_score(anomaly_map)
            
            return {
                "anomaly_map": anomaly_map,
                "image_scores": image_scores,
                "layer_maps": layer_maps,
            }
