"""
Student Decoder: Mirror decoder architecture để decode features từ encoder.
Nhận input từ encoder stage sâu nhất (l4) và upsample để tạo features ở các scale tương ứng.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class MirrorDecoder(nn.Module):
    """
    Mirror decoder: nhận feature từ encoder stage sâu nhất (l4),
    upsample từng bước để tạo features ở các scale tương ứng l3, l2, l1 (và/hoặc l4).
    
    Architecture:
    - Input: encoder feature từ l4 (stride 32)
    - Decode l4 -> l3: ConvTranspose + Conv
    - Decode l3 -> l2: ConvTranspose + Conv
    - Decode l2 -> l1: ConvTranspose + Conv (optional)
    """
    
    def __init__(
        self,
        encoder_dims: Dict[str, int],
        decoder_dims: Optional[Dict[str, int]] = None,
        extract_layers: Optional[List[str]] = None,
    ):
        """
        Args:
            encoder_dims: Dict với channel dimensions từ encoder {"l1": 256, "l2": 512, "l3": 1024, "l4": 2048}
            decoder_dims: Dict với target channel dimensions cho decoder output (mặc định = encoder_dims)
            extract_layers: List các layer cần decode (mặc định: ["l2", "l3", "l4"])
        """
        super().__init__()
        
        if extract_layers is None:
            extract_layers = ["l2", "l3", "l4"]
        self.extract_layers = sorted(extract_layers, key=lambda x: int(x[1]))  # Sort: l1 < l2 < l3 < l4
        
        if decoder_dims is None:
            decoder_dims = encoder_dims
        
        # Đảm bảo có l4 trong encoder_dims
        if "l4" not in encoder_dims:
            raise ValueError("Encoder must have l4 feature (deepest stage). encoder_dims must contain 'l4' key.")
        
        # Build decoder blocks từ l4 về các layer trước
        self.decoder_blocks = nn.ModuleDict()
        
        # L4 output (nếu cần, có thể thêm conv để match dimensions)
        if "l4" in self.extract_layers:
            l4_dim = encoder_dims["l4"]
            target_l4_dim = decoder_dims.get("l4", l4_dim)
            if l4_dim != target_l4_dim:
                self.decoder_blocks["l4_proj"] = nn.Conv2d(l4_dim, target_l4_dim, kernel_size=1, bias=False)
            else:
                self.decoder_blocks["l4_proj"] = nn.Identity()
        
        # L4 -> L3
        if "l3" in self.extract_layers:
            in_dim = encoder_dims["l4"]
            out_dim = decoder_dims.get("l3", encoder_dims.get("l3", 1024))
            self.decoder_blocks["l4_to_l3"] = self._make_decoder_block(in_dim, out_dim, scale_factor=2)
        
        # L3 -> L2 (hoặc L4 -> L2 nếu không có l3)
        if "l2" in self.extract_layers:
            # Input dim: nếu có l3 thì dùng output của l3, nếu không thì dùng l4
            if "l3" in self.extract_layers:
                in_dim = decoder_dims.get("l3", encoder_dims.get("l3", 1024))
                block_name = "l3_to_l2"
            else:
                in_dim = encoder_dims["l4"]
                block_name = "l4_to_l2"
            out_dim = decoder_dims.get("l2", encoder_dims.get("l2", 512))
            self.decoder_blocks[block_name] = self._make_decoder_block(in_dim, out_dim, scale_factor=2)
        
        # L2 -> L1 (hoặc từ l3/l4 nếu không có l2)
        if "l1" in self.extract_layers:
            # Input dim: ưu tiên l2, nếu không có thì l3, nếu không thì l4
            if "l2" in self.extract_layers:
                in_dim = decoder_dims.get("l2", encoder_dims.get("l2", 512))
                block_name = "l2_to_l1"
            elif "l3" in self.extract_layers:
                in_dim = decoder_dims.get("l3", encoder_dims.get("l3", 1024))
                block_name = "l3_to_l1"
            else:
                in_dim = encoder_dims["l4"]
                block_name = "l4_to_l1"
            out_dim = decoder_dims.get("l1", encoder_dims.get("l1", 256))
            self.decoder_blocks[block_name] = self._make_decoder_block(in_dim, out_dim, scale_factor=2)
    
    def _make_decoder_block(self, in_dim: int, out_dim: int, scale_factor: int = 2) -> nn.Module:
        """
        Tạo decoder block: ConvTranspose2d để upsample + Conv2d để refine.
        
        Args:
            in_dim: Input channels
            out_dim: Output channels
            scale_factor: Upsampling factor (2 = double size)
        
        Returns:
            Sequential module
        """
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_dim, 
                out_dim, 
                kernel_size=4, 
                stride=2, 
                padding=1, 
                bias=False
            ),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, encoder_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass: decode từ encoder features.
        
        Args:
            encoder_features: Dict features từ encoder, phải có "l4"
        
        Returns:
            Dict với decoded features {"l1": g1, "l2": g2, "l3": g3, "l4": g4}
        """
        if "l4" not in encoder_features:
            raise ValueError("Encoder features must contain 'l4'")
        
        decoded = {}
        x = encoder_features["l4"]
        
        # L4 output (project nếu cần)
        if "l4" in self.extract_layers:
            if "l4_proj" not in self.decoder_blocks:
                raise RuntimeError("Decoder block 'l4_proj' not initialized")
            decoded["l4"] = self.decoder_blocks["l4_proj"](x)
        
        # Decode l4 -> l3
        if "l3" in self.extract_layers:
            if "l4_to_l3" not in self.decoder_blocks:
                raise RuntimeError("Decoder block 'l4_to_l3' not initialized")
            x = self.decoder_blocks["l4_to_l3"](x)
            decoded["l3"] = x
        
        # Decode l3 -> l2 (hoặc l4 -> l2 nếu không có l3)
        if "l2" in self.extract_layers:
            if "l3" in self.extract_layers:
                if "l3_to_l2" not in self.decoder_blocks:
                    raise RuntimeError("Decoder block 'l3_to_l2' not initialized")
                x = self.decoder_blocks["l3_to_l2"](x)
            else:
                # Nếu không có l3, decode trực tiếp từ l4
                if "l4_to_l2" not in self.decoder_blocks:
                    raise RuntimeError("Decoder block 'l4_to_l2' not initialized")
                x = self.decoder_blocks["l4_to_l2"](encoder_features["l4"])
            decoded["l2"] = x
        
        # Decode l2 -> l1 (hoặc từ l3/l4 nếu không có l2)
        if "l1" in self.extract_layers:
            if "l2" in self.extract_layers:
                if "l2_to_l1" not in self.decoder_blocks:
                    raise RuntimeError("Decoder block 'l2_to_l1' not initialized")
                x = self.decoder_blocks["l2_to_l1"](x)
            elif "l3" in self.extract_layers:
                if "l3_to_l1" not in self.decoder_blocks:
                    raise RuntimeError("Decoder block 'l3_to_l1' not initialized")
                x = self.decoder_blocks["l3_to_l1"](decoded["l3"])
            else:
                if "l4_to_l1" not in self.decoder_blocks:
                    raise RuntimeError("Decoder block 'l4_to_l1' not initialized")
                x = self.decoder_blocks["l4_to_l1"](encoder_features["l4"])
            decoded["l1"] = x
        
        return decoded

