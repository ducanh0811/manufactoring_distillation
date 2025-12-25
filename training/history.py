"""
Quản lý training history và CSV logging.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime


class TrainingHistory:
    """
    Lưu trữ và ghi log training metrics theo epoch.
    """
    
    def __init__(self, log_file: Path):
        """
        Args:
            log_file: Đường dẫn đến CSV file để ghi log
        """
        self.log_file = log_file
        self.history: Dict[str, List[Any]] = {
            "epoch": [],
            "train_loss": [],
            "val_auroc_image": [],
            "timestamp": [],
        }
        self._init_csv()
    
    def _init_csv(self):
        """Tạo CSV file với header nếu chưa tồn tại."""
        if not self.log_file.exists():
            with open(self.log_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_auroc_image", "timestamp"])
    
    def append(
        self,
        epoch: int,
        train_loss: float,
        val_auroc_image: Optional[float] = None,
    ):
        """
        Thêm một epoch vào history và ghi vào CSV.
        
        Args:
            epoch: Số epoch
            train_loss: Training loss trung bình
            val_auroc_image: Image-level AUROC (None nếu chưa evaluate)
        """
        timestamp = datetime.now().isoformat()
        
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(train_loss)
        self.history["val_auroc_image"].append(val_auroc_image)
        self.history["timestamp"].append(timestamp)
        
        # Ghi vào CSV (append mode)
        with open(self.log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{val_auroc_image:.6f}" if val_auroc_image is not None else "",
                timestamp,
            ])
    
    def get_dict(self) -> Dict[str, List[Any]]:
        """Trả về history dưới dạng dict."""
        return self.history.copy()










