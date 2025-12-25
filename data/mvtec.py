"""
Dataset và helper cho MVTec AD (đa category).
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from src.config.mvtec_defaults import MVTTEC_CATEGORIES
from src.data.imagenet_normalize import get_imagenet_normalize


def build_transforms(img_size: int = 256, is_train: bool = False):
    """Transforms cơ bản; dễ mở rộng augment khi cần."""
    normalize = get_imagenet_normalize()
    if is_train:
        return T.Compose(
            [
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                normalize,
            ]
        )
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            normalize,
        ]
    )


class MVTecADDataset(Dataset):
    """
    Dataset đa category cho MVTec AD.

    split='train': chỉ train/good
    split='test' : toàn bộ test/**, label 0=good, 1=defect, mask nếu load_mask=True
    """

    def __init__(
        self,
        root: str,
        category: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        load_mask: bool = False,
        img_size: int = 256,
    ):
        assert category in MVTTEC_CATEGORIES, f"Unknown category {category}"
        assert split in {"train", "test"}
        self.root = root
        self.category = category
        self.split = split
        self.transform = transform
        self.load_mask = load_mask
        self.img_size = img_size

        self.images: List[str] = []
        self.labels: List[int] = []
        self.masks: List[Optional[str]] = []

        self._load_data()

    def _load_data(self):
        cat_root = os.path.join(self.root, self.category)
        if not os.path.exists(cat_root):
            raise FileNotFoundError(
                f"Category directory not found: {cat_root}\n"
                f"Please check that dataset_root='{self.root}' and category='{self.category}' are correct."
            )
        
        if self.split == "train":
            good_dir = os.path.join(cat_root, "train", "good")
            if not os.path.isdir(good_dir):
                raise FileNotFoundError(
                    f"Train directory not found: {good_dir}\n"
                    f"Expected structure: {cat_root}/train/good/"
                )
            for name in sorted(os.listdir(good_dir)):
                if name.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.images.append(os.path.join(good_dir, name))
                    self.labels.append(0)
                    self.masks.append(None)
        else:
            test_dir = os.path.join(cat_root, "test")
            gt_dir = os.path.join(cat_root, "ground_truth")
            if not os.path.isdir(test_dir):
                raise FileNotFoundError(
                    f"Test directory not found: {test_dir}\n"
                    f"Expected structure: {cat_root}/test/"
                )
            for defect_type in sorted(os.listdir(test_dir)):
                defect_path = os.path.join(test_dir, defect_type)
                if not os.path.isdir(defect_path):
                    continue
                is_anomaly = defect_type != "good"
                for name in sorted(os.listdir(defect_path)):
                    if not name.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue
                    img_path = os.path.join(defect_path, name)
                    self.images.append(img_path)
                    self.labels.append(1 if is_anomaly else 0)
                    if self.load_mask and is_anomaly:
                        mask_name = name.replace(".png", "_mask.png")
                        mask_path = os.path.join(gt_dir, defect_type, mask_name)
                        self.masks.append(mask_path if os.path.exists(mask_path) else None)
                    else:
                        self.masks.append(None)

    def __len__(self):
        return len(self.images)

    def _load_mask(self, mask_path: Optional[str]) -> torch.Tensor:
        if mask_path is None:
            return torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)
        mask = Image.open(mask_path).convert("L")
        mask_transform = T.Compose(
            [T.Resize((self.img_size, self.img_size)), T.ToTensor()]
        )
        mask = mask_transform(mask)
        mask = (mask > 0.5).float()
        return mask

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        label = self.labels[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.split == "train":
            return img, img_path

        mask = self._load_mask(self.masks[idx]) if self.load_mask else None
        return img, label, mask, img_path


def build_dataloaders(
    root: str,
    category: str,
    img_size: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Tạo train/test dataloader cho một category."""
    train_tf = build_transforms(img_size, is_train=True)
    test_tf = build_transforms(img_size, is_train=False)

    train_ds = MVTecADDataset(
        root=root, category=category, split="train", transform=train_tf, load_mask=False, img_size=img_size
    )
    test_ds = MVTecADDataset(
        root=root, category=category, split="test", transform=test_tf, load_mask=True, img_size=img_size
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader

