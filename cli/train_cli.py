"""
CLI: train một category hoặc toàn bộ 15 category.
"""

from __future__ import annotations

import argparse
import os

from src.config.mvtec_defaults import MVTTEC_CATEGORIES, load_config, clone_config
from src.training.train_one_category import train_one_category


def parse_args():
    p = argparse.ArgumentParser(description="Train KD model on MVTec AD")
    p.add_argument("--dataset_root", type=str, default=None)
    p.add_argument("--category", type=str, default="bottle", help='"all" hoặc tên category')
    p.add_argument("--config_path", type=str, default=None, help="YAML config tùy chọn")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output_root", type=str, default=None, help="Root directory for outputs/<category>/")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config_path)
    # override nhanh
    if args.dataset_root:
        cfg["dataset_root"] = args.dataset_root
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.img_size:
        cfg["img_size"] = args.img_size
    if args.lr:
        cfg["learning_rate"] = args.lr
    if args.device:
        cfg["device"] = args.device
    if args.output_root:
        cfg["output_root"] = args.output_root

    if args.category != "all":
        cfg["category"] = args.category
        train_one_category(cfg)
        return

    # train toàn bộ category
    for cat in MVTTEC_CATEGORIES:
        cat_cfg = clone_config(cfg)
        cat_cfg["category"] = cat
        print(f"\n===== Training category: {cat} =====")
        train_one_category(cat_cfg)


if __name__ == "__main__":
    main()

