"""
CLI: evaluate một category hoặc tất cả category đã train.
"""

from __future__ import annotations

import argparse
import os
import torch

from src.config.mvtec_defaults import MVTTEC_CATEGORIES, load_config, clone_config
from src.data.mvtec import build_dataloaders
from src.models.kd_model import TeacherStudentKDModel
from src.training.evaluate import evaluate_category
from src.training.utils import load_checkpoint
from src.training.output_manager import get_category_output_dir


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate KD model on MVTec AD")
    p.add_argument("--dataset_root", type=str, default=None)
    p.add_argument("--category", type=str, default="bottle", help='"all" hoặc tên category')
    p.add_argument("--config_path", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None, help="đường dẫn checkpoint .pth")
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output_root", type=str, default=None, help="Root directory for outputs/<category>/")
    return p.parse_args()


def eval_one(cfg, ckpt_path, output_dir=None):
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    _, test_loader = build_dataloaders(
        root=cfg["dataset_root"],
        category=cfg["category"],
        img_size=cfg.get("img_size", 256),
        batch_size=cfg.get("batch_size", 8),
        num_workers=cfg.get("num_workers", 4),
        pin_memory=cfg.get("pin_memory", True),
    )
    model = TeacherStudentKDModel(
        teacher_name=cfg.get("teacher_name", "resnet50"),
        student_name=cfg.get("student_name", "resnet50"),
        img_size=cfg.get("img_size", 256),
        pretrained_teacher=cfg.get("pretrained_teacher", True),
        pretrained_student=cfg.get("pretrained_student", False),
        extract_layers=cfg.get("extract_layers", ["l2", "l3", "l4"]),
        lambda_l2=cfg.get("lambda_l2", 1.0),
        beta_encoder=cfg.get("beta_encoder", 0.0),
        layer_weights=cfg.get("layer_weights", None),
        image_score_method=cfg.get("image_score_method", "max"),
        topk=cfg.get("topk", 10),
        apply_gaussian=cfg.get("apply_gaussian", False),
        gaussian_sigma=cfg.get("gaussian_sigma", 4.0),
    ).to(device)
    if ckpt_path:
        load_checkpoint(model, ckpt_path, device=device)
    evaluate_category(
        cfg=cfg,
        model=model,
        test_loader=test_loader,
        device=device,
        save_visuals=True,
        output_dir=output_dir,
        save_roc=True,
        apply_gaussian=cfg.get("apply_gaussian", False),
        gaussian_sigma=cfg.get("gaussian_sigma", 4.0),
    )


def main():
    args = parse_args()
    cfg = load_config(args.config_path)
    if args.dataset_root:
        cfg["dataset_root"] = args.dataset_root
    if args.img_size:
        cfg["img_size"] = args.img_size
    if args.device:
        cfg["device"] = args.device
    if args.output_root:
        cfg["output_root"] = args.output_root

    output_root = cfg.get("output_root", "outputs")

    if args.category != "all":
        cfg["category"] = args.category
        output_dir = get_category_output_dir(output_root, cfg["category"])
        ckpt = args.checkpoint or str(output_dir / "checkpoints" / "best.pth")
        eval_one(cfg, ckpt, output_dir)
        return

    # eval all
    for cat in MVTTEC_CATEGORIES:
        cat_cfg = clone_config(cfg)
        cat_cfg["category"] = cat
        output_dir = get_category_output_dir(output_root, cat)
        ckpt = args.checkpoint or str(output_dir / "checkpoints" / "best.pth")
        print(f"\n===== Evaluate category: {cat} =====")
        eval_one(cat_cfg, ckpt, output_dir)


if __name__ == "__main__":
    main()

