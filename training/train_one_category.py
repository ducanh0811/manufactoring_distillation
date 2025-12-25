"""
Huấn luyện một category MVTec AD cho KD model.
"""

from __future__ import annotations

import os
from typing import Dict, Any
from tqdm import tqdm
import torch

from src.config.mvtec_defaults import MVTTEC_CATEGORIES
from src.data.mvtec import build_dataloaders
from src.models.kd_model import TeacherStudentKDModel
from src.training.utils import set_seed, build_optimizer, save_checkpoint
from src.training.evaluate import evaluate_category
from src.training.output_manager import setup_category_dirs
from src.training.history import TrainingHistory
from src.visualization.train_plots import plot_loss_curve, plot_auroc_curve


def train_one_category(cfg: Dict[str, Any]):
    assert cfg["category"] in MVTTEC_CATEGORIES, f"Category {cfg['category']} không hợp lệ"
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    set_seed(cfg.get("seed", 42))

    # Setup output directories
    output_root = cfg.get("output_root", "outputs")
    dirs = setup_category_dirs(output_root, cfg["category"])
    
    # Initialize training history
    history = TrainingHistory(dirs["logs"] / "train_log.csv")

    train_loader, test_loader = build_dataloaders(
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

    # Optimizer: chỉ train student encoder và decoder
    trainable_params = []
    encoder_params = [p for p in model.student_encoder.parameters() if p.requires_grad]
    decoder_params = [p for p in model.student_decoder.parameters() if p.requires_grad]
    
    trainable_params.extend(encoder_params)
    trainable_params.extend(decoder_params)
    
    # Debug: kiểm tra số parameters
    num_encoder_params = len(encoder_params)
    num_decoder_params = len(decoder_params)
    print(f"[Debug] Trainable params: Encoder={num_encoder_params}, Decoder={num_decoder_params}, Total={len(trainable_params)}")
    
    optimizer = build_optimizer(
        trainable_params,
        cfg,
    )

    best_metric = -1.0
    best_path = dirs["checkpoints"] / "best.pth"
    last_path = dirs["checkpoints"] / "last.pth"

    for epoch in range(1, cfg.get("epochs", 50) + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Train {cfg['category']} Epoch {epoch}")
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(device)
            losses = model(images, mode="train")
            loss = losses["total"]
            
            optimizer.zero_grad()
            loss.backward()
            
            # Debug: kiểm tra gradient của encoder (chỉ ở epoch đầu, batch đầu)
            if epoch == 1 and batch_idx == 0:
                encoder_grad_norm = 0.0
                encoder_params_with_grad = 0
                for p in model.student_encoder.parameters():
                    if p.grad is not None:
                        encoder_grad_norm += p.grad.norm().item()
                        encoder_params_with_grad += 1
                total_encoder_params = sum(1 for p in model.student_encoder.parameters())
                print(f"[Debug Epoch {epoch} Batch {batch_idx}] Encoder gradient norm: {encoder_grad_norm:.6f}, "
                      f"Params with grad: {encoder_params_with_grad}/{total_encoder_params}")
                
                decoder_grad_norm = 0.0
                decoder_params_with_grad = 0
                for p in model.student_decoder.parameters():
                    if p.grad is not None:
                        decoder_grad_norm += p.grad.norm().item()
                        decoder_params_with_grad += 1
                total_decoder_params = sum(1 for p in model.student_decoder.parameters())
                print(f"[Debug Epoch {epoch} Batch {batch_idx}] Decoder gradient norm: {decoder_grad_norm:.6f}, "
                      f"Params with grad: {decoder_params_with_grad}/{total_decoder_params}")
            
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                distill=f"{losses['distill'].item():.4f}",
                encoder=f"{losses['encoder'].item():.4f}" if losses.get('encoder', None) is not None else "0.0"
            )

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"[Epoch {epoch}] train loss: {avg_loss:.4f}")

        val_auroc = None
        if epoch % cfg.get("val_interval", 1) == 0:
            metrics = evaluate_category(
                cfg=cfg,
                model=model,
                test_loader=test_loader,
                device=device,
                save_visuals=False,
                output_dir=dirs["root"],
                apply_gaussian=cfg.get("apply_gaussian", False),
                gaussian_sigma=cfg.get("gaussian_sigma", 4.0),
            )
            val_auroc = metrics.get("image_auroc", 0.0)
            if val_auroc > best_metric:
                best_metric = val_auroc
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "metrics": metrics,
                        "config": cfg,
                    },
                    best_path,
                )
                print(f"✓ Saved new best checkpoint ({val_auroc:.4f}) -> {best_path}")
        
        # Log history
        history.append(epoch, avg_loss, val_auroc)
        
        # Save last checkpoint
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": {"image_auroc": val_auroc} if val_auroc is not None else {},
                "config": cfg,
            },
            last_path,
        )
        
        # Update plots periodically
        if epoch % cfg.get("plot_interval", 5) == 0 or epoch == cfg.get("epochs", 50):
            plot_loss_curve(history.get_dict(), dirs["plots"] / "loss_curve.png")
            if val_auroc is not None:
                plot_auroc_curve(history.get_dict(), dirs["plots"] / "auroc_curve.png")

    print(f"Done. Best image AUROC: {best_metric:.4f} at {best_path}")
    
    # Final plots
    plot_loss_curve(history.get_dict(), dirs["plots"] / "loss_curve.png")
    if any(a is not None for a in history.history["val_auroc_image"]):
        plot_auroc_curve(history.get_dict(), dirs["plots"] / "auroc_curve.png")

