"""
Evaluate một category: image-level AUROC, pixel-level AUROC, PRO metric, ROC curves.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve, auc
from scipy.ndimage import label, zoom
from tqdm import tqdm

from src.visualization.heatmap import overlay_heatmap, apply_gaussian_filter
from src.visualization.roc_plots import plot_roc_curve
from src.data.imagenet_normalize import denormalize_tensor


def _compute_image_auroc(scores: List[float], labels: List[int]) -> float:
    labels_arr = np.array(labels)
    scores_arr = np.array(scores)
    if len(np.unique(labels_arr)) < 2:
        return 0.5
    return float(roc_auc_score(labels_arr, scores_arr))


def _compute_pixel_auroc(anomaly_maps: List[np.ndarray], masks: List[np.ndarray]) -> float:
    preds = np.concatenate([am.flatten() for am in anomaly_maps])
    gts = np.concatenate([m.flatten() for m in masks])
    gts = (gts > 0.5).astype(np.int32)
    if len(np.unique(gts)) < 2:
        return 0.5
    return float(roc_auc_score(gts, preds))


def _compute_pro_score(
    anomaly_maps: List[np.ndarray], 
    masks: List[np.ndarray], 
    num_thresholds: int = 100
) -> Tuple[float, float]:
    """
    Compute PRO (Per-Region Overlap) và AUPRO (Area Under PRO curve).
    
    KHÔNG normalize per-image min-max trong quá trình tính PRO/AUPRO.
    Tính AUPRO trong miền FPR ≤ 0.3.
    
    Args:
        anomaly_maps: List of anomaly maps (HxW) - KHÔNG normalize
        masks: List of ground truth masks (HxW)
        num_thresholds: Number of thresholds để scan
    
    Returns:
        Tuple (PRO score, AUPRO score)
    """
    # Chỉ tính trên các ảnh có anomaly (mask > 0)
    anomaly_indices = [i for i, mask in enumerate(masks) if mask.sum() > 0]
    if len(anomaly_indices) == 0:
        return 0.0, 0.0
    
    # Lấy tất cả scores từ anomaly maps (KHÔNG normalize)
    all_scores = np.concatenate([am.flatten() for am in anomaly_maps])
    if len(all_scores) == 0 or all_scores.max() <= all_scores.min():
        return 0.0, 0.0
    
    # Tạo thresholds từ min đến max
    thresholds = np.linspace(all_scores.min(), all_scores.max(), num_thresholds)
    
    pro_scores = []
    fpr_values = []
    
    # Tính FPR và PRO cho mỗi threshold
    for threshold in thresholds:
        overlaps = []
        total_anomaly_pixels = 0
        total_normal_pixels = 0
        false_positives = 0
        
        for idx in range(len(anomaly_maps)):
            pred_map = anomaly_maps[idx]
            gt_mask = masks[idx]
            
            # Đảm bảo cùng shape
            if pred_map.shape != gt_mask.shape:
                zoom_factors = [pred_map.shape[0] / gt_mask.shape[0], 
                               pred_map.shape[1] / gt_mask.shape[1]]
                gt_mask = zoom(gt_mask, zoom_factors, order=0)  # order=0: nearest neighbor
            
            # Binary prediction tại threshold này
            pred_binary = (pred_map >= threshold).astype(np.uint8)
            gt_binary = (gt_mask > 0.5).astype(np.uint8)
            
            # Tính FPR (chỉ trên normal images)
            if idx not in anomaly_indices:  # Normal image
                normal_pixels = (gt_binary == 0).sum()
                fp = np.logical_and(pred_binary == 1, gt_binary == 0).sum()
                total_normal_pixels += normal_pixels
                false_positives += fp
            
            # Tính PRO (chỉ trên anomaly images)
            if idx in anomaly_indices:
                # Tìm connected components trong ground truth
                labeled_gt, num_regions = label(gt_binary)
                
                if num_regions == 0:
                    continue
                
                # Tính overlap cho mỗi region
                for region_id in range(1, num_regions + 1):
                    gt_region = (labeled_gt == region_id).astype(np.uint8)
                    
                    # PRO = intersection / |G_i| (ground truth region area)
                    # Không phải IoU (intersection / union)
                    intersection = np.logical_and(gt_region, pred_binary).sum()
                    gt_region_area = gt_region.sum()  # Diện tích của ground truth region
                    
                    if gt_region_area > 0:
                        overlap = intersection / gt_region_area  # Công thức PRO đúng
                        overlaps.append(overlap)
        
        # Compute FPR
        if total_normal_pixels > 0:
            fpr = false_positives / total_normal_pixels
        else:
            fpr = 0.0
        
        # Compute PRO (average overlap)
        pro = np.mean(overlaps) if len(overlaps) > 0 else 0.0
        
        pro_scores.append(pro)
        fpr_values.append(fpr)
    
    # PRO score: average PRO across all thresholds
    pro_score = float(np.mean(pro_scores)) if len(pro_scores) > 0 else 0.0
    
    # AUPRO: Area Under PRO curve trong miền FPR ≤ 0.3
    fpr_arr = np.array(fpr_values)
    pro_arr = np.array(pro_scores)
    
    # Filter: chỉ lấy các điểm có FPR ≤ 0.3
    valid_mask = fpr_arr <= 0.3
    if valid_mask.sum() == 0:
        aupro = 0.0
    else:
        fpr_valid = fpr_arr[valid_mask]
        pro_valid = pro_arr[valid_mask]
        
        # Sort theo FPR
        sort_idx = np.argsort(fpr_valid)
        fpr_sorted = fpr_valid[sort_idx]
        pro_sorted = pro_valid[sort_idx]
        
        # Tính AUC bằng trapezoidal rule
        if len(fpr_sorted) > 1:
            aupro = np.trapz(pro_sorted, fpr_sorted)
        else:
            aupro = 0.0
    
    return pro_score, aupro


def compute_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Compute ROC curve (FPR, TPR, thresholds) và AUC.
    
    Args:
        labels: Binary labels (0 = normal, 1 = anomaly)
        scores: Anomaly scores (higher = more anomalous)
    
    Returns:
        fpr, tpr, thresholds, roc_auc
    """
    if len(np.unique(labels)) < 2:
        # Return dummy curve if only one class
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.5
    
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, thresholds, roc_auc


def evaluate_category(
    cfg: Dict[str, Any],
    model: torch.nn.Module,
    test_loader,
    device,
    save_visuals: bool = False,
    vis_dir: Optional[str] = None,
    output_dir: Optional[Path] = None,
    save_roc: bool = True,
    apply_gaussian: bool = False,
    gaussian_sigma: float = 4.0,
) -> Dict[str, float]:
    """
    Evaluate category và compute metrics: image-level AUROC, pixel-level AUROC, PRO.
    
    Args:
        cfg: Config dict
        model: KD model
        test_loader: Test dataloader
        device: Device
        save_visuals: Save visualization samples
        vis_dir: Directory for visualizations (deprecated, use output_dir)
        output_dir: Category output directory (for saving ROC curve)
        save_roc: Save ROC curve plot và NPZ file
        apply_gaussian: Áp dụng Gaussian filter cho anomaly maps
        gaussian_sigma: Standard deviation của Gaussian filter
    
    Returns:
        Dict với metrics và ROC curve data
    """
    model.eval()
    image_scores: List[float] = []
    labels: List[int] = []
    pix_maps: List[np.ndarray] = []
    pix_masks: List[np.ndarray] = []

    if vis_dir is None:
        vis_dir = str(output_dir / "visuals") if output_dir else "outputs/visuals"
    os.makedirs(vis_dir, exist_ok=True)

    with torch.no_grad():
        for images, batch_labels, batch_masks, paths in tqdm(test_loader, desc=f"Eval {cfg['category']}"):
            images = images.to(device)
            outputs = model(images, mode="eval")
            anomaly_map_raw = outputs["anomaly_map"]  # Fused map chưa apply Gaussian
            
            # Luồng đúng: Fuse → Gaussian → Score → Metrics
            # Step 1: Apply Gaussian filter SAU khi fuse, TRƯỚC khi tính score và metrics
            if apply_gaussian:
                # Convert to numpy để apply Gaussian filter
                anomaly_map_np = anomaly_map_raw.detach().cpu().numpy()
                # Apply Gaussian filter cho từng sample trong batch
                anomaly_map_smooth = np.stack([
                    apply_gaussian_filter(anomaly_map_np[i], sigma=gaussian_sigma)
                    for i in range(anomaly_map_np.shape[0])
                ])
                anomaly_map = torch.from_numpy(anomaly_map_smooth).to(anomaly_map_raw.device)
            else:
                anomaly_map = anomaly_map_raw
            
            # Step 2: Tính image score SAU khi apply Gaussian
            if apply_gaussian:
                # Recompute image scores từ smoothed map
                if model.image_score_method == "max":
                    scores = anomaly_map.amax(dim=[1, 2])
                elif model.image_score_method == "topk_mean":
                    B, H, W = anomaly_map.shape
                    flat_map = anomaly_map.view(B, -1)
                    topk_values, _ = torch.topk(flat_map, k=min(model.topk, H * W), dim=1)
                    scores = topk_values.mean(dim=1)
                else:
                    scores = anomaly_map.amax(dim=[1, 2])
            else:
                # Dùng scores từ model (đã tính từ raw map)
                scores = outputs["image_scores"]
            
            scores_np = scores.detach().cpu().numpy()
            labels.extend(batch_labels.tolist())
            image_scores.extend(scores_np.tolist())

            # Step 3: Dùng smoothed map cho metrics (Pixel AUROC, PRO, AUPRO)
            anomaly_map_np = anomaly_map.cpu().numpy()
            for i in range(len(batch_labels)):
                # Lấy anomaly map đã được smooth (nếu apply_gaussian=True)
                anomaly_map_sample = anomaly_map_np[i]
                
                # Đảm bảo anomaly map là 2D (H, W)
                if len(anomaly_map_sample.shape) > 2:
                    anomaly_map_sample = anomaly_map_sample.squeeze()
                if len(anomaly_map_sample.shape) != 2:
                    raise ValueError(f"Anomaly map shape should be (H, W), got {anomaly_map_sample.shape}")
                
                # Anomaly map ở đây đã được:
                # 1. Tính từ các layer (M_l2, M_l3, M_l4)
                # 2. Upsample về input size
                # 3. Fuse (mean)
                # 4. Apply Gaussian filter (nếu apply_gaussian=True)
                # Sẵn sàng để tính metrics (Pixel AUROC, PRO, AUPRO)
                pix_maps.append(anomaly_map_sample)
                
                if batch_masks[i] is not None:
                    mask = batch_masks[i]
                    if isinstance(mask, torch.Tensor):
                        mask = mask.numpy()
                    mask = mask.squeeze()
                    
                    # Đảm bảo mask là 2D và cùng size với anomaly_map
                    if len(mask.shape) > 2:
                        mask = mask.squeeze()
                    if len(mask.shape) != 2:
                        raise ValueError(f"Mask shape should be (H, W), got {mask.shape}")
                    
                    # Resize mask nếu cần để khớp với anomaly_map_sample
                    if mask.shape != anomaly_map_sample.shape:
                        from scipy.ndimage import zoom
                        zoom_factors = [anomaly_map_sample.shape[0] / mask.shape[0], 
                                       anomaly_map_sample.shape[1] / mask.shape[1]]
                        mask = zoom(mask, zoom_factors, order=0)  # order=0: nearest neighbor
                    
                    pix_masks.append(mask)
                else:
                    pix_masks.append(np.zeros_like(anomaly_map_sample))

                if save_visuals and i < cfg.get("num_samples_viz", 4):
                    # Lưu heatmap overlay
                    img_np = images[i].detach().cpu()
                    # Denormalize theo ImageNet standard
                    img_np = denormalize_tensor(img_np)
                    img_np = (img_np.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    # Visualization: không cần apply Gaussian nữa vì đã apply ở trên
                    overlay = overlay_heatmap(
                        img_np, 
                        anomaly_map_sample, 
                        apply_gaussian=False  # Đã apply Gaussian ở bước trên (sau fuse)
                    )
                    fname = os.path.join(vis_dir, f"{cfg['category']}_{os.path.basename(paths[i])}")
                    overlay.save(fname)
                    
                    # Sanity check: lưu mask overlay để kiểm tra alignment
                    if batch_masks[i] is not None and len(pix_masks) > 0:
                        mask_overlay = overlay_heatmap(
                            img_np,
                            pix_masks[-1],
                            apply_gaussian=False,
                        )
                        mask_fname = os.path.join(vis_dir, f"{cfg['category']}_mask_{os.path.basename(paths[i])}")
                        mask_overlay.save(mask_fname)

    # Debug: Kiểm tra size và normalization
    if len(pix_maps) > 0 and len(pix_masks) > 0:
        # Kiểm tra size mismatch
        size_mismatches = []
        for i, (am, mask) in enumerate(zip(pix_maps[:5], pix_masks[:5])):  # Check first 5
            if am.shape != mask.shape:
                size_mismatches.append(f"Sample {i}: am={am.shape}, mask={mask.shape}")
        
        if size_mismatches:
            print(f"[WARNING] Size mismatches found: {size_mismatches}")
        
        # Kiểm tra value ranges
        am_sample = pix_maps[0]
        mask_sample = pix_masks[0] if len(pix_masks) > 0 else None
        print(f"[Debug] Anomaly map shape: {am_sample.shape}, range: [{am_sample.min():.4f}, {am_sample.max():.4f}]")
        if mask_sample is not None:
            print(f"[Debug] Mask shape: {mask_sample.shape}, range: [{mask_sample.min():.4f}, {mask_sample.max():.4f}], "
                  f"anomaly pixels: {(mask_sample > 0.5).sum()}/{mask_sample.size}")
    
    # Compute metrics
    image_auc = _compute_image_auroc(image_scores, labels)
    pixel_auc = _compute_pixel_auroc(pix_maps, pix_masks) if len(pix_maps) > 0 else 0.0
    pro_score, aupro_score = _compute_pro_score(pix_maps, pix_masks) if len(pix_maps) > 0 else (0.0, 0.0)
    
    # Compute ROC curve
    labels_arr = np.array(labels)
    scores_arr = np.array(image_scores)
    fpr, tpr, thresholds, roc_auc = compute_roc_curve(labels_arr, scores_arr)
    
    print(f"[Eval {cfg['category']}] Image AUROC: {image_auc:.4f} | Pixel AUROC: {pixel_auc:.4f} | PRO: {pro_score:.4f} | AUPRO: {aupro_score:.4f}")
    
    # Sanity check: score inversion

    
    result = {
        "image_auroc": image_auc,
        "pixel_auroc": pixel_auc,
        "pro_score": pro_score,
        "aupro_score": aupro_score,
        "roc_fpr": fpr,
        "roc_tpr": tpr,
        "roc_thresholds": thresholds,
        "roc_auc": roc_auc,
    }
    
    # Save ROC curve plot và NPZ
    if save_roc and output_dir is not None:
        plots_dir = output_dir / "plots"
        logs_dir = output_dir / "logs"
        plots_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Save plot
        plot_path = plots_dir / "roc_curve_best.png"
        plot_roc_curve(fpr, tpr, roc_auc, plot_path, title=f"ROC Curve - {cfg['category']}")
        
        # Save NPZ
        npz_path = logs_dir / "roc_curve_best.npz"
        np.savez(
            npz_path,
            fpr=fpr,
            tpr=tpr,
            thresholds=thresholds,
            auc=roc_auc,
        )
        print(f"✓ Saved ROC curve -> {plot_path} and {npz_path}")
    
    return result

