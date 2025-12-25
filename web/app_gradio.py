"""
Gradio web app cho category selection và inference.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple
import gradio as gr
from PIL import Image

from src.config.mvtec_defaults import MVTTEC_CATEGORIES
from src.web.inference_api import infer_single_image, get_threshold_for_category


def run_inference(
    category: str,
    image: Optional[Image.Image],
    checkpoint_root: str = "outputs",
    threshold: Optional[float] = None,
) -> Tuple[Image.Image, Image.Image, float, str]:
    """
    Chạy inference và trả về kết quả.
    
    Args:
        category: Tên category
        image: PIL Image hoặc None
        checkpoint_root: Root directory cho checkpoints
        threshold: Optional threshold override
    
    Returns:
        (original_image, overlay_image, score, label)
    """
    if image is None:
        return None, None, 0.0, "Please upload an image"
    
    if category not in MVTTEC_CATEGORIES:
        return image, None, 0.0, f"Invalid category: {category}"
    
    try:
        result = infer_single_image(
            category=category,
            image=image,
            checkpoint_root=checkpoint_root,
            threshold=threshold,
        )
        
        return (
            result["original_image"],
            result["overlay_image"],
            result["score"],
            result["predicted_label"],
        )
    except FileNotFoundError as e:
        return image, None, 0.0, f"Error: {str(e)}. Please train the model for this category first."
    except Exception as e:
        return image, None, 0.0, f"Error: {str(e)}"


def load_roc_curve(category: str, checkpoint_root: str = "outputs") -> Optional[Image.Image]:
    """
    Load ROC curve plot cho một category.
    
    Args:
        category: Tên category
        checkpoint_root: Root directory
    
    Returns:
        PIL Image của ROC curve hoặc None
    """
    roc_path = Path(checkpoint_root) / category / "plots" / "roc_curve_best.png"
    if roc_path.exists():
        return Image.open(roc_path)
    return None


def build_gradio_interface(checkpoint_root: str = "outputs", server_port: int = 7860):
    """
    Build và launch Gradio interface.
    
    Args:
        checkpoint_root: Root directory cho checkpoints
        server_port: Port để chạy server
    """
    with gr.Blocks(title="MVTec AD Anomaly Detection") as demo:
        gr.Markdown("# 🔍 MVTec AD Anomaly Detection")
        gr.Markdown("Select a category, upload an image, and run inference using Knowledge Distillation model.")
        
        with gr.Row():
            category_dropdown = gr.Dropdown(
                choices=MVTTEC_CATEGORIES,
                value=MVTTEC_CATEGORIES[0],
                label="Category",
                info="Select MVTec AD category",
                scale=2,
            )
            
            threshold_slider = gr.Slider(
                minimum=0.0,
                maximum=10.0,
                value=1.5,
                step=0.1,
                label="Anomaly Threshold",
                info="Score >= threshold → anomaly (typical range: 1.5-5.0)",
                scale=2,
            )
            
            infer_button = gr.Button("Run Inference", variant="primary", size="lg", scale=1)
        
        with gr.Row():
            image_input = gr.Image(
                type="pil",
                label="Upload Image",
                sources=["upload"],
            )
            
            original_output = gr.Image(
                label="Original Image",
                type="pil",
            )
            
            overlay_output = gr.Image(
                label="Anomaly Heatmap Overlay",
                type="pil",
            )
        
        with gr.Row():
            score_output = gr.Number(
                label="Anomaly Score",
                precision=4,
            )
            
            label_output = gr.Textbox(
                label="Prediction",
                value="",
            )
        
        gr.Markdown("---")
        gr.Markdown("## 📊 ROC Curve")
        
        with gr.Row():
            roc_image = gr.Image(
                label="ROC Curve",
                type="pil",
            )
            
            load_roc_button = gr.Button("Load ROC Curve", variant="secondary")
        
        # Event handlers
        infer_button.click(
            fn=lambda cat, img, thresh: run_inference(cat, img, checkpoint_root, thresh),
            inputs=[category_dropdown, image_input, threshold_slider],
            outputs=[original_output, overlay_output, score_output, label_output],
        )
        
        load_roc_button.click(
            fn=lambda cat: load_roc_curve(cat, checkpoint_root),
            inputs=[category_dropdown],
            outputs=[roc_image],
        )
        
        # Auto-load ROC khi chọn category
        category_dropdown.change(
            fn=lambda cat: load_roc_curve(cat, checkpoint_root),
            inputs=[category_dropdown],
            outputs=[roc_image],
        )
    
    return demo


def launch_app(checkpoint_root: str = "outputs", server_port: int = 7860, share: bool = False):
    """
    Launch Gradio app.
    
    Args:
        checkpoint_root: Root directory cho checkpoints
        server_port: Port để chạy server
        share: Tạo public link (ngrok)
    """
    demo = build_gradio_interface(checkpoint_root, server_port)
    demo.launch(server_port=server_port, share=share)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_root", type=str, default="outputs", help="Root directory for checkpoints")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public link")
    args = parser.parse_args()
    
    launch_app(args.checkpoint_root, args.port, args.share)


