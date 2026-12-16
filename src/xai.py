"""Grad-CAM helpers; localization only, not causal evidence."""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.models import get_gradcam_target_layer


def reshape_transform(tokens: torch.Tensor) -> torch.Tensor:
    tokens = tokens[:, 1:, :]
    side = int(tokens.shape[1] ** 0.5)
    if side * side != tokens.shape[1]:
        raise ValueError(f"Beklenmeyen ViT token sayısı: {tokens.shape[1]}")
    return tokens.reshape(tokens.shape[0], side, side, tokens.shape[2]).permute(
        0, 3, 1, 2
    )


def resolve_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    return get_gradcam_target_layer(model)


def build_gradcam(
    model: torch.nn.Module,
    target_layer: torch.nn.Module | None = None,
) -> GradCAM:
    layer = target_layer if target_layer is not None else resolve_target_layer(model)
    return GradCAM(
        model=model,
        target_layers=[layer],
        reshape_transform=reshape_transform,
    )


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    rgb = (image_tensor.detach().cpu().float() * std + mean).clamp(0.0, 1.0)
    return rgb.permute(1, 2, 0).numpy().astype(np.float32)


def render_cam_overlay(
    image_tensor: torch.Tensor,
    grayscale_cam: np.ndarray,
) -> np.ndarray:
    rgb_image = denormalize_image(image_tensor)
    cam_norm = np.asarray(grayscale_cam, dtype=np.float32)
    overlay_uint8 = show_cam_on_image(rgb_image, cam_norm, use_rgb=True)
    return (overlay_uint8.astype(np.float32) / 255.0).clip(0.0, 1.0)


def gradcam_overlay(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_index: int,
    device: torch.device,
) -> np.ndarray:
    cam = build_gradcam(model)
    try:
        input_tensor = image_tensor.unsqueeze(0).to(device).requires_grad_(True)
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=[ClassifierOutputTarget(target_index)],
        )[0]
        return render_cam_overlay(image_tensor, grayscale_cam)
    finally:
        cam.activations_and_grads.release()