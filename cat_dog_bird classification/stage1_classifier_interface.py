"""
Stage 1 Parent-Class Animal Classifier (Bird / Cat / Dog)
=========================================================
Member 1 (Part A) — Standalone Inference Interface.

Exposes three simple functions that take ONLY an image (file path, PIL.Image, or RGB np.ndarray)
and return {"label": "bird"|"cat"|"dog", "confidence": float, "probs": dict}:

    from stage1_classifier import (
        predict_convnext,      # ConvNeXt-Tiny alone (winning model)
        predict_efficientnet,  # EfficientNet-B0 alone (baseline)
        predict_ensemble,      # 65% ConvNeXt-Tiny + 35% EfficientNet-B0
        predict_parent_class,  # Shortcut returning only "bird" | "cat" | "dog" (ConvNeXt-Tiny)
    )

Uses the exact winning preprocessing from training & validation:
    EXIF auto-rotate -> Safe RGB -> Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

DEFAULT_IDX_TO_LABEL = {0: "bird", 1: "cat", 2: "dog"}
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]

CONVNEXT_FILENAME = "convnext_tiny_stage1_best_weights.pth"
EFFNET_FILENAME = "efficientnet_b0_stage1_best_weights.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Internal lazy-loaded model cache: {"convnext": (...), "efficientnet": (...)}
_CACHE: Dict[str, Tuple[nn.Module, transforms.Compose, Dict[int, str]]] = {}
_CUSTOM_PATHS: Dict[str, Optional[Path]] = {"convnext": None, "efficientnet": None}


def configure_weights(
    convnext_path: Optional[Union[str, Path]] = None,
    efficientnet_path: Optional[Union[str, Path]] = None,
) -> None:
    """Optional: explicitly set custom weight paths (e.g., on Kaggle) and reset cache."""
    if convnext_path is not None:
        _CUSTOM_PATHS["convnext"] = Path(convnext_path)
        _CACHE.pop("convnext", None)
    if efficientnet_path is not None:
        _CUSTOM_PATHS["efficientnet"] = Path(efficientnet_path)
        _CACHE.pop("efficientnet", None)


def _find_weights(key: str, filename: str) -> Path:
    custom = _CUSTOM_PATHS.get(key)
    if custom is not None:
        if custom.exists():
            return custom
        raise FileNotFoundError(f"Configured weights not found: {custom}")

    here = Path(__file__).resolve().parent
    direct_candidates = [
        here / filename,
        here / "weights" / filename,
        here / "ConvNeXt_Tiny" / filename,
        here / "Effiecient net 80" / filename,
        here / "stage1_classification" / filename,
        here / "stage1_classification" / "weights" / filename,
    ]
    for p in direct_candidates:
        if p.exists():
            return p

    # Fallback recursive search (covers Kaggle /kaggle/input and /kaggle/working)
    for root in [here, Path("/kaggle/working"), Path("/kaggle/input")]:
        if root.exists():
            match = next(root.rglob(filename), None)
            if match is not None:
                return match

    raise FileNotFoundError(
        f"Could not locate '{filename}'. Put it next to stage1_classifier.py "
        f"(or call configure_weights(...))."
    )


def _as_rgb_pil(image: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    """Accept a file path, PIL.Image, or RGB NumPy array; fix EXIF rotation & convert safely to RGB."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            img = opened.copy()
    elif isinstance(image, Image.Image):
        img = image.copy()
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"Expected (H, W, 3) or (H, W, 4) RGB array, got shape {image.shape}")
        img = Image.fromarray(image[:, :, :3].astype(np.uint8), mode="RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _load_model(key: str) -> Tuple[nn.Module, transforms.Compose, Dict[int, str]]:
    if key in _CACHE:
        return _CACHE[key]

    filename = CONVNEXT_FILENAME if key == "convnext" else EFFNET_FILENAME
    weights_path = _find_weights(key, filename)
    ckpt = torch.load(weights_path, map_location=DEVICE, weights_only=False)

    idx_to_label = {int(k): str(v) for k, v in ckpt.get("idx_to_label", DEFAULT_IDX_TO_LABEL).items()}
    img_size = int(ckpt.get("img_size", 224))
    mean = list(ckpt.get("mean", DEFAULT_MEAN))
    std = list(ckpt.get("std", DEFAULT_STD))

    if key == "convnext":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(idx_to_label))
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(idx_to_label))

    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE)
    model.eval()

    # Exact winning preprocessing from training & validation
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    _CACHE[key] = (model, preprocess, idx_to_label)
    return _CACHE[key]


@torch.no_grad()
def _infer_probs(key: str, img: Image.Image) -> Tuple[np.ndarray, Dict[int, str]]:
    model, preprocess, idx_to_label = _load_model(key)
    x = preprocess(img).unsqueeze(0).to(DEVICE)
    use_amp = DEVICE.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp):
        probs = torch.softmax(model(x), dim=1)[0]
    return probs.float().cpu().numpy(), idx_to_label


def _format_output(probs: np.ndarray, idx_to_label: Dict[int, str]) -> Dict[str, object]:
    pred_idx = int(probs.argmax())
    return {
        "label": idx_to_label[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
        "probs": {
            idx_to_label[i]: round(float(probs[i]) * 100.0, 2)
            for i in range(len(idx_to_label))
        },
    }


# ==============================================================================
# PUBLIC INFERENCE FUNCTIONS (take ONLY `image` and return the prediction)
# ==============================================================================

def predict_convnext(image: Union[str, Path, Image.Image, np.ndarray]) -> Dict[str, object]:
    """Predict parent class ('bird', 'cat', 'dog') using ConvNeXt-Tiny alone."""
    img = _as_rgb_pil(image)
    probs, idx_to_label = _infer_probs("convnext", img)
    return _format_output(probs, idx_to_label)


def predict_efficientnet(image: Union[str, Path, Image.Image, np.ndarray]) -> Dict[str, object]:
    """Predict parent class ('bird', 'cat', 'dog') using EfficientNet-B0 alone."""
    img = _as_rgb_pil(image)
    probs, idx_to_label = _infer_probs("efficientnet", img)
    return _format_output(probs, idx_to_label)


def predict_ensemble(image: Union[str, Path, Image.Image, np.ndarray]) -> Dict[str, object]:
    """Predict parent class ('bird', 'cat', 'dog') using 65% ConvNeXt-Tiny + 35% EfficientNet-B0."""
    img = _as_rgb_pil(image)
    p_conv, idx_to_label = _infer_probs("convnext", img)
    p_eff, _ = _infer_probs("efficientnet", img)
    probs = 0.65 * p_conv + 0.35 * p_eff
    return _format_output(probs, idx_to_label)


def predict_parent_class(image: Union[str, Path, Image.Image, np.ndarray]) -> str:
    """Pipeline shortcut: returns only 'bird', 'cat', or 'dog' using the winning ConvNeXt-Tiny model."""
    return str(predict_convnext(image)["label"])


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python stage1_classifier.py <path_to_image>")
        raise SystemExit(1)

    target = sys.argv[1]
    print("Device:", DEVICE)
    print("ConvNeXt-Tiny  :", predict_convnext(target))
    print("EfficientNet-B0:", predict_efficientnet(target))
    print("Ensemble       :", predict_ensemble(target))
