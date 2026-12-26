"""Unified 6-stage inference engine for Animal Recognition (CV Fall '26).

Shared by both standalone CLI exam scripts (integrated_test.py, individual_bird_test.py)
and the 3-sheet local web UI (app/main.py).
"""

from __future__ import annotations

import base64
import gc
import io
import json
import math
import os
import threading
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

from app.weights import CACHE_DIR, REGISTRY, REPO_ROOT, SPECS_BY_KEY

_YOLO_CFG_DIR = CACHE_DIR / "ultralytics"
_YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CFG_DIR))

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torchvision import models, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
IS_CUDA = DEVICE.type == "cuda"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
STAGE1_IDX_TO_LABEL = {0: "bird", 1: "cat", 2: "dog"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

SEG_SIZE = 320
SEG_CACHE_SIZE = 288
SEG_FS_SIZE = 256
FRN_SIZE = 168
BIRD_CLASS_ID = 1

ENHANCEMENT_MODES = {
    "none": (False, False),
    "tight": (True, False),
    "flip": (False, True),
    "tight_flip": (True, True),
}

SEG_ID_TO_CLASS = {0: "background", 1: "bird", 2: "cat", 3: "dog"}
DEFAULT_BIRDS_IMAGES_DIR = REPO_ROOT / "local" / "CVDatasetFall26" / "Birds" / "images"

# Warm terracotta/slate-compatible overlay colors: bg, bird, cat, dog
SEG_COLORS = np.array(
    [
        [0, 0, 0],         # 0: background
        [224, 145, 105],   # 1: bird (soft terracotta)
        [107, 114, 128],   # 2: cat (slate)
        [180, 125, 80],    # 3: dog (warm bronze)
    ],
    dtype=np.uint8,
)

_MODEL_LOCK = threading.Lock()
_LIGHT_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_HEAVY_CACHE: "OrderedDict[str, Any]" = OrderedDict()
MAX_LIGHT_CACHE = 8
MAX_HEAVY_CACHE = 2 if IS_CUDA else 1


def _lru_get(cache: "OrderedDict[str, Any]", key: str) -> Any:
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return None


def _lru_put(cache: "OrderedDict[str, Any]", key: str, value: Any, max_size: int) -> None:
    if key in cache:
        cache.move_to_end(key)
        cache[key] = value
        return
    evicted = False
    while len(cache) >= max_size:
        _, old = cache.popitem(last=False)
        del old
        evicted = True
    cache[key] = value
    if evicted:
        gc.collect()
        if IS_CUDA:
            torch.cuda.empty_cache()


def clear_model_caches() -> None:
    with _MODEL_LOCK:
        _LIGHT_CACHE.clear()
        _HEAVY_CACHE.clear()
        gc.collect()
        if IS_CUDA:
            torch.cuda.empty_cache()


def _pkg_ok(module_name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module_name) is not None


# ---------------------------------------------------------------------------
# Image & Formatting Helpers
# ---------------------------------------------------------------------------

def pretty_label(name: str) -> str:
    if not name:
        return "Unknown"
    return str(name).replace("_", " ").strip().title()


def load_rgb_pil(source: Union[bytes, str, Path, Image.Image, np.ndarray]) -> Image.Image:
    try:
        if isinstance(source, (bytes, bytearray)):
            with Image.open(io.BytesIO(source)) as im:
                img = im.copy()
        elif isinstance(source, (str, Path)):
            with Image.open(source) as im:
                img = im.copy()
        elif isinstance(source, Image.Image):
            img = source.copy()
        elif isinstance(source, np.ndarray):
            if source.ndim != 3 or source.shape[2] not in (3, 4):
                raise ValueError(f"Expected (H, W, 3|4) RGB array, got shape {source.shape}")
            img = Image.fromarray(source[:, :, :3].astype(np.uint8), mode="RGB")
        else:
            raise TypeError(f"Unsupported image input type: {type(source)}")
    except (OSError, ModuleNotFoundError, Image.UnidentifiedImageError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _resize_for_preview(img: Image.Image, max_side: int = 960) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / float(max(w, h))
    return img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def pil_to_data_url(img: Image.Image, max_side: int = 800, fmt: str = "JPEG", quality: int = 86) -> str:
    scaled = _resize_for_preview(img, max_side=max_side)
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        scaled.save(buf, format="PNG", compress_level=3)
        mime = "image/png"
    else:
        scaled.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


# ---------------------------------------------------------------------------
# Model Definitions (Member 5)
# ---------------------------------------------------------------------------

class ResNet18ProtoNet(nn.Module):
    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding_head = nn.Sequential(
            nn.Linear(feat_dim, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.embedding_head(self.backbone(x)), p=2, dim=1)


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return F.avg_pool2d(x.clamp(min=self.eps).pow(p), (x.size(-2), x.size(-1))).pow(1.0 / p)


class ScratchBirdEmbedder(nn.Module):
    """ResNet34 trained from scratch with GeM pooling + BNNeck."""

    def __init__(self, backbone_name: str = "resnet34", drop_rate: float = 0.0) -> None:
        super().__init__()
        net = getattr(models, backbone_name)(weights=None)
        self.stem_and_blocks = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3, net.layer4,
        )
        self.emb_dim = net.fc.in_features
        self.pool = GeM(p=3.0)
        self.bn_neck = nn.BatchNorm1d(self.emb_dim)
        self.dropout = nn.Dropout(p=drop_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem_and_blocks(x)
        feat = self.pool(feat).flatten(1)
        feat = self.bn_neck(feat)
        feat = self.dropout(feat)
        return feat


def _build_frn_class():
    from easyfsl.modules import resnet12

    class FRN(nn.Module):
        def __init__(self, frn_size: int = FRN_SIZE) -> None:
            super().__init__()
            self.frn_size = frn_size
            self.backbone = resnet12(use_pooling=False)
            self.alpha = nn.Parameter(torch.zeros(()))
            self.beta = nn.Parameter(torch.zeros(()))
            self.scale = nn.Parameter(torch.tensor(10.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(x, size=(self.frn_size, self.frn_size), mode="bilinear", align_corners=False)
            maps = F.max_pool2d(self.backbone(x), 2)
            return maps.flatten(2).transpose(1, 2) / math.sqrt(maps.size(1))

        def class_distance(self, query: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
            query, support = query.float(), support.float()
            n, d = support.shape
            lam = n / d * self.alpha.exp()
            if n <= d:
                gram = support @ support.T + lam * torch.eye(n, device=support.device)
                recon = (query @ support.T) @ torch.linalg.solve(gram, support)
            else:
                gram = support.T @ support
                w = torch.linalg.solve(gram + lam * torch.eye(d, device=support.device), gram)
                recon = query @ w
            return (query - recon * self.beta.exp()).pow(2).sum(1)

        def scores(self, query_maps: torch.Tensor, support_pools: List[torch.Tensor]) -> torch.Tensor:
            q, r, d = query_maps.shape
            flat = query_maps.reshape(q * r, d)
            dist = torch.stack([self.class_distance(flat, s) for s in support_pools], dim=1)
            return -self.scale * dist.reshape(q, r, -1).mean(1)

    return FRN


# ---------------------------------------------------------------------------
# Internal Cached Loaders (caller holds _MODEL_LOCK)
# ---------------------------------------------------------------------------

def _load_stage1(key: str):
    cached = _lru_get(_LIGHT_CACHE, key)
    if cached is not None:
        return cached
    path = REGISTRY.get_path(key)
    if path is None:
        raise FileNotFoundError(f"Checkpoint unavailable for {key}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    idx_to_label = {int(k): str(v) for k, v in ckpt.get("idx_to_label", STAGE1_IDX_TO_LABEL).items()}
    img_size = int(ckpt.get("img_size", 224))
    mean = list(ckpt.get("mean", IMAGENET_MEAN))
    std = list(ckpt.get("std", IMAGENET_STD))

    if key == "stage1_convnext":
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(idx_to_label))
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(idx_to_label))

    model.load_state_dict(ckpt.get("state_dict", ckpt))
    model.to(DEVICE).eval()
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    bundle = (model, preprocess, idx_to_label)
    _lru_put(_LIGHT_CACHE, key, bundle, MAX_LIGHT_CACHE)
    return bundle


def _load_yolo(key: str):
    cached = _lru_get(_LIGHT_CACHE, key)
    if cached is not None:
        return cached
    path = REGISTRY.get_path(key)
    if path is None:
        raise FileNotFoundError(f"Checkpoint unavailable for {key}")
    from ultralytics import YOLO
    detector = YOLO(str(path))
    _lru_put(_LIGHT_CACHE, key, detector, MAX_LIGHT_CACHE)
    return detector


def _load_seg_model(seg_arch: str = "segformer"):
    arch = "unet" if "unet" in str(seg_arch or "").lower() else "segformer"
    cache_key = f"seg_{arch}"
    cached = _lru_get(_LIGHT_CACHE, cache_key)
    if cached is not None:
        return cached
    spec_key = "seg_unet" if arch == "unet" else "segformer"
    path = REGISTRY.get_path(spec_key)
    if path is None:
        raise FileNotFoundError(f"Checkpoint unavailable for {spec_key}")
    import segmentation_models_pytorch as smp
    if arch == "unet":
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=4)
    else:
        model = smp.Segformer("mit_b2", encoder_weights=None, in_channels=3, classes=4)
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    _lru_put(_LIGHT_CACHE, cache_key, model, MAX_LIGHT_CACHE)
    return model


def _load_bird_fewshot_det(det_model: str = "resnet34"):
    dm = "resnet34" if "34" in str(det_model or "").lower() else "resnet18"
    cache_key = f"bird_fewshot_det_{dm}"
    cached = _lru_get(_LIGHT_CACHE, cache_key)
    if cached is not None:
        return cached
    spec_key = "bird_fewshot_det_resnet34" if dm == "resnet34" else "bird_fewshot_det"
    path = REGISTRY.get_path(spec_key)
    if path is None:
        raise FileNotFoundError(f"Checkpoint unavailable for {spec_key}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    backbone_name = ckpt.get("backbone", dm)
    if dm == "resnet34":
        model = ScratchBirdEmbedder(backbone_name=backbone_name, drop_rate=0.0)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE).eval()
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=ckpt.get("norm_mean", IMAGENET_MEAN), std=ckpt.get("norm_std", IMAGENET_STD)),
        ])
        mean_raw = ckpt.get("train_mean_embedding_tta")
        mean_vec = mean_raw.detach().float().cpu().reshape(1, -1) if mean_raw is not None else None
        bundle = (
            model,
            tfm,
            int(ckpt.get("image_size", 256)),
            float(ckpt.get("threshold", 0.105)),
            mean_vec,
            float(ckpt.get("power_transform", 1.0)),
            bool(ckpt.get("use_flip_tta", True)),
        )
    else:
        model = getattr(models, backbone_name)(weights=None)
        model.fc = nn.Identity()
        state = {k.removeprefix("backbone."): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(state)
        model.to(DEVICE).eval()
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=ckpt.get("norm_mean", IMAGENET_MEAN), std=ckpt.get("norm_std", IMAGENET_STD)),
        ])
        bundle = (
            model,
            tfm,
            int(ckpt.get("image_size", 224)),
            float(ckpt.get("threshold", 0.55)),
            None,
            1.0,
            False,
        )
    _lru_put(_LIGHT_CACHE, cache_key, bundle, MAX_LIGHT_CACHE)
    return bundle


def _load_bird_fewshot_seg(model_type: str):
    key = "bird_fewshot_seg_frn" if model_type == "frn" else "bird_fewshot_seg_resnet18"
    cached = _lru_get(_LIGHT_CACHE, key)
    if cached is not None:
        return cached
    path = REGISTRY.get_path(key)
    if path is None:
        raise FileNotFoundError(f"Checkpoint unavailable for {key}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    if model_type == "frn":
        FRN = _build_frn_class()
        model = FRN().to(DEVICE)
    else:
        model = ResNet18ProtoNet(256).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    _lru_put(_LIGHT_CACHE, key, model, MAX_LIGHT_CACHE)
    return model


def _load_cat_dog(arch: str, animal_cap: str, mode: str):
    key = f"cat_dog_{arch}_{animal_cap}_{mode}"
    cached = _lru_get(_HEAVY_CACHE, key)
    if cached is not None:
        return cached
    path = REGISTRY.get_path(key)
    if path is None:
        raise FileNotFoundError(f"Checkpoint unavailable for {key}")
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    img_size = int(ckpt["img_size"])
    class_names = list(ckpt["class_names"])
    val_resize = 416 if img_size == 384 else 480 if img_size == 448 else int(round(img_size * 1.08))
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(class_names))
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()
    tfm = transforms.Compose([
        transforms.Resize(val_resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    bundle = (model, tfm, class_names, img_size, ckpt["model_name"])
    _lru_put(_HEAVY_CACHE, key, bundle, MAX_HEAVY_CACHE)
    return bundle


def _load_bank(key: str) -> Dict[str, Any]:
    cached = _lru_get(_LIGHT_CACHE, key)
    if cached is not None:
        return cached
    path = REGISTRY.get_path(key)
    if path is None:
        raise FileNotFoundError(f"Support bank unavailable: {key}")
    bank = torch.load(path, map_location="cpu", weights_only=False)
    _lru_put(_LIGHT_CACHE, key, bank, MAX_LIGHT_CACHE)
    return bank


# ---------------------------------------------------------------------------
# Stage 1 — Parent Classification
# ---------------------------------------------------------------------------

def _stage1_probs(key: str, img_pil: Image.Image) -> Tuple[np.ndarray, Dict[int, str]]:
    model, preprocess, idx_to_label = _load_stage1(key)
    x = preprocess(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=IS_CUDA):
        probs = torch.softmax(model(x).float(), dim=1)[0]
    return probs.cpu().numpy(), idx_to_label


def run_stage1(img_pil: Image.Image, model_mode: str = "convnext") -> Dict[str, Any]:
    t0 = time.perf_counter()
    mode = (model_mode or "convnext").strip().lower()
    if mode not in ("convnext", "efficientnet", "ensemble"):
        mode = "convnext"

    has_conv = REGISTRY.get_path("stage1_convnext") is not None
    has_eff = REGISTRY.get_path("stage1_efficientnet") is not None
    fallback_note: Optional[str] = None

    with _MODEL_LOCK:
        if mode == "ensemble":
            if has_conv and has_eff:
                p_conv, idx_to_label = _stage1_probs("stage1_convnext", img_pil)
                p_eff, _ = _stage1_probs("stage1_efficientnet", img_pil)
                probs = 0.65 * p_conv + 0.35 * p_eff
                model_used = "Ensemble (65% ConvNeXt-Tiny + 35% EfficientNet-B0)"
            elif has_conv:
                probs, idx_to_label = _stage1_probs("stage1_convnext", img_pil)
                model_used = "ConvNeXt-Tiny"
                fallback_note = "EfficientNet-B0 checkpoint missing — ran ConvNeXt-Tiny alone."
            elif has_eff:
                probs, idx_to_label = _stage1_probs("stage1_efficientnet", img_pil)
                model_used = "EfficientNet-B0"
                fallback_note = "ConvNeXt-Tiny checkpoint missing — ran EfficientNet-B0 alone."
            else:
                return {
                    "status": "missing_weights",
                    "label": None,
                    "confidence": 0.0,
                    "probs": {},
                    "model_used": "none",
                    "fallback_note": f"Drop Stage 1 weights at {SPECS_BY_KEY['stage1_convnext'].expected_drop_path}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
        elif mode == "efficientnet":
            if has_eff:
                probs, idx_to_label = _stage1_probs("stage1_efficientnet", img_pil)
                model_used = "EfficientNet-B0"
            elif has_conv:
                probs, idx_to_label = _stage1_probs("stage1_convnext", img_pil)
                model_used = "ConvNeXt-Tiny"
                fallback_note = "EfficientNet-B0 checkpoint missing — fell back to ConvNeXt-Tiny."
            else:
                return {
                    "status": "missing_weights",
                    "label": None,
                    "confidence": 0.0,
                    "probs": {},
                    "model_used": "none",
                    "fallback_note": f"Drop Stage 1 weights at {SPECS_BY_KEY['stage1_efficientnet'].expected_drop_path}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
        else:
            if has_conv:
                probs, idx_to_label = _stage1_probs("stage1_convnext", img_pil)
                model_used = "ConvNeXt-Tiny"
            elif has_eff:
                probs, idx_to_label = _stage1_probs("stage1_efficientnet", img_pil)
                model_used = "EfficientNet-B0"
                fallback_note = "ConvNeXt-Tiny checkpoint missing — fell back to EfficientNet-B0."
            else:
                return {
                    "status": "missing_weights",
                    "label": None,
                    "confidence": 0.0,
                    "probs": {},
                    "model_used": "none",
                    "fallback_note": f"Drop Stage 1 weights at {SPECS_BY_KEY['stage1_convnext'].expected_drop_path}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                }

    pred_idx = int(probs.argmax())
    return {
        "status": "ok",
        "label": idx_to_label[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100.0, 2),
        "probs": {idx_to_label[i]: round(float(probs[i]) * 100.0, 2) for i in range(len(idx_to_label))},
        "model_used": model_used,
        "fallback_note": fallback_note,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------------------
# Stage 2B — Bird Object Detection (YOLO11m / YOLOv8n)
# ---------------------------------------------------------------------------

def _yolo_detect_safe(detector, rgb: np.ndarray, pad: float = 0.0) -> Tuple[List[Dict[str, Any]], List[Image.Image], str]:
    h, w = rgb.shape[:2]

    def _run(conf: float, imgsz: int) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
        result = detector.predict(rgb, conf=conf, iou=0.45, imgsz=imgsz, max_det=50, verbose=False)[0]
        boxes, crops = [], []
        if result.boxes is None or len(result.boxes) == 0:
            return boxes, crops
        order = result.boxes.conf.argsort(descending=True)
        for box, score in zip(result.boxes.xyxy[order].cpu().numpy(), result.boxes.conf[order].cpu().numpy()):
            x1, y1, x2, y2 = box.tolist()
            px, py = pad * (x2 - x1), pad * (y2 - y1)
            x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
            x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append({"xyxy": [x1, y1, x2, y2], "confidence": round(float(score), 4), "class_name": "bird"})
            crops.append(Image.fromarray(rgb[y1:y2, x1:x2].copy()))
        return boxes, crops

    boxes, crops = _run(0.25, 640)
    if boxes:
        return boxes, crops, "normal"
    boxes, crops = _run(0.05, 640)
    if boxes:
        return boxes[:1], crops[:1], "low_conf_retry"
    boxes, crops = _run(0.05, 960)
    if boxes:
        return boxes[:1], crops[:1], "highres_retry"
    return (
        [{"xyxy": [0, 0, w, h], "confidence": 0.0, "class_name": "bird"}],
        [Image.fromarray(rgb.copy())],
        "full_image_fallback",
    )


def _draw_boxes(img_pil: Image.Image, boxes: List[Dict[str, Any]]) -> Image.Image:
    vis = img_pil.copy()
    draw = ImageDraw.Draw(vis)
    stroke = max(2, min(vis.size) // 140)
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        conf = float(b["confidence"])
        label = f"bird {conf:.2f}" if conf > 0 else "bird (full frame)"
        color = (196, 109, 66) if conf >= 0.25 else (180, 125, 80)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)
        tb = draw.textbbox((x1, y1), label)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty1 = max(0, y1 - th - 6)
        draw.rectangle([x1, ty1, min(vis.width, x1 + tw + 10), ty1 + th + 6], fill=color)
        draw.text((x1 + 5, ty1 + 3), label, fill=(255, 255, 255))
    return vis


def run_bird_detection(img_pil: Image.Image, model_key: str = "yolo11m") -> Dict[str, Any]:
    t0 = time.perf_counter()
    chosen = model_key if model_key in ("yolo11m", "yolov8n") else "yolo11m"
    notes: List[str] = []
    if not REGISTRY.is_available(chosen):
        alt = "yolov8n" if chosen == "yolo11m" else "yolo11m"
        if REGISTRY.is_available(alt):
            notes.append(f"{chosen} unavailable — used {alt}.")
            chosen = alt
        else:
            return {
                "status": "missing_weights",
                "model_used": "none",
                "boxes": [],
                "strategy": "missing",
                "top_crop_pil": img_pil,
                "vis_pil": img_pil,
                "fallback_note": f"Drop YOLO weights at {SPECS_BY_KEY['yolo11m'].expected_drop_path}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    rgb = np.asarray(img_pil)
    with _MODEL_LOCK:
        detector = _load_yolo(chosen)
        boxes, crops, strategy = _yolo_detect_safe(detector, rgb, pad=0.0)

    vis_pil = _draw_boxes(img_pil, boxes)
    if strategy == "full_image_fallback":
        notes.append("No confident bird box found; kept full frame as safe crop.")
    elif strategy != "normal":
        notes.append(f"Recovered bird box using {strategy.replace('_', ' ')}.")

    return {
        "status": "ok",
        "model_used": "YOLO11m" if chosen == "yolo11m" else "YOLOv8n",
        "boxes": boxes,
        "strategy": strategy,
        "top_crop_pil": crops[0],
        "vis_pil": vis_pil,
        "fallback_note": " ".join(notes) if notes else None,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------------------
# Stage 2A — Multiclass Segmentation (SegFormer-B2)
# ---------------------------------------------------------------------------

def _colorize_overlay(img_pil: Image.Image, mask_ids: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(img_pil, dtype=np.float32)
    color = SEG_COLORS[np.clip(mask_ids, 0, len(SEG_COLORS) - 1)].astype(np.float32)
    fg = mask_ids > 0
    out = base.copy()
    if fg.any():
        out[fg] = base[fg] * (1.0 - alpha) + color[fg] * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _keep_largest_component(mask_bool: np.ndarray) -> np.ndarray:
    num_labels, labels_cc, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask_bool
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels_cc == largest


def _tight_crop_masked(img_pil: Image.Image, mask_bool: np.ndarray, out_size: int = SEG_CACHE_SIZE, pad_frac: float = 0.05) -> Image.Image:
    arr = np.asarray(img_pil).copy()
    if mask_bool.any():
        clean = _keep_largest_component(mask_bool)
        arr[~clean] = 0
        ys, xs = np.where(clean)
        h, w = clean.shape
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        py, px = int((y2 - y1) * pad_frac), int((x2 - x1) * pad_frac)
        y1, y2 = max(0, y1 - py), min(h, y2 + py)
        x1, x2 = max(0, x1 - px), min(w, x2 + px)
        arr = arr[y1:y2, x1:x2]
    return ImageOps.pad(Image.fromarray(arr), (out_size, out_size), method=Image.Resampling.LANCZOS, color=(0, 0, 0))


def _dominant_seg_class(mask_ids: np.ndarray) -> str:
    fg = mask_ids[mask_ids > 0]
    if fg.size == 0:
        return "none"
    counts = np.bincount(fg.astype(np.int64), minlength=4)
    counts[0] = 0
    cid = int(np.argmax(counts))
    return SEG_ID_TO_CLASS.get(cid, "none")


def _make_silhouette_pil(mask_ids: np.ndarray) -> Image.Image:
    sil = SEG_COLORS[np.clip(mask_ids, 0, len(SEG_COLORS) - 1)]
    return Image.fromarray(sil.astype(np.uint8), mode="RGB")


def _is_default_bird_support_dir(support_dir: str) -> bool:
    try:
        return Path(support_dir).resolve() == DEFAULT_BIRDS_IMAGES_DIR.resolve()
    except OSError:
        return False


def run_segmentation(
    img_pil: Image.Image,
    tta: bool = True,
    seg_arch: str = "segformer",
    fallback_box: Optional[List[int]] = None,
    fallback_class_id: int = 0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    req_arch = "unet" if "unet" in str(seg_arch or "").lower() else "segformer"
    spec_key = "seg_unet" if req_arch == "unet" else "segformer"
    fallback_note: Optional[str] = None
    if not REGISTRY.is_available(spec_key):
        alt_arch = "segformer" if req_arch == "unet" else "unet"
        alt_key = "segformer" if alt_arch == "segformer" else "seg_unet"
        if REGISTRY.is_available(alt_key):
            fallback_note = f"{req_arch} unavailable — used {alt_arch}."
            req_arch = alt_arch
            spec_key = alt_key

    spec = SPECS_BY_KEY[spec_key]
    w, h = img_pil.size

    if not REGISTRY.is_available(spec_key):
        reasons = []
        if REGISTRY.get_path(spec_key) is None:
            reasons.append(f"drop checkpoint at '{spec.expected_drop_path}'")
        if not spec.optional_dep or not _pkg_ok(spec.optional_dep):
            reasons.append("install 'segmentation-models-pytorch'")
        note = "Segmentation unavailable (" + " and ".join(reasons) + ")."

        if fallback_box is not None and len(fallback_box) == 4:
            x1, y1, x2, y2 = [int(v) for v in fallback_box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            mask_ids = np.zeros((h, w), dtype=np.uint8)
            if x2 > x1 and y2 > y1:
                mask_ids[y1:y2, x1:x2] = max(1, min(3, fallback_class_id or BIRD_CLASS_ID))
            masked_arr = np.asarray(img_pil).copy()
            masked_arr[mask_ids == 0] = 0
            masked_pil = Image.fromarray(masked_arr)
            overlay_pil = _colorize_overlay(img_pil, mask_ids, alpha=0.35)
            silhouette_pil = _make_silhouette_pil(mask_ids)
            note += " Showing YOLO-box cutout proxy."
        else:
            mask_ids = np.zeros((h, w), dtype=np.uint8)
            masked_pil = img_pil.copy()
            overlay_pil = img_pil.copy()
            silhouette_pil = _make_silhouette_pil(mask_ids)

        return {
            "status": "fallback",
            "arch_used": "fallback",
            "model_used": "None (Fallback)",
            "masked_pil": masked_pil,
            "overlay_pil": overlay_pil,
            "silhouette_pil": silhouette_pil,
            "mask_ids": mask_ids,
            "dominant_class": _dominant_seg_class(mask_ids),
            "fg_ratio": round(float((mask_ids > 0).mean()) * 100.0, 1),
            "fallback_note": note,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr_rs = np.asarray(img_pil.resize((SEG_SIZE, SEG_SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(((arr_rs - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    with _MODEL_LOCK:
        model = _load_seg_model(req_arch)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=IS_CUDA):
            logits = model(x)
            if tta:
                logits = (logits + model(x.flip(3)).flip(3)) / 2
        logits = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
        mask_ids = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)

    masked_arr = np.asarray(img_pil).copy()
    masked_arr[mask_ids == 0] = 0
    masked_pil = Image.fromarray(masked_arr)
    overlay_pil = _colorize_overlay(img_pil, mask_ids, alpha=0.45)
    silhouette_pil = _make_silhouette_pil(mask_ids)
    base_name = "U-Net (ResNet34)" if req_arch == "unet" else "SegFormer-B2 (mit_b2)"

    return {
        "status": "ok",
        "arch_used": req_arch,
        "model_used": base_name + (" + Flip TTA" if tta else ""),
        "masked_pil": masked_pil,
        "overlay_pil": overlay_pil,
        "silhouette_pil": silhouette_pil,
        "mask_ids": mask_ids,
        "dominant_class": _dominant_seg_class(mask_ids),
        "fg_ratio": round(float((mask_ids > 0).mean()) * 100.0, 1),
        "fallback_note": fallback_note,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------------------
# Stage 3A — Bird Few-Shot (Detection-Based, Member 4)
# ---------------------------------------------------------------------------

def _embed_bird_det(crop_pil: Image.Image, model, tfm, size: int, mean_vec: Optional[torch.Tensor] = None, power: float = 1.0, use_flip_tta: bool = False) -> torch.Tensor:
    padded = ImageOps.pad(crop_pil, (size, size), method=Image.Resampling.LANCZOS, color=(128, 128, 128))
    x = tfm(padded).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=IS_CUDA):
        emb = model(x)
        if use_flip_tta:
            emb = 0.5 * (emb + model(torch.flip(x, dims=[3])))
    emb = emb.float().cpu()
    if mean_vec is not None:
        emb = emb - mean_vec.float()
    if power != 1.0:
        emb = torch.sign(emb) * emb.abs().clamp(min=1e-12).pow(power)
    return F.normalize(emb, p=2, dim=1)[0]


def _resolve_det_model(det_model: str = "resnet34") -> Tuple[str, str, str, Optional[str]]:
    req = "resnet34" if "34" in str(det_model or "").lower() else "resnet18"
    spec_key = "bird_fewshot_det_resnet34" if req == "resnet34" else "bird_fewshot_det"
    bank_key = "bird_bank_det_resnet34" if req == "resnet34" else "bird_bank_det"
    if REGISTRY.get_path(spec_key) is not None:
        return req, spec_key, bank_key, None
    alt = "resnet18" if req == "resnet34" else "resnet34"
    alt_spec = "bird_fewshot_det" if alt == "resnet18" else "bird_fewshot_det_resnet34"
    alt_bank = "bird_bank_det" if alt == "resnet18" else "bird_bank_det_resnet34"
    if REGISTRY.get_path(alt_spec) is not None:
        return alt, alt_spec, alt_bank, f"{req} checkpoint missing — used {alt}."
    return req, spec_key, bank_key, None


def _get_or_build_custom_det_bank(
    support_dir: str,
    detector_key: str = "yolo11m",
    det_model: str = "resnet34",
    max_shots: int = 5,
) -> Dict[str, Any]:
    dm, _, bank_key, _ = _resolve_det_model(det_model)
    shots = max(1, int(max_shots or 5))
    if _is_default_bird_support_dir(support_dir) and REGISTRY.get_path(bank_key) is not None:
        with _MODEL_LOCK:
            pre = _load_bank(bank_key)
        if int(pre.get("shots", 5)) == shots:
            return pre

    cache_key = f"custom_det_bank::{support_dir}::{detector_key}::{dm}::{shots}"
    cached = _lru_get(_LIGHT_CACHE, cache_key)
    if cached is not None:
        return cached
    sdir = Path(support_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Custom bird support directory not found: {sdir}")
    with _MODEL_LOCK:
        model, tfm, size, _, mean_vec, power, use_flip = _load_bird_fewshot_det(dm)
    class_names, protos = [], []
    for d in sorted(p for p in sdir.iterdir() if p.is_dir()):
        imgs = [f for f in sorted(d.iterdir()) if f.is_file() and f.suffix.lower() in IMG_EXTS][:shots]
        if not imgs:
            continue
        embs = []
        for f in imgs:
            det = run_bird_detection(load_rgb_pil(f), model_key=detector_key)
            embs.append(_embed_bird_det(det["top_crop_pil"], model, tfm, size, mean_vec, power, use_flip))
        class_names.append(d.name)
        protos.append(F.normalize(torch.stack(embs).mean(0), p=2, dim=0))
    if not class_names:
        raise ValueError(f"No class subdirectories with images in {sdir}")
    bank = {"class_names": class_names, "prototypes": torch.stack(protos), "shots": shots, "det_model": dm}
    _lru_put(_LIGHT_CACHE, cache_key, bank, MAX_LIGHT_CACHE)
    return bank


def classify_bird_detection(
    crop_pil: Image.Image,
    custom_support_dir: Optional[str] = None,
    detector_key: str = "yolo11m",
    det_model: str = "resnet34",
    max_shots: int = 5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dm, spec_key, bank_key, fb_note = _resolve_det_model(det_model)
    model_label = "ResNet34 GeM+BNNeck (YOLO Crop)" if dm == "resnet34" else "ResNet18 ProtoNet (YOLO Crop)"
    if REGISTRY.get_path(spec_key) is None:
        return {
            "status": "missing_weights",
            "branch": "detection",
            "det_model": dm,
            "model_used": model_label,
            "species": None,
            "confidence": 0.0,
            "similarity": 0.0,
            "top5": [],
            "note": f"Drop Member 4 checkpoint at '{SPECS_BY_KEY[spec_key].expected_drop_path}' to activate.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    shots = max(1, int(max_shots or 5))
    if custom_support_dir:
        bank = _get_or_build_custom_det_bank(custom_support_dir, detector_key=detector_key, det_model=dm, max_shots=shots)
    else:
        if REGISTRY.get_path(bank_key) is None:
            return {
                "status": "missing_bank",
                "branch": "detection",
                "det_model": dm,
                "model_used": model_label,
                "species": None,
                "confidence": 0.0,
                "similarity": 0.0,
                "top5": [],
                "note": f"Build support bank: python -m app.build_bird_bank --branch det --det-model {dm}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        with _MODEL_LOCK:
            bank = _load_bank(bank_key)

    with _MODEL_LOCK:
        model, tfm, size, _, mean_vec, power, use_flip = _load_bird_fewshot_det(dm)
        q_emb = _embed_bird_det(crop_pil, model, tfm, size, mean_vec, power, use_flip)

    class_names: List[str] = list(bank["class_names"])
    prototypes: torch.Tensor = bank["prototypes"].float()
    sims = prototypes @ q_emb
    probs = torch.softmax(sims * 10.0, dim=0)
    k = min(5, len(class_names))
    top_vals, top_idxs = torch.topk(probs, k)
    top5 = [
        {"species": class_names[int(i)], "confidence": round(float(v) * 100.0, 2), "similarity": round(float(sims[int(i)]), 4)}
        for v, i in zip(top_vals, top_idxs)
    ]
    return {
        "status": "ok",
        "branch": "detection",
        "det_model": dm,
        "model_used": model_label,
        "species": top5[0]["species"],
        "confidence": top5[0]["confidence"],
        "similarity": top5[0]["similarity"],
        "top5": top5,
        "note": fb_note,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def match_bird_detection(
    anchor_pil: Image.Image,
    candidates: List[Tuple[str, Image.Image]],
    threshold: Optional[float] = None,
    detector_key: str = "yolo11m",
    det_model: str = "resnet18",
    anchor_label: str = "Anchor",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    dm, spec_key, _, fb_note = _resolve_det_model(det_model)
    model_short = "ResNet34 GeM" if dm == "resnet34" else "ResNet18 ProtoNet"
    if REGISTRY.get_path(spec_key) is None:
        return {
            "status": "missing_weights",
            "branch": "detection",
            "det_model": dm,
            "model_used": f"{model_short} (YOLO Crop)",
            "verdict": "unavailable",
            "best_match": None,
            "threshold": threshold if threshold is not None else (0.105 if dm == "resnet34" else 0.55),
            "calibrated_threshold": 0.105 if dm == "resnet34" else 0.55,
            "ranked": [],
            "pairwise_matrix": None,
            "note": f"Drop Member 4 checkpoint at '{SPECS_BY_KEY[spec_key].expected_drop_path}'.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    anchor_det = run_bird_detection(anchor_pil, model_key=detector_key)
    cand_dets = [(name, img, run_bird_detection(img, model_key=detector_key)) for name, img in candidates]

    with _MODEL_LOCK:
        model, tfm, size, default_thr, mean_vec, power, use_flip = _load_bird_fewshot_det(dm)
        thr = float(default_thr if threshold is None else threshold)
        anchor_emb = _embed_bird_det(anchor_det["top_crop_pil"], model, tfm, size, mean_vec, power, use_flip)
        cand_embs = torch.stack([_embed_bird_det(d["top_crop_pil"], model, tfm, size, mean_vec, power, use_flip) for _, _, d in cand_dets])

    all_embs = torch.cat([anchor_emb.unsqueeze(0), cand_embs], dim=0)
    pairwise = (all_embs @ all_embs.T).clamp(-1.0, 1.0)
    pairwise_list = [[round(float(v), 4) for v in row] for row in pairwise]
    matrix_labels = [anchor_label] + [name for name, _, _ in cand_dets]

    sims = (cand_embs @ anchor_emb).tolist()
    ranked = []
    for (name, orig_img, det), sim in zip(cand_dets, sims):
        category = Path(name).parent.name if "/" in name or "\\" in name else Path(name).stem
        ranked.append({
            "filename": name,
            "category": category,
            "similarity": round(float(sim), 4),
            "preview_b64": pil_to_data_url(det["top_crop_pil"], max_side=360, fmt="JPEG", quality=85),
            "orig_preview_b64": pil_to_data_url(orig_img, max_side=180, fmt="JPEG", quality=78),
            "strategy": det["strategy"],
            "is_match": False,
        })
    ranked.sort(key=lambda r: r["similarity"], reverse=True)
    best = ranked[0] if ranked else None
    matched = bool(best and best["similarity"] >= thr)
    if matched and best is not None:
        best["is_match"] = True

    return {
        "status": "ok",
        "branch": "detection",
        "det_model": dm,
        "model_used": f"{model_short} ({anchor_det['model_used']})",
        "verdict": "match" if matched else "no match",
        "best_match": best["filename"] if matched and best else None,
        "best_category": best["category"] if matched and best else "no match",
        "best_similarity": best["similarity"] if best else 0.0,
        "threshold": round(thr, 3),
        "calibrated_threshold": round(float(default_thr), 3),
        "anchor_label": anchor_label,
        "anchor_preview_b64": pil_to_data_url(anchor_det["top_crop_pil"], max_side=360, fmt="JPEG", quality=85),
        "ranked": ranked,
        "pairwise_matrix": {
            "labels": matrix_labels,
            "values": pairwise_list,
            "metric": "Centered Cosine Similarity" if dm == "resnet34" else "Cosine Similarity",
            "vmin": 0.0,
            "vmax": 1.0,
        },
        "note": fb_note,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------------------
# Stage 3B — Bird Few-Shot (Segmentation-Based, Member 5)
# ---------------------------------------------------------------------------

_SEG_EVAL_TF = transforms.Compose([
    transforms.Resize((SEG_FS_SIZE, SEG_FS_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _prepare_seg_fs_tensor(img_pil: Image.Image, seg_result: Dict[str, Any], tight_crop: bool) -> Tuple[torch.Tensor, Image.Image]:
    if seg_result["status"] == "ok":
        mask_bool = seg_result["mask_ids"] == BIRD_CLASS_ID
        if not mask_bool.any():
            mask_bool = seg_result["mask_ids"] > 0
        if tight_crop:
            masked_pil = _tight_crop_masked(img_pil, mask_bool, out_size=SEG_CACHE_SIZE, pad_frac=0.05)
        else:
            arr = np.asarray(img_pil).copy()
            if mask_bool.any():
                arr[~mask_bool] = 0
            masked_pil = Image.fromarray(arr).resize((SEG_CACHE_SIZE, SEG_CACHE_SIZE), Image.Resampling.BILINEAR)
    else:
        masked_pil = ImageOps.pad(seg_result["masked_pil"], (SEG_CACHE_SIZE, SEG_CACHE_SIZE), color=(0, 0, 0))
    return _SEG_EVAL_TF(masked_pil), masked_pil


def _extract_seg_fs_feats(model, model_type: str, x_tensor: torch.Tensor, use_flip: bool):
    bs = 16 if model_type == "frn" else 64
    with torch.no_grad():
        main_feats = torch.cat([model(b.to(DEVICE)).cpu() for b in x_tensor.split(bs)], dim=0)
        flip_feats = None
        if use_flip:
            flip_feats = torch.cat([model(b.flip(-1).to(DEVICE)).cpu() for b in x_tensor.split(bs)], dim=0)
    return main_feats, flip_feats


def _seg_fs_readiness(model_type: str) -> Tuple[bool, str]:
    mt = "frn" if model_type == "frn" else "resnet18"
    key = "bird_fewshot_seg_frn" if mt == "frn" else "bird_fewshot_seg_resnet18"
    spec = SPECS_BY_KEY[key]
    if mt == "frn" and not _pkg_ok("easyfsl"):
        return False, "Package 'easyfsl' is not installed (run: pip install --no-deps easyfsl)."
    if REGISTRY.get_path(key) is None:
        return False, f"Drop Member 5 checkpoint at '{spec.expected_drop_path}' to activate."
    return True, ""


def _get_or_build_custom_seg_bank(
    support_dir: str,
    model_type: str = "frn",
    enhancement: str = "tight_flip",
    seg_arch: str = "segformer",
    max_shots: int = 5,
) -> Dict[str, Any]:
    mt = "frn" if model_type == "frn" else "resnet18"
    sa = "unet" if "unet" in str(seg_arch or "").lower() else "segformer"
    shots = max(1, int(max_shots or 5))
    bank_key = "bird_bank_seg_frn" if mt == "frn" else "bird_bank_seg_resnet18"
    if _is_default_bird_support_dir(support_dir) and REGISTRY.get_path(bank_key) is not None:
        with _MODEL_LOCK:
            pre = _load_bank(bank_key)
        if int(pre.get("shots", 5)) == shots:
            return pre

    cache_key = f"custom_seg_bank::{support_dir}::{mt}::{sa}::{enhancement}::{shots}"
    cached = _lru_get(_LIGHT_CACHE, cache_key)
    if cached is not None:
        return cached
    sdir = Path(support_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Custom bird support directory not found: {sdir}")
    tight_crop, use_flip = ENHANCEMENT_MODES.get(enhancement, (True, True))
    with _MODEL_LOCK:
        model = _load_bird_fewshot_seg(mt)

    class_names, frn_pools, protos = [], [], []
    for d in sorted(p for p in sdir.iterdir() if p.is_dir()):
        imgs = [f for f in sorted(d.iterdir()) if f.is_file() and f.suffix.lower() in IMG_EXTS][:shots]
        if not imgs:
            continue
        tensors = []
        for f in imgs:
            img = load_rgb_pil(f)
            seg = run_segmentation(img, tta=True, seg_arch=sa)
            t, _ = _prepare_seg_fs_tensor(img, seg, tight_crop=tight_crop)
            tensors.append(t)
        x = torch.stack(tensors)
        with _MODEL_LOCK:
            main_f, flip_f = _extract_seg_fs_feats(model, mt, x, use_flip=use_flip)
        if mt == "frn":
            pool = torch.cat([main_f, flip_f], dim=0) if flip_f is not None else main_f
            frn_pools.append(pool.reshape(-1, main_f.size(-1)).half().cpu())
        else:
            embs = F.normalize(main_f + flip_f, p=2, dim=1) if flip_f is not None else main_f
            protos.append(F.normalize(embs.mean(0), p=2, dim=0).half().cpu())
        class_names.append(d.name)
    if not class_names:
        raise ValueError(f"No class subdirectories with images in {sdir}")
    bank: Dict[str, Any] = {"class_names": class_names, "shots": shots}
    if mt == "frn":
        bank["frn_pools"] = frn_pools
    else:
        bank["prototypes"] = torch.stack(protos)
    _lru_put(_LIGHT_CACHE, cache_key, bank, MAX_LIGHT_CACHE)
    return bank


def classify_bird_segmentation(
    img_pil: Image.Image,
    seg_result: Dict[str, Any],
    model_type: str = "frn",
    enhancement: str = "tight_flip",
    custom_support_dir: Optional[str] = None,
    seg_arch: str = "segformer",
    max_shots: int = 5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mt = "frn" if model_type == "frn" else "resnet18"
    label = f"{'FRN (ResNet-12)' if mt == 'frn' else 'ResNet18 ProtoNet'} (Segmented)"
    tight_crop, use_flip = ENHANCEMENT_MODES.get(enhancement, (True, True))

    ok, reason = _seg_fs_readiness(mt)
    if not ok:
        return {
            "status": "missing_weights",
            "branch": "segmentation",
            "model_used": label,
            "species": None,
            "confidence": 0.0,
            "top5": [],
            "note": reason,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    bank_key = "bird_bank_seg_frn" if mt == "frn" else "bird_bank_seg_resnet18"
    if custom_support_dir:
        bank = _get_or_build_custom_seg_bank(
            custom_support_dir, model_type=mt, enhancement=enhancement, seg_arch=seg_arch, max_shots=max_shots
        )
    else:
        if REGISTRY.get_path(bank_key) is None:
            return {
                "status": "missing_bank",
                "branch": "segmentation",
                "model_used": label,
                "species": None,
                "confidence": 0.0,
                "top5": [],
                "note": f"Build support bank: python -m app.build_bird_bank --branch seg --seg-model {mt}",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        with _MODEL_LOCK:
            bank = _load_bank(bank_key)

    q_tensor, _ = _prepare_seg_fs_tensor(img_pil, seg_result, tight_crop=tight_crop)
    with _MODEL_LOCK:
        model = _load_bird_fewshot_seg(mt)
        class_names: List[str] = list(bank["class_names"])
        main_f, flip_f = _extract_seg_fs_feats(model, mt, q_tensor.unsqueeze(0), use_flip=use_flip)
        if mt == "frn" and "frn_pools" in bank:
            q_map = main_f[:1].to(DEVICE)
            pools = [p.to(DEVICE) for p in bank["frn_pools"]]
            with torch.no_grad():
                logits = model.scores(q_map, pools)[0].cpu()
                probs = torch.softmax(logits, dim=0)
        elif "prototypes" in bank:
            embs = F.normalize(main_f + flip_f, p=2, dim=1) if flip_f is not None else main_f
            logits = bank["prototypes"].float() @ embs[0]
            probs = torch.softmax(logits * 10.0, dim=0)
        else:
            return {
                "status": "missing_bank",
                "branch": "segmentation",
                "model_used": label,
                "species": None,
                "confidence": 0.0,
                "top5": [],
                "note": f"Support bank does not contain features for '{mt}'. Rebuild via app.build_bird_bank.",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    k = min(5, len(class_names))
    top_vals, top_idxs = torch.topk(probs, k)
    top5 = [
        {"species": class_names[int(i)], "confidence": round(float(v) * 100.0, 2)}
        for v, i in zip(top_vals, top_idxs)
    ]
    return {
        "status": "ok",
        "branch": "segmentation",
        "model_used": label,
        "species": top5[0]["species"],
        "confidence": top5[0]["confidence"],
        "top5": top5,
        "note": seg_result.get("fallback_note"),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def match_bird_segmentation(
    anchor_pil: Image.Image,
    candidates: List[Tuple[str, Image.Image]],
    model_type: str = "frn",
    enhancement: str = "tight_flip",
    seg_arch: str = "segformer",
    threshold: Optional[float] = None,
    anchor_label: str = "Anchor",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mt = "frn" if model_type == "frn" else "resnet18"
    sa = "unet" if "unet" in str(seg_arch or "").lower() else "segformer"
    label = f"{'FRN (ResNet-12)' if mt == 'frn' else 'ResNet18 ProtoNet'} ({'U-Net' if sa == 'unet' else 'SegFormer'})"
    tight_crop, use_flip = ENHANCEMENT_MODES.get(enhancement, (True, True))

    ok, reason = _seg_fs_readiness(mt)
    if not ok:
        return {
            "status": "missing_weights",
            "branch": "segmentation",
            "model_used": label,
            "verdict": "unavailable",
            "best_match": None,
            "threshold": threshold if threshold is not None else 0.55,
            "ranked": [],
            "pairwise_matrix": None,
            "note": reason,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    all_imgs = [anchor_pil] + [im for _, im in candidates]
    tensors, previews = [], []
    for im in all_imgs:
        seg = run_segmentation(im, tta=True, seg_arch=sa)
        t, mp = _prepare_seg_fs_tensor(im, seg, tight_crop=tight_crop)
        tensors.append(t)
        previews.append(mp)
    x_all = torch.stack(tensors)
    n_all = len(all_imgs)
    matrix_labels = [anchor_label] + [name for name, _ in candidates]

    with _MODEL_LOCK:
        model = _load_bird_fewshot_seg(mt)
        main_f, flip_f = _extract_seg_fs_feats(model, mt, x_all, use_flip=use_flip)
        if mt == "frn":
            pools = []
            for i in range(n_all):
                if flip_f is not None:
                    pool = torch.cat([main_f[i : i + 1], flip_f[i : i + 1]], dim=0).reshape(-1, main_f.size(-1))
                else:
                    pool = main_f[i : i + 1].reshape(-1, main_f.size(-1))
                pools.append(pool.to(DEVICE))
            with torch.no_grad():
                logits_anchor = model.scores(main_f[:1].to(DEVICE), pools[1:])[0].cpu()
                scores = torch.softmax(logits_anchor, dim=0).tolist()
                # Pairwise FRN matrix (each row softmax over off-diagonal, 1.0 on diagonal)
                pw_rows = []
                for r in range(n_all):
                    row_logits = model.scores(main_f[r : r + 1].to(DEVICE), pools)[0].cpu()
                    row_probs = torch.softmax(row_logits, dim=0)
                    row_max = float(row_probs.max()) if float(row_probs.max()) > 0 else 1.0
                    vals = [round(float(v) / row_max, 4) for v in row_probs]
                    vals[r] = 1.0
                    pw_rows.append(vals)
            default_thr = round(1.0 / max(1, len(candidates)) * 1.25, 2)
            metric_name = "FRN Relative Similarity"
        else:
            embs = F.normalize(main_f + flip_f, p=2, dim=1) if flip_f is not None else main_f
            scores = (embs[1:] @ embs[0]).tolist()
            pw = (embs @ embs.T).clamp(-1.0, 1.0)
            pw_rows = [[round(float(v), 4) for v in row] for row in pw]
            default_thr = 0.55
            metric_name = "Cosine Similarity"

    thr = float(default_thr if threshold is None else threshold)
    ranked = []
    for (name, orig_img), sc, prev in zip(candidates, scores, previews[1:]):
        category = Path(name).parent.name if "/" in name or "\\" in name else Path(name).stem
        ranked.append({
            "filename": name,
            "category": category,
            "similarity": round(float(sc), 4),
            "preview_b64": pil_to_data_url(prev, max_side=360, fmt="PNG"),
            "orig_preview_b64": pil_to_data_url(orig_img, max_side=180, fmt="JPEG", quality=78),
            "is_match": False,
        })
    ranked.sort(key=lambda r: r["similarity"], reverse=True)
    best = ranked[0] if ranked else None
    matched = bool(best and best["similarity"] >= thr)
    if matched and best is not None:
        best["is_match"] = True

    return {
        "status": "ok",
        "branch": "segmentation",
        "model_used": label,
        "verdict": "match" if matched else "no match",
        "best_match": best["filename"] if matched and best else None,
        "best_category": best["category"] if matched and best else "no match",
        "best_similarity": best["similarity"] if best else 0.0,
        "threshold": round(thr, 3),
        "anchor_label": anchor_label,
        "anchor_preview_b64": pil_to_data_url(previews[0], max_side=360, fmt="PNG"),
        "ranked": ranked,
        "pairwise_matrix": {
            "labels": matrix_labels,
            "values": pw_rows,
            "metric": metric_name,
            "vmin": 0.0,
            "vmax": 1.0,
        },
        "note": None,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def save_match_result(output_dir: Path, anchor_name: str, results: Dict[str, Any], threshold: float) -> Path:
    """Save Individual Unseen-Bird Test verdict, details, summary JSON, and cropped/masked PNGs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    thr = float(threshold)
    lines = [f"Anchor: {anchor_name}", f"Threshold: {thr:.3f}", ""]
    primary_verdict = "no match"

    json_dump: Dict[str, Any] = {"anchor": anchor_name, "threshold": thr, "branches": {}}
    for branch, r in results.items():
        if r.get("status") != "ok":
            lines.append(f"[{branch.upper()}] unavailable — {r.get('note', '')}")
            json_dump["branches"][branch] = r
            continue

        ranked = r.get("ranked") or []
        best = ranked[0] if ranked else None
        best_sim = float(best["similarity"]) if best is not None else float(r.get("best_similarity") or 0.0)
        matched = bool(best is not None and best_sim >= thr)
        best_match = best["filename"] if matched and best is not None else None
        best_cat = best.get("category") or Path(best["filename"]).stem if matched and best is not None else "no match"
        verdict = best_cat if matched else "no match"

        if branch == "segmentation" or primary_verdict == "no match":
            primary_verdict = verdict
        lines.append(f"[{branch.upper()}] {r.get('model_used')}")
        lines.append(f"  Verdict   : {verdict} (best_match={best_match}, score={best_sim:.4f})")
        lines.append(f"  Latency   : {r.get('latency_ms', 0)} ms")
        lines.append("  Ranked:")
        for rank_i, c in enumerate(ranked, start=1):
            lines.append(f"    {rank_i}. {c['filename']}  sim={c['similarity']:.4f}")
        lines.append("")

        # Save clean JSON without giant base64 strings, synchronized with active threshold
        slim = {k: v for k, v in r.items() if k not in ("anchor_preview_b64",)}
        slim["threshold"] = round(thr, 3)
        slim["verdict"] = "match" if matched else "no match"
        slim["best_match"] = best_match
        slim["best_category"] = best_cat
        slim["best_similarity"] = round(best_sim, 4)
        slim["ranked"] = [
            {**{k: v for k, v in c.items() if k != "preview_b64"}, "is_match": (idx == 0 and matched)}
            for idx, c in enumerate(ranked)
        ]
        json_dump["branches"][branch] = slim

        # Save preview images if present
        if r.get("anchor_preview_b64"):
            b64_data = r["anchor_preview_b64"].split(",", 1)[1]
            (out / f"{branch}_anchor.png").write_bytes(base64.b64decode(b64_data))
        for idx, c in enumerate(r.get("ranked", [])[:12], start=1):
            if c.get("preview_b64"):
                b64_data = c["preview_b64"].split(",", 1)[1]
                stem = Path(c["filename"]).stem
                ext = "png" if "image/png" in c["preview_b64"] else "jpg"
                (out / f"{branch}_rank{idx}_{stem}.{ext}").write_bytes(base64.b64decode(b64_data))

    (out / "result.txt").write_text(f"{primary_verdict}\n", encoding="utf-8")
    (out / "details.txt").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(json_dump, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Stage 3C — Cat & Dog Breed Recognition (Member 6)
# ---------------------------------------------------------------------------

def _predict_cat_dog_probs(arch: str, animal_cap: str, mode: str, pil_img: Image.Image, use_tta: bool):
    model, tfm, class_names, img_size, _ = _load_cat_dog(arch, animal_cap, mode)
    tensor = tfm(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=IS_CUDA):
        if use_tta:
            m = int(img_size * 0.05)
            zoomed = F.interpolate(
                tensor[:, :, m:-m, m:-m],
                size=(img_size, img_size),
                mode="bilinear",
                align_corners=False,
            )
            outputs = (
                model(tensor)
                + model(torch.flip(tensor, dims=[3]))
                + model(zoomed)
                + model(torch.flip(zoomed, dims=[3]))
            ) / 4
        else:
            outputs = model(tensor)
        probs = torch.softmax(outputs.float(), dim=1)[0].cpu().numpy()
    return probs, class_names


def run_cat_dog_recognition(
    img_pil: Image.Image,
    animal: str,
    seg_result: Optional[Dict[str, Any]] = None,
    mode: str = "segmented",
    arch: str = "auto",
    use_tta: Optional[bool] = None,
    eva_weight: float = 0.5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    animal_cap = "Cats" if animal.lower().startswith("cat") else "Dogs"
    req_mode = "original" if str(mode).lower().startswith("orig") else "segmented"
    mode_used = req_mode
    input_pil = img_pil
    notes: List[str] = []

    if req_mode == "segmented":
        if seg_result is None or seg_result.get("status") == "skipped":
            mode_used = "original"
            input_pil = img_pil
        elif seg_result.get("status") != "ok":
            mode_used = "original"
            input_pil = img_pil
            notes.append("SegFormer unavailable — used original-image model.")
        else:
            seg_arr = np.asarray(seg_result["masked_pil"])
            if seg_arr.size == 0 or seg_arr.max() == 0:
                mode_used = "original"
                input_pil = img_pil
                notes.append("Segmented mask was empty — fell back to original-image model.")
            else:
                input_pil = seg_result["masked_pil"]

    tta_enabled = IS_CUDA if use_tta is None else bool(use_tta)
    req_arch = (arch or "auto").strip().lower()
    if req_arch == "auto":
        req_arch = "ensemble" if IS_CUDA else "convnext"

    has_cn = REGISTRY.get_path(f"cat_dog_convnext_{animal_cap}_{mode_used}") is not None
    has_eva = REGISTRY.get_path(f"cat_dog_eva_{animal_cap}_{mode_used}") is not None

    if not has_cn and not has_eva and mode_used == "segmented":
        alt_cn = REGISTRY.get_path(f"cat_dog_convnext_{animal_cap}_original") is not None
        alt_eva = REGISTRY.get_path(f"cat_dog_eva_{animal_cap}_original") is not None
        if alt_cn or alt_eva:
            mode_used = "original"
            input_pil = img_pil
            has_cn, has_eva = alt_cn, alt_eva
            notes.append("Segmented checkpoint unavailable — fell back to original-image checkpoint.")

    if not has_cn and not has_eva:
        return {
            "status": "missing_weights",
            "breed": None,
            "confidence": 0.0,
            "top5": [],
            "mode_used": mode_used,
            "arch_used": "none",
            "tta_used": tta_enabled,
            "note": f"No {animal_cap} ({mode_used}) checkpoints found.",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    with _MODEL_LOCK:
        if req_arch == "ensemble":
            if has_cn and has_eva:
                p_cn, c_cn = _predict_cat_dog_probs("convnext", animal_cap, mode_used, input_pil, tta_enabled)
                p_eva, c_eva = _predict_cat_dog_probs("eva", animal_cap, mode_used, input_pil, tta_enabled)
                if c_cn != c_eva:
                    raise ValueError("Class order mismatch between ConvNeXt V2 and EVA-02 checkpoints.")
                probs = (1.0 - eva_weight) * p_cn + eva_weight * p_eva
                class_names = c_cn
                arch_used = "Ensemble (ConvNeXt V2-Base + EVA-02 Large)"
            elif has_cn:
                probs, class_names = _predict_cat_dog_probs("convnext", animal_cap, mode_used, input_pil, tta_enabled)
                arch_used = "ConvNeXt V2-Base (384)"
                notes.append("EVA-02 Large missing — ran ConvNeXt V2-Base alone.")
            else:
                probs, class_names = _predict_cat_dog_probs("eva", animal_cap, mode_used, input_pil, tta_enabled)
                arch_used = "EVA-02 Large (448)"
                notes.append("ConvNeXt V2-Base missing — ran EVA-02 Large alone.")
        elif req_arch == "eva":
            if has_eva:
                probs, class_names = _predict_cat_dog_probs("eva", animal_cap, mode_used, input_pil, tta_enabled)
                arch_used = "EVA-02 Large (448)"
            else:
                probs, class_names = _predict_cat_dog_probs("convnext", animal_cap, mode_used, input_pil, tta_enabled)
                arch_used = "ConvNeXt V2-Base (384)"
                notes.append("EVA-02 Large missing — fell back to ConvNeXt V2-Base.")
        else:
            if has_cn:
                probs, class_names = _predict_cat_dog_probs("convnext", animal_cap, mode_used, input_pil, tta_enabled)
                arch_used = "ConvNeXt V2-Base (384)"
            else:
                probs, class_names = _predict_cat_dog_probs("eva", animal_cap, mode_used, input_pil, tta_enabled)
                arch_used = "EVA-02 Large (448)"
                notes.append("ConvNeXt V2-Base missing — fell back to EVA-02 Large.")

    order = np.argsort(probs)[::-1]
    k = min(5, len(class_names))
    top5 = [
        {"breed": class_names[int(i)], "confidence": round(float(probs[int(i)]) * 100.0, 2)}
        for i in order[:k]
    ]
    return {
        "status": "ok",
        "breed": top5[0]["breed"],
        "confidence": top5[0]["confidence"],
        "top5": top5,
        "mode_used": mode_used,
        "arch_used": arch_used,
        "tta_used": tta_enabled,
        "note": " ".join(notes) if notes else None,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------------------
# Deliverables, Saving & Unified Streaming Orchestrator
# ---------------------------------------------------------------------------

def _format_details_txt(filename: str, parent: Dict[str, Any], stage2: Dict[str, Any], stage3: Dict[str, Any], total_ms: float) -> str:
    lines = [
        f"Image: {filename}",
        f"Device: {DEVICE}",
        "",
        "=== Stage 1 — Parent Classification ===",
        f"Model  : {parent.get('model_used')}",
        f"Output : {parent.get('label')} ({parent.get('confidence', 0):.2f}%)",
        f"Probs  : {parent.get('probs')}",
        f"Time   : {parent.get('latency_ms', 0):.1f} ms",
    ]
    if parent.get("fallback_note"):
        lines.append(f"Note   : {parent['fallback_note']}")

    lines.append("")
    lines.append("=== Stage 2 — Localization & Segmentation ===")
    if "detection" in stage2:
        d = stage2["detection"]
        if d.get("status") == "skipped":
            lines.append("Detection    : SKIPPED (disabled)")
        else:
            b0 = d["boxes"][0] if d.get("boxes") else None
            b_txt = f"{len(d.get('boxes', []))} box(es), top conf={b0['confidence']:.4f} xyxy={b0['xyxy']}" if b0 else "none"
            lines.append(f"Detection    : {d.get('model_used')} | {b_txt} | strategy={d.get('strategy')} | {d.get('latency_ms', 0):.1f} ms")
    if "segmentation" in stage2:
        s = stage2["segmentation"]
        if s.get("status") == "skipped":
            lines.append("Segmentation : SKIPPED (original-image mode selected)")
        else:
            lines.append(f"Segmentation : {s.get('model_used')} | fg={s.get('fg_ratio', 0):.1f}% | status={s.get('status')} | {s.get('latency_ms', 0):.1f} ms")
            if s.get("fallback_note"):
                lines.append(f"  Note: {s['fallback_note']}")

    lines.append("")
    lines.append("=== Stage 3 — Species & Breed Recognition ===")
    if stage3.get("type") == "bird":
        for label, key in (("Detection Branch (Member 4)", "detection_branch"), ("Segmentation Branch (Member 5)", "segmentation_branch")):
            b = stage3.get(key) or {}
            if b.get("status") == "skipped":
                lines.append(f"{label}: SKIPPED")
            elif b.get("status") == "ok":
                lines.append(f"{label}: {b.get('model_used')} -> {b.get('species')} ({b.get('confidence', 0):.2f}%) | {b.get('latency_ms', 0):.1f} ms")
                top_str = ", ".join(f"{t['species']} ({t['confidence']:.1f}%)" for t in b.get("top5", []))
                lines.append(f"  Top-5: {top_str}")
            else:
                lines.append(f"{label}: {b.get('status')} — {b.get('note')}")
    elif stage3.get("type") == "cat_dog":
        r = stage3.get("recognition") or {}
        if r.get("status") == "ok":
            lines.append(f"Cat/Dog Model: {r.get('arch_used')} | mode={r.get('mode_used')} | tta={r.get('tta_used')} | {r.get('latency_ms', 0):.1f} ms")
            lines.append(f"Output       : {r.get('breed')} ({r.get('confidence', 0):.2f}%)")
            top_str = ", ".join(f"{t['breed']} ({t['confidence']:.1f}%)" for t in r.get("top5", []))
            lines.append(f"Top-5        : {top_str}")
            if r.get("note"):
                lines.append(f"Note         : {r['note']}")
        else:
            lines.append(f"Cat/Dog Model: {r.get('status')} — {r.get('note')}")

    lines.append("")
    lines.append(f"Total Time: {total_ms:.1f} ms")
    return "\n".join(lines) + "\n"


def build_exam_files_for_result(
    stem: str,
    parent_label: str,
    subclass: str,
    details_txt: str,
    artifacts: Dict[str, bytes],
) -> Dict[str, bytes]:
    """Build exact exam-compliant deliverables: strictly 2-line <stem>.txt + details + images."""
    files: Dict[str, bytes] = {
        f"{stem}.txt": f"{parent_label.title()}\n{subclass}\n".encode("utf-8"),
        f"{stem}_details.txt": details_txt.encode("utf-8"),
    }
    if "bbox_png" in artifacts:
        files[f"{stem}_bbox.png"] = artifacts["bbox_png"]
    if "mask_rgb_png" in artifacts:
        files[f"{stem}_mask.png"] = artifacts["mask_rgb_png"]
    if "mask_overlay_png" in artifacts:
        files[f"{stem}_mask_overlay.png"] = artifacts["mask_overlay_png"]
    if "mask_ids_png" in artifacts:
        files[f"{stem}_mask_ids.png"] = artifacts["mask_ids_png"]
    return files


def save_exam_folder(output_dir: Path, folder_name: str, exam_files: Dict[str, bytes]) -> Path:
    sub = Path(output_dir) / folder_name
    sub.mkdir(parents=True, exist_ok=True)
    for rel_name, data in exam_files.items():
        (sub / rel_name).write_bytes(data)
    return sub


def build_zip_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def run_integrated_pipeline_stream(
    image_bytes: bytes,
    filename: str = "image.jpg",
    options: Optional[Dict[str, Any]] = None,
) -> Generator[Dict[str, Any], None, None]:
    """Yield live stage events ('stage1', 'stage2', 'stage3', 'complete')."""
    opts = options or {}
    t_start = time.perf_counter()
    img_pil = load_rgb_pil(image_bytes)
    stem = Path(filename).stem or "sample"

    stage1_model = str(opts.get("stage1_model", "convnext"))
    detector_key = str(opts.get("detector_model", "yolo11m"))
    seg_arch = str(opts.get("seg_arch", "segformer"))
    bird_det_enabled = bool(opts.get("bird_det_enabled", True))
    bird_seg_enabled = bool(opts.get("bird_seg_enabled", True))
    if not bird_det_enabled and not bird_seg_enabled:
        bird_seg_enabled = True  # Guard: at least one bird branch must stay active
    bird_primary = str(opts.get("bird_primary", "seg")).lower()
    if bird_primary not in ("seg", "det"):
        bird_primary = "seg"
    bird_det_model = str(opts.get("bird_det_model", "resnet34"))
    bird_seg_model = str(opts.get("bird_seg_model", "frn"))
    bird_enhancement = str(opts.get("bird_enhancement", "tight_flip"))
    bird_shots = max(1, int(opts.get("bird_shots") or 5))
    custom_support = (opts.get("custom_bird_support_dir") or "").strip() or None
    seg_tta = bool(opts.get("seg_tta", True))
    include_images = bool(opts.get("include_images", True))

    cat_dog_seg_enabled = bool(opts.get("cat_dog_seg_enabled", True))
    cat_dog_arch = str(opts.get("cat_dog_arch", "auto"))
    cat_dog_tta_raw = opts.get("cat_dog_tta", None)
    cat_dog_tta = None if cat_dog_tta_raw in (None, "", "auto") else bool(cat_dog_tta_raw)

    # --- STAGE 1 ---
    parent = run_stage1(img_pil, model_mode=stage1_model)
    parent_label = parent["label"] or "unknown"
    yield {"event": "stage1", "data": parent}

    original_b64 = pil_to_data_url(img_pil, max_side=800, fmt="JPEG", quality=86) if include_images else None
    artifacts: Dict[str, bytes] = {}
    stage2: Dict[str, Any] = {}
    stage3: Dict[str, Any] = {}
    stage2_metrics: Dict[str, Any] = {}
    summary_notes: List[str] = []
    if parent.get("fallback_note"):
        summary_notes.append(parent["fallback_note"])

    subclass = "pending"
    verdict_conf = parent["confidence"]
    bird_det_pred = None
    bird_seg_pred = None
    bird_branches_agree: Optional[bool] = None
    latencies: Dict[str, float] = {
        "stage1_ms": float(parent.get("latency_ms", 0.0)),
        "detection_ms": 0.0,
        "segmentation_ms": 0.0,
        "recognition_ms": 0.0,
    }

    # --- STAGE 2 & 3 ---
    if parent_label == "bird":
        det_res: Optional[Dict[str, Any]] = None
        seg_res: Optional[Dict[str, Any]] = None

        if bird_det_enabled:
            det_res = run_bird_detection(img_pil, model_key=detector_key)
            latencies["detection_ms"] = float(det_res.get("latency_ms", 0.0))
            if det_res.get("fallback_note"):
                summary_notes.append(det_res["fallback_note"])
            artifacts["bbox_png"] = pil_to_png_bytes(det_res["vis_pil"])
            stage2["detection"] = {
                "status": det_res["status"],
                "model_used": det_res["model_used"],
                "boxes": det_res["boxes"],
                "strategy": det_res["strategy"],
                "vis_b64": pil_to_data_url(det_res["vis_pil"], max_side=800, fmt="JPEG", quality=86) if include_images else None,
                "crop_b64": pil_to_data_url(det_res["top_crop_pil"], max_side=512, fmt="JPEG", quality=88) if include_images else None,
                "fallback_note": det_res["fallback_note"],
                "latency_ms": det_res["latency_ms"],
            }
            b0 = det_res["boxes"][0] if det_res["boxes"] else None
            stage2_metrics["detection"] = {
                "status": det_res["status"],
                "model_used": det_res["model_used"],
                "num_boxes": len(det_res["boxes"]),
                "top_conf": b0["confidence"] if b0 else 0.0,
                "strategy": det_res["strategy"],
                "latency_ms": det_res["latency_ms"],
            }
        else:
            stage2["detection"] = {"status": "skipped", "model_used": "Skipped", "boxes": [], "latency_ms": 0.0}
            stage2_metrics["detection"] = {"status": "skipped", "latency_ms": 0.0}

        if bird_seg_enabled:
            top_box = det_res["boxes"][0]["xyxy"] if (det_res and det_res["boxes"]) else None
            seg_res = run_segmentation(
                img_pil, tta=seg_tta, seg_arch=seg_arch, fallback_box=top_box, fallback_class_id=BIRD_CLASS_ID
            )
            latencies["segmentation_ms"] = float(seg_res.get("latency_ms", 0.0))
            if seg_res.get("fallback_note"):
                summary_notes.append(seg_res["fallback_note"])
            artifacts["mask_rgb_png"] = pil_to_png_bytes(seg_res["masked_pil"])
            artifacts["mask_overlay_png"] = pil_to_png_bytes(seg_res["overlay_pil"])
            artifacts["mask_ids_png"] = pil_to_png_bytes(Image.fromarray(seg_res["mask_ids"]))
            stage2["segmentation"] = {
                "status": seg_res["status"],
                "arch_used": seg_res.get("arch_used"),
                "model_used": seg_res["model_used"],
                "dominant_class": seg_res.get("dominant_class", "bird"),
                "fg_ratio": seg_res["fg_ratio"],
                "masked_b64": pil_to_data_url(seg_res["masked_pil"], max_side=800, fmt="JPEG", quality=86) if include_images else None,
                "overlay_b64": pil_to_data_url(seg_res["overlay_pil"], max_side=800, fmt="JPEG", quality=86) if include_images else None,
                "silhouette_b64": pil_to_data_url(seg_res["silhouette_pil"], max_side=512, fmt="PNG") if include_images else None,
                "fallback_note": seg_res["fallback_note"],
                "latency_ms": seg_res["latency_ms"],
            }
            stage2_metrics["segmentation"] = {
                "status": seg_res["status"],
                "arch_used": seg_res.get("arch_used"),
                "model_used": seg_res["model_used"],
                "dominant_class": seg_res.get("dominant_class", "bird"),
                "fg_ratio": seg_res["fg_ratio"],
                "latency_ms": seg_res["latency_ms"],
            }
        else:
            stage2["segmentation"] = {"status": "skipped", "model_used": "Skipped", "fg_ratio": 0.0, "latency_ms": 0.0}
            stage2_metrics["segmentation"] = {"status": "skipped", "latency_ms": 0.0}

        yield {"event": "stage2", "data": stage2_metrics}

        # Stage 3A & 3B
        if bird_det_enabled and det_res is not None:
            fs_det = classify_bird_detection(
                det_res["top_crop_pil"],
                custom_support_dir=custom_support,
                detector_key=detector_key,
                det_model=bird_det_model,
                max_shots=bird_shots,
            )
        else:
            fs_det = {"status": "skipped", "branch": "detection", "model_used": "Skipped", "species": None, "confidence": 0.0, "similarity": 0.0, "top5": [], "latency_ms": 0.0}

        if bird_seg_enabled and seg_res is not None:
            fs_seg = classify_bird_segmentation(
                img_pil,
                seg_res,
                model_type=bird_seg_model,
                enhancement=bird_enhancement,
                custom_support_dir=custom_support,
                seg_arch=seg_arch,
                max_shots=bird_shots,
            )
        else:
            fs_seg = {"status": "skipped", "branch": "segmentation", "model_used": "Skipped", "species": None, "confidence": 0.0, "top5": [], "latency_ms": 0.0}

        latencies["recognition_ms"] = float(fs_det.get("latency_ms", 0.0)) + float(fs_seg.get("latency_ms", 0.0))
        if fs_det.get("status") == "ok":
            bird_det_pred = fs_det["species"]
        if fs_seg.get("status") == "ok":
            bird_seg_pred = fs_seg["species"]
        if bird_det_pred and bird_seg_pred:
            bird_branches_agree = bird_det_pred.lower() == bird_seg_pred.lower()

        primary_choice = fs_seg if bird_primary == "seg" else fs_det
        secondary_choice = fs_det if bird_primary == "seg" else fs_seg
        if primary_choice.get("status") == "ok":
            subclass = primary_choice["species"]
            verdict_conf = primary_choice["confidence"]
        elif secondary_choice.get("status") == "ok":
            subclass = secondary_choice["species"]
            verdict_conf = secondary_choice["confidence"]
        else:
            subclass = "Unknown_Bird"

        stage3 = {
            "type": "bird",
            "primary_branch": bird_primary,
            "branches_agree": bird_branches_agree,
            "detection_branch": fs_det,
            "segmentation_branch": fs_seg,
        }
        yield {
            "event": "stage3",
            "data": {
                "type": "bird",
                "primary_branch": bird_primary,
                "branches_agree": bird_branches_agree,
                "detection_branch": {k: v for k, v in fs_det.items() if k != "top5"},
                "segmentation_branch": {k: v for k, v in fs_seg.items() if k != "top5"},
            },
        }

    elif parent_label in ("cat", "dog"):
        seg_res = None
        if cat_dog_seg_enabled:
            seg_cid = 2 if parent_label == "cat" else 3
            seg_res = run_segmentation(
                img_pil, tta=seg_tta, seg_arch=seg_arch, fallback_box=None, fallback_class_id=seg_cid
            )
            latencies["segmentation_ms"] = float(seg_res.get("latency_ms", 0.0))
            if seg_res.get("fallback_note"):
                summary_notes.append(seg_res["fallback_note"])
            artifacts["mask_rgb_png"] = pil_to_png_bytes(seg_res["masked_pil"])
            artifacts["mask_overlay_png"] = pil_to_png_bytes(seg_res["overlay_pil"])
            artifacts["mask_ids_png"] = pil_to_png_bytes(Image.fromarray(seg_res["mask_ids"]))
            stage2["segmentation"] = {
                "status": seg_res["status"],
                "arch_used": seg_res.get("arch_used"),
                "model_used": seg_res["model_used"],
                "dominant_class": seg_res.get("dominant_class", parent_label),
                "fg_ratio": seg_res["fg_ratio"],
                "masked_b64": pil_to_data_url(seg_res["masked_pil"], max_side=800, fmt="JPEG", quality=86) if include_images else None,
                "overlay_b64": pil_to_data_url(seg_res["overlay_pil"], max_side=800, fmt="JPEG", quality=86) if include_images else None,
                "silhouette_b64": pil_to_data_url(seg_res["silhouette_pil"], max_side=512, fmt="PNG") if include_images else None,
                "fallback_note": seg_res["fallback_note"],
                "latency_ms": seg_res["latency_ms"],
            }
            stage2_metrics["segmentation"] = {
                "status": seg_res["status"],
                "arch_used": seg_res.get("arch_used"),
                "model_used": seg_res["model_used"],
                "dominant_class": seg_res.get("dominant_class", parent_label),
                "fg_ratio": seg_res["fg_ratio"],
                "latency_ms": seg_res["latency_ms"],
            }
            cd_mode = "segmented"
        else:
            seg_res = {"status": "skipped"}
            stage2["segmentation"] = {"status": "skipped", "model_used": "Skipped (Original bypass)", "fg_ratio": 0.0, "latency_ms": 0.0}
            stage2_metrics["segmentation"] = {"status": "skipped", "model_used": "Skipped (Original bypass)", "latency_ms": 0.0}
            cd_mode = "original"

        yield {"event": "stage2", "data": stage2_metrics}

        rec = run_cat_dog_recognition(
            img_pil,
            animal=parent_label,
            seg_result=seg_res,
            mode=cd_mode,
            arch=cat_dog_arch,
            use_tta=cat_dog_tta,
        )
        latencies["recognition_ms"] = float(rec.get("latency_ms", 0.0))
        if rec.get("note"):
            summary_notes.append(rec["note"])
        if rec["status"] == "ok":
            subclass = rec["breed"]
            verdict_conf = rec["confidence"]
        else:
            subclass = f"Pending_{parent_label}"

        stage3 = {"type": "cat_dog", "recognition": rec}
        yield {
            "event": "stage3",
            "data": {
                "type": "cat_dog",
                "recognition": {k: v for k, v in rec.items() if k != "top5"},
            },
        }
    else:
        yield {"event": "stage2", "data": {}}
        yield {"event": "stage3", "data": {"type": "unknown"}}

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    details_txt = _format_details_txt(filename, parent, stage2, stage3, total_ms)
    txt_content = f"{parent_label.title()}\n{subclass}\n"
    exam_files = build_exam_files_for_result(stem, parent_label, subclass, details_txt, artifacts)

    payload: Dict[str, Any] = {
        "filename": filename,
        "image_size": [img_pil.width, img_pil.height],
        "original_b64": original_b64,
        "parent": parent,
        "stage2": stage2,
        "stage3": stage3,
        "verdict": {
            "parent": parent_label.title(),
            "subclass": subclass,
            "subclass_pretty": pretty_label(subclass),
            "confidence": verdict_conf,
        },
        "bird_det_pred": bird_det_pred,
        "bird_seg_pred": bird_seg_pred,
        "bird_branches_agree": bird_branches_agree,
        "txt_content": txt_content,
        "details_txt": details_txt,
        "notes": summary_notes,
        "latencies": latencies,
        "total_ms": total_ms,
        "device": str(DEVICE),
    }
    yield {"event": "complete", "payload": payload, "exam_files": exam_files}


def run_integrated_pipeline(
    image_bytes: bytes,
    filename: str = "image.jpg",
    options: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    for evt in run_integrated_pipeline_stream(image_bytes, filename=filename, options=options):
        if evt["event"] == "complete":
            return evt["payload"], evt["exam_files"]
    raise RuntimeError("Pipeline terminated without completing.")
