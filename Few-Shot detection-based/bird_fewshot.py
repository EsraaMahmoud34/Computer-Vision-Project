"""
Member 4 — Bird Few-Shot Recognition Interface (Detection-Based, From Scratch)
==============================================================================
Supports BOTH trained experiments using Member 3's YOLO11m bird detector:

  1. ResNet18 (Original / Baseline — Single-Stage Episodic ProtoNet):
       weights/final_bird_fewshot_model.pth
       -> 224x224, threshold=0.55

  2. ResNet34 (Experiment 1 — 2-Stage Cosine + ProtoNet, GeM + BNNeck):
       another experiement/expirement1/bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth
       -> 256x256, Flip-TTA + SimpleShot Mean Centering (power=1.0), threshold=0.105

Usage:
    from bird_fewshot import (
        recognize_bird,            # unified (defaults to winning "resnet34")
        recognize_bird_resnet34,   # Experiment 1 alone (ResNet34 + GeM + Flip-TTA + SimpleShot)
        recognize_bird_resnet18,   # Original baseline alone (ResNet18 ProtoNet)
        get_bird_embedding,        # single-image embedding helper for custom test scripts
    )

    res = recognize_bird_resnet34("anchor.jpg", ["cand1.jpg", "cand2.jpg", ...])
    # -> {"match": "...", "category": "...", "similarity": 0.42, "threshold": 0.105, "model": "resnet34", "scores": [...]}
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import functional as TF
from ultralytics import YOLO

_HERE = Path(__file__).resolve().parent

# Weight paths (relative to this folder — no hardcoded machine/Kaggle paths)
RESNET18_WEIGHTS = _HERE / "weights" / "final_bird_fewshot_model.pth"
RESNET34_WEIGHTS = (
    _HERE
    / "another experiement"
    / "expirement1"
    / "bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth"
)
YOLO_WEIGHTS = _HERE.parent / "bird_detection" / "weights" / "yolov11" / "best.pt"  # Member 3's detector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ImageInput = Union[str, Path, Image.Image, np.ndarray]


# ------------------------------------------------------------------------------
# Architecture definitions (100% from scratch — weights=None)
# ------------------------------------------------------------------------------
class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return F.avg_pool2d(x.clamp(min=self.eps).pow(p), (x.size(-2), x.size(-1))).pow(1.0 / p)


class ScratchBirdEmbedder(nn.Module):
    """Experiment 1 backbone: ResNet34 (weights=None) + GeM pooling + BNNeck."""

    def __init__(self, backbone_name: str = "resnet34", drop_rate: float = 0.0):
        super().__init__()
        net = getattr(torchvision.models, backbone_name)(weights=None)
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
        return self.dropout(feat)


# ------------------------------------------------------------------------------
# Lazy-loaded cached models
# ------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _load_yolo(yolo_weights: str) -> YOLO:
    path = Path(yolo_weights)
    if not path.exists():
        raise FileNotFoundError(f"YOLO11m detector weights not found: {path}")
    return YOLO(str(path))


@lru_cache(maxsize=None)
def _load_resnet18(fewshot_weights: str):
    path = Path(fewshot_weights)
    if not path.exists():
        raise FileNotFoundError(f"ResNet18 few-shot weights not found: {path}")

    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model = getattr(torchvision.models, ckpt["backbone"])(weights=None)
    model.fc = nn.Identity()
    state = {k.removeprefix("backbone."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model.to(DEVICE).eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=ckpt["norm_mean"], std=ckpt["norm_std"]),
    ])
    return model, transform, int(ckpt["image_size"]), float(ckpt["threshold"])


@lru_cache(maxsize=None)
def _load_resnet34(fewshot_weights: str):
    path = Path(fewshot_weights)
    if not path.exists():
        raise FileNotFoundError(f"ResNet34 few-shot weights not found: {path}")

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = ScratchBirdEmbedder(backbone_name=ckpt["backbone"], drop_rate=0.0)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=ckpt["norm_mean"], std=ckpt["norm_std"]),
    ])
    mean_vec = ckpt.get("train_mean_embedding_tta", None)
    if mean_vec is not None:
        mean_vec = mean_vec.float().view(1, -1).cpu()
    power = float(ckpt.get("power_transform", 1.0))
    use_flip_tta = bool(ckpt.get("use_flip_tta", True))
    return model, transform, int(ckpt["image_size"]), float(ckpt["threshold"]), mean_vec, power, use_flip_tta


# ------------------------------------------------------------------------------
# Image loading, YOLO11m bird cropping & embedding extraction
# ------------------------------------------------------------------------------
def _as_rgb_pil(image: ImageInput) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            img = im.copy()
    elif isinstance(image, Image.Image):
        img = image.copy()
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"Expected (H, W, 3) or (H, W, 4) RGB array, got shape {image.shape}")
        img = Image.fromarray(image[:, :, :3].astype(np.uint8), mode="RGB")
    else:
        raise TypeError("Input must be a file path, PIL.Image, or RGB NumPy array.")

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _crop_bird(
    image: ImageInput,
    detector: Optional[YOLO],
    transform: transforms.Compose,
    size: int,
    safe_detect: bool = True,
) -> torch.Tensor:
    """Crop the most confident detected bird (with detect_bird_safe fallback), pad, and normalize."""
    pil_img = _as_rgb_pil(image)
    if detector is not None:
        w, h = pil_img.size
        bgr = np.asarray(pil_img)[:, :, ::-1].copy()

        boxes = detector.predict(bgr, conf=0.25, iou=0.45, imgsz=640, verbose=False)[0].boxes
        if safe_detect and (boxes is None or len(boxes) == 0):
            boxes = detector.predict(bgr, conf=0.05, iou=0.45, imgsz=640, verbose=False)[0].boxes
        if safe_detect and (boxes is None or len(boxes) == 0):
            boxes = detector.predict(bgr, conf=0.05, iou=0.45, imgsz=960, verbose=False)[0].boxes

        if boxes is not None and len(boxes) > 0:
            x1, y1, x2, y2 = boxes.xyxy[boxes.conf.argmax()].tolist()
            x1, y1 = int(max(0, x1)), int(max(0, y1))
            x2, y2 = int(min(w, x2)), int(min(h, y2))
            if x2 > x1 and y2 > y1:
                pil_img = pil_img.crop((x1, y1, x2, y2))

    padded = ImageOps.pad(
        pil_img, (size, size), method=Image.Resampling.LANCZOS, color=(128, 128, 128)
    )
    return transform(padded)


@torch.no_grad()
def _embed_batch_resnet18(
    model: nn.Module, batch: torch.Tensor
) -> torch.Tensor:
    feats = torch.cat([model(b.to(DEVICE)).float().cpu() for b in batch.split(64)], dim=0)
    return F.normalize(feats, dim=1)


@torch.no_grad()
def _embed_batch_resnet34(
    model: nn.Module,
    batch: torch.Tensor,
    mean_vec: Optional[torch.Tensor],
    power: float,
    use_flip_tta: bool,
) -> torch.Tensor:
    use_amp = DEVICE.type == "cuda"
    chunks = []
    for b in batch.split(64):
        b = b.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=use_amp):
            e = model(b)
            if use_flip_tta:
                e = 0.5 * (e + model(TF.hflip(b)))
        chunks.append(e.float().cpu())
    feats = torch.cat(chunks, dim=0)
    if mean_vec is not None:
        feats = feats - mean_vec
    if power != 1.0:
        feats = torch.sign(feats) * torch.abs(feats).clamp(min=1e-12).pow(power)
    return F.normalize(feats, dim=1)


def _format_match_result(
    model_tag: str,
    image_paths: Sequence[ImageInput],
    scores_tensor: torch.Tensor,
    threshold: float,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    scores = [float(s) for s in scores_tensor.tolist()]
    best_idx = int(scores_tensor.argmax().item())
    similarity = scores[best_idx]

    if similarity < threshold:
        return {
            "match": None,
            "match_index": None,
            "category": "no match",
            "similarity": similarity,
            "threshold": threshold,
            "model": model_tag,
            "scores": scores,
        }

    cand = image_paths[best_idx]
    if labels is not None:
        category = str(labels[best_idx])
    elif isinstance(cand, (str, Path)):
        category = Path(cand).parent.name
    else:
        category = f"candidate_{best_idx}"

    return {
        "match": str(cand) if isinstance(cand, (str, Path)) else None,
        "match_index": best_idx,
        "category": category,
        "similarity": similarity,
        "threshold": threshold,
        "model": model_tag,
        "scores": scores,
    }


def _run_matching(
    model_key: str,
    anchor_image: ImageInput,
    candidate_images: Sequence[ImageInput],
    fewshot_weights: Optional[Union[str, Path]] = None,
    yolo_weights: Optional[Union[str, Path]] = YOLO_WEIGHTS,
    use_detector: bool = True,
    safe_detect: bool = True,
    threshold: Optional[float] = None,
    candidate_labels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    candidates = list(candidate_images)
    if not candidates:
        raise ValueError("candidate_images is empty")
    if candidate_labels is not None and len(candidate_labels) != len(candidates):
        raise ValueError("candidate_labels must have the same length as candidate_images")

    detector = _load_yolo(str(yolo_weights)) if (use_detector and yolo_weights is not None) else None

    if model_key == "resnet18":
        w_path = str(fewshot_weights or RESNET18_WEIGHTS)
        model, transform, size, default_thr = _load_resnet18(w_path)
        batch = torch.stack([_crop_bird(p, detector, transform, size, safe_detect) for p in [anchor_image, *candidates]])
        embs = _embed_batch_resnet18(model, batch)
        used_thr = default_thr if threshold is None else float(threshold)
    elif model_key == "resnet34":
        w_path = str(fewshot_weights or RESNET34_WEIGHTS)
        model, transform, size, default_thr, mean_vec, power, use_flip_tta = _load_resnet34(w_path)
        batch = torch.stack([_crop_bird(p, detector, transform, size, safe_detect) for p in [anchor_image, *candidates]])
        embs = _embed_batch_resnet34(model, batch, mean_vec, power, use_flip_tta)
        used_thr = default_thr if threshold is None else float(threshold)
    else:
        raise ValueError(f"Unknown model={model_key!r}. Expected 'resnet34' or 'resnet18'.")

    scores = embs[1:] @ embs[0]
    return _format_match_result(model_key, candidates, scores, used_thr, labels=candidate_labels)


# ------------------------------------------------------------------------------
# Public API — both experiments + unified entry point + embedding helper
# ------------------------------------------------------------------------------
def recognize_bird_resnet18(
    anchor_path: ImageInput,
    image_paths: Sequence[ImageInput],
    fewshot_weights: Union[str, Path] = RESNET18_WEIGHTS,
    yolo_weights: Optional[Union[str, Path]] = YOLO_WEIGHTS,
    use_detector: bool = True,
    safe_detect: bool = True,
    threshold: Optional[float] = None,
    candidate_labels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Experiment 0 (Original Member 4): ResNet18 single-stage ProtoNet."""
    return _run_matching(
        "resnet18",
        anchor_path,
        image_paths,
        fewshot_weights=fewshot_weights,
        yolo_weights=yolo_weights,
        use_detector=use_detector,
        safe_detect=safe_detect,
        threshold=threshold,
        candidate_labels=candidate_labels,
    )


def recognize_bird_resnet34(
    anchor_path: ImageInput,
    image_paths: Sequence[ImageInput],
    fewshot_weights: Union[str, Path] = RESNET34_WEIGHTS,
    yolo_weights: Optional[Union[str, Path]] = YOLO_WEIGHTS,
    use_detector: bool = True,
    safe_detect: bool = True,
    threshold: Optional[float] = None,
    candidate_labels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Experiment 1 (Winning Model): ResNet34 + GeM + 2-Stage + Flip-TTA + SimpleShot."""
    return _run_matching(
        "resnet34",
        anchor_path,
        image_paths,
        fewshot_weights=fewshot_weights,
        yolo_weights=yolo_weights,
        use_detector=use_detector,
        safe_detect=safe_detect,
        threshold=threshold,
        candidate_labels=candidate_labels,
    )


def recognize_bird(
    anchor_path: ImageInput,
    image_paths: Sequence[ImageInput],
    model: str = "resnet34",
    fewshot_weights: Optional[Union[str, Path]] = None,
    yolo_weights: Optional[Union[str, Path]] = YOLO_WEIGHTS,
    use_detector: bool = True,
    safe_detect: bool = True,
    threshold: Optional[float] = None,
    candidate_labels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Unified bird few-shot recognition (defaults to winning 'resnet34', also supports 'resnet18')."""
    return _run_matching(
        model.strip().lower(),
        anchor_path,
        image_paths,
        fewshot_weights=fewshot_weights,
        yolo_weights=yolo_weights,
        use_detector=use_detector,
        safe_detect=safe_detect,
        threshold=threshold,
        candidate_labels=candidate_labels,
    )


def get_bird_embedding(
    image: ImageInput,
    model: str = "resnet34",
    fewshot_weights: Optional[Union[str, Path]] = None,
    yolo_weights: Optional[Union[str, Path]] = YOLO_WEIGHTS,
    use_detector: bool = True,
    safe_detect: bool = True,
) -> Tuple[np.ndarray, float]:
    """Return (L2-normalized embedding as 1D float32 numpy array, model's calibrated threshold)."""
    key = model.strip().lower()
    detector = _load_yolo(str(yolo_weights)) if (use_detector and yolo_weights is not None) else None

    if key == "resnet18":
        m, transform, size, thr = _load_resnet18(str(fewshot_weights or RESNET18_WEIGHTS))
        x = _crop_bird(image, detector, transform, size, safe_detect).unsqueeze(0)
        emb = _embed_batch_resnet18(m, x)[0].numpy()
        return emb, thr
    if key == "resnet34":
        m, transform, size, thr, mean_vec, power, use_flip_tta = _load_resnet34(
            str(fewshot_weights or RESNET34_WEIGHTS)
        )
        x = _crop_bird(image, detector, transform, size, safe_detect).unsqueeze(0)
        emb = _embed_batch_resnet34(m, x, mean_vec, power, use_flip_tta)[0].numpy()
        return emb, thr
    raise ValueError(f"Unknown model={model!r}. Expected 'resnet34' or 'resnet18'.")
