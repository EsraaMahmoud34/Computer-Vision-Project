"""Member 5 — Bird Few-Shot Recognition (SegFormer + Tight Mask Crop + Flip + FRN/ResNet18).

Project interface for:
  1. Integrated Test Pipeline:
       segment_bird(image)
       classify_bird_fewshot_seg(query_image, support_dir, ...)
  2. Individual Unseen-Bird Test (Anchor vs N images or "no match"):
       recognize_bird_seg(anchor_path, image_paths, ...)
"""

from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from easyfsl.modules import resnet12

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent

SEG_WEIGHTS = _ROOT / "segmentation" / "segm_model" / "seg_segformer_best.pth"
FRN_WEIGHTS = _HERE / "best wieghts" / "frn_10shot_best.pth"
RESNET18_WEIGHTS = _HERE / "best wieghts" / "resnet18_10shot_best.pth"

SEG_SIZE = 320
CACHE_SIZE = 288
IMAGE_SIZE = 256
FRN_SIZE = 168
BIRD_CLASS_ID = 1
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

ENHANCEMENT_MODES = {
    "none": (False, False),       # Baseline: full-frame mask, no tight crop, no flip
    "tight": (True, False),       # Tight mask crop only
    "flip": (False, True),        # Full-frame mask + horizontal flip
    "tight_flip": (True, True),   # Tight mask crop + horizontal flip
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_SEG_TF = transforms.Compose([
    transforms.Resize((SEG_SIZE, SEG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_EVAL_TF = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ResNet18ProtoNet(nn.Module):
    def __init__(self, emb_dim=256):
        super().__init__()
        b = models.resnet18(weights=None)
        fd = b.fc.in_features
        b.fc = nn.Identity()
        self.backbone = b
        self.embedding_head = nn.Sequential(
            nn.Linear(fd, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.embedding_head(self.backbone(x)), p=2, dim=1)


class FRN(nn.Module):
    def __init__(self, frn_size=FRN_SIZE):
        super().__init__()
        self.frn_size = frn_size
        self.backbone = resnet12(use_pooling=False)
        self.alpha = nn.Parameter(torch.zeros(()))
        self.beta = nn.Parameter(torch.zeros(()))
        self.scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, x):
        x = F.interpolate(x, size=(self.frn_size, self.frn_size), mode="bilinear", align_corners=False)
        maps = F.max_pool2d(self.backbone(x), 2)
        return maps.flatten(2).transpose(1, 2) / math.sqrt(maps.size(1))

    def class_distance(self, query, support):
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

    def scores(self, query_maps, support_pools):
        q, r, d = query_maps.shape
        flat = query_maps.reshape(q * r, d)
        dist = torch.stack([self.class_distance(flat, s) for s in support_pools], dim=1)
        return -self.scale * dist.reshape(q, r, -1).mean(1)


def _as_pil(image):
    if isinstance(image, (str, Path)):
        return ImageOps.exif_transpose(Image.open(image)).convert("RGB")
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("Expected (H, W, 3) RGB numpy array")
        return Image.fromarray(image[:, :, :3].astype(np.uint8)).convert("RGB")
    raise TypeError("Input must be a path, PIL Image, or RGB numpy array")


def _keep_largest_component(mask_bool):
    num_labels, labels_cc, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return mask_bool
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels_cc == largest


def _tight_crop_masked(img_pil, mask_bool, out_size=CACHE_SIZE, pad_frac=0.05):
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
    return ImageOps.pad(
        Image.fromarray(arr),
        (out_size, out_size),
        method=Image.Resampling.LANCZOS,
        color=(0, 0, 0),
    )


@lru_cache(maxsize=4)
def _load_segformer(seg_weights):
    seg_weights = Path(seg_weights)
    if not seg_weights.exists():
        raise FileNotFoundError(f"SegFormer weights not found: {seg_weights}")
    model = smp.Segformer("mit_b2", encoder_weights=None, in_channels=3, classes=4).to(DEVICE)
    ckpt = torch.load(seg_weights, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    return model


@lru_cache(maxsize=4)
def _load_fewshot_model(model_type, weights_path):
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Few-shot weights not found: {weights_path}")
    ckpt = torch.load(weights_path, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    if model_type == "frn":
        model = FRN().to(DEVICE)
    elif model_type == "resnet18":
        model = ResNet18ProtoNet(256).to(DEVICE)
    else:
        raise ValueError(f"Unsupported model_type: {model_type!r}. Use 'frn' or 'resnet18'.")
    model.load_state_dict(state)
    model.eval()
    return model


def segment_bird(image, seg_weights=SEG_WEIGHTS, tight_crop=True, out_size=CACHE_SIZE, pad_frac=0.05):
    """Segment the bird with SegFormer (flip TTA) and apply tight mask crop + black background.

    Returns (masked_pil, mask_bool).
    """
    img = _as_pil(image)
    segformer = _load_segformer(str(seg_weights))
    x = _SEG_TF(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = (segformer(x) + segformer(x.flip(-1)).flip(-1)) / 2
        logits = F.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False)
    mask = (logits.argmax(1)[0] == BIRD_CLASS_ID).cpu().numpy()

    if tight_crop:
        masked_pil = _tight_crop_masked(img, mask, out_size=out_size, pad_frac=pad_frac)
    else:
        arr = np.asarray(img).copy()
        if mask.any():
            arr[~mask] = 0
        masked_pil = Image.fromarray(arr).resize((out_size, out_size), Image.Resampling.BILINEAR)
    return masked_pil, mask


def _preprocess_batch(images, seg_weights=SEG_WEIGHTS, tight_crop=True):
    masked_pils = []
    tensors = []
    for img in images:
        masked_pil, _ = segment_bird(img, seg_weights=seg_weights, tight_crop=tight_crop)
        masked_pils.append(masked_pil)
        tensors.append(_EVAL_TF(masked_pil))
    return torch.stack(tensors), masked_pils


def _extract_features(model, model_type, x_tensor, use_flip=True):
    batch_size = 16 if model_type == "frn" else 64
    with torch.no_grad():
        main_feats = torch.cat([model(b.to(DEVICE)).cpu() for b in x_tensor.split(batch_size)], dim=0)
        flip_feats = None
        if use_flip:
            flip_feats = torch.cat(
                [model(b.flip(-1).to(DEVICE)).cpu() for b in x_tensor.split(batch_size)], dim=0
            )
    return main_feats, flip_feats


def _resolve_enhancement(enhancement=None, tight_crop=True, use_flip=True):
    if enhancement is None:
        return bool(tight_crop), bool(use_flip)
    key = str(enhancement).lower().strip()
    if key not in ENHANCEMENT_MODES:
        raise ValueError(
            f"Unsupported enhancement: {enhancement!r}. Choose from {tuple(ENHANCEMENT_MODES)}."
        )
    return ENHANCEMENT_MODES[key]


def recognize_bird_seg(
    anchor_path,
    image_paths,
    model_type="frn",
    enhancement=None,
    fewshot_weights=None,
    seg_weights=SEG_WEIGHTS,
    tight_crop=True,
    use_flip=True,
    threshold=None,
):
    """Match an anchor bird image against N candidate bird images (or return 'no match').

    Args:
      model_type  : 'frn' or 'resnet18'
      enhancement : 'none' (no crop/flip), 'tight', 'flip', or 'tight_flip'.
                    If None, uses `tight_crop` and `use_flip` booleans directly.
    """
    tight_crop, use_flip = _resolve_enhancement(enhancement, tight_crop, use_flip)
    image_paths = [Path(p) for p in image_paths]
    if not image_paths:
        raise ValueError("image_paths is empty")

    if fewshot_weights is None:
        fewshot_weights = FRN_WEIGHTS if model_type == "frn" else RESNET18_WEIGHTS

    model = _load_fewshot_model(model_type, str(fewshot_weights))
    x_all, _ = _preprocess_batch([anchor_path, *image_paths], seg_weights=seg_weights, tight_crop=tight_crop)
    main_feats, flip_feats = _extract_features(model, model_type, x_all, use_flip=use_flip)

    if model_type == "frn":
        anchor_map = main_feats[:1].to(DEVICE)
        pools = []
        for i in range(1, len(image_paths) + 1):
            if flip_feats is not None:
                pool = torch.cat([main_feats[i : i + 1], flip_feats[i : i + 1]], dim=0).reshape(-1, main_feats.size(-1))
            else:
                pool = main_feats[i : i + 1].reshape(-1, main_feats.size(-1))
            pools.append(pool.to(DEVICE))
        with torch.no_grad():
            logits = model.scores(anchor_map, pools)[0].cpu()
            probs = torch.softmax(logits, dim=0)
            scale = max(float(model.scale.detach().cpu()), 1e-6)
            abs_sims = torch.exp(logits / scale)
        best = int(logits.argmax())
        score = float(abs_sims[best])
        confidence = float(probs[best])
        raw_scores = abs_sims.tolist()
        all_confidences = probs.tolist()
    else:
        embs = F.normalize(main_feats + flip_feats, p=2, dim=1) if flip_feats is not None else main_feats
        sims = embs[1:] @ embs[0]
        probs = torch.softmax(sims * 10.0, dim=0)
        best = int(sims.argmax())
        score = float(sims[best])
        confidence = float(probs[best])
        raw_scores = sims.tolist()
        all_confidences = probs.tolist()

    if threshold is not None and score < threshold:
        return {
            "match": None,
            "category": "no match",
            "score": score,
            "similarity": score,
            "confidence": confidence,
            "all_scores": raw_scores,
            "all_confidences": all_confidences,
        }

    best_path = image_paths[best]
    return {
        "match": str(best_path),
        "category": best_path.parent.name,
        "score": score,
        "similarity": score,
        "confidence": confidence,
        "all_scores": raw_scores,
        "all_confidences": all_confidences,
    }


def classify_bird_fewshot_seg(
    query_image,
    support_dir,
    model_type="frn",
    enhancement=None,
    fewshot_weights=None,
    seg_weights=SEG_WEIGHTS,
    tight_crop=True,
    use_flip=True,
    max_shots=10,
):
    """Classify a single query bird image against a support directory (<support_dir>/<species>/*.jpg).

    Args:
      model_type  : 'frn' or 'resnet18'
      enhancement : 'none' (no crop/flip), 'tight', 'flip', or 'tight_flip'.
                    If None, uses `tight_crop` and `use_flip` booleans directly.

    Returns a dict with:
      - 'species': predicted species folder name
      - 'confidence': softmax probability in [0, 1]
      - 'masked_image': segmented (and optionally tight-cropped) PIL Image
    """
    tight_crop, use_flip = _resolve_enhancement(enhancement, tight_crop, use_flip)
    support_dir = Path(support_dir)
    if not support_dir.is_dir():
        raise FileNotFoundError(f"Support directory not found: {support_dir}")

    if fewshot_weights is None:
        fewshot_weights = FRN_WEIGHTS if model_type == "frn" else RESNET18_WEIGHTS

    species_names = []
    support_paths = []
    class_slices = []
    idx = 0
    for d in sorted(p for p in support_dir.iterdir() if p.is_dir()):
        imgs = [f for f in sorted(d.iterdir()) if f.is_file() and f.suffix.lower() in IMG_EXTS][:max_shots]
        if not imgs:
            continue
        species_names.append(d.name)
        support_paths.extend(imgs)
        class_slices.append((idx, idx + len(imgs)))
        idx += len(imgs)

    if not species_names:
        raise ValueError(f"No class subdirectories with images found in {support_dir}")

    model = _load_fewshot_model(model_type, str(fewshot_weights))
    x_all, masked_pils = _preprocess_batch([query_image, *support_paths], seg_weights=seg_weights, tight_crop=tight_crop)
    query_masked_pil = masked_pils[0]

    main_feats, flip_feats = _extract_features(model, model_type, x_all, use_flip=use_flip)

    if model_type == "frn":
        q_map = main_feats[:1].to(DEVICE)
        pools = []
        for s0, s1 in class_slices:
            c_main = main_feats[1 + s0 : 1 + s1]
            if flip_feats is not None:
                c_flip = flip_feats[1 + s0 : 1 + s1]
                pool = torch.cat([c_main, c_flip], dim=0).reshape(-1, main_feats.size(-1))
            else:
                pool = c_main.reshape(-1, main_feats.size(-1))
            pools.append(pool.to(DEVICE))
        with torch.no_grad():
            logits = model.scores(q_map, pools)[0].cpu()
            probs = torch.softmax(logits, dim=0)
    else:
        embs = F.normalize(main_feats + flip_feats, p=2, dim=1) if flip_feats is not None else main_feats
        q_emb = embs[0]
        protos = torch.stack(
            [F.normalize(embs[1 + s0 : 1 + s1].mean(0), p=2, dim=0) for s0, s1 in class_slices],
            dim=0,
        )
        logits = protos @ q_emb
        probs = torch.softmax(logits * 10.0, dim=0)

    best = int(probs.argmax())
    return {
        "species": species_names[best],
        "confidence": float(probs[best]),
        "masked_image": query_masked_pil,
        "scores": {name: float(probs[i]) for i, name in enumerate(species_names)},
    }
