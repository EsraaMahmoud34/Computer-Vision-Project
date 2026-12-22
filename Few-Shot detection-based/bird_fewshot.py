
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms
from ultralytics import YOLO

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
FEWSHOT_WEIGHTS = WEIGHTS_DIR / "final_bird_fewshot_model.pth"
YOLO_WEIGHTS = Path(__file__).resolve().parent.parent / "bird_detection" / "weights" / "yolov11" / "best.pt"  # Member 3's detector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=None)
def _load_models(fewshot_weights, yolo_weights):
    """Load both models once and reuse them on later calls."""
    ckpt = torch.load(fewshot_weights, map_location=DEVICE, weights_only=True)

    model = getattr(torchvision.models, ckpt["backbone"])(weights=None)
    model.fc = torch.nn.Identity()
    state = {k.removeprefix("backbone."): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state)
    model.to(DEVICE).eval()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=ckpt["norm_mean"], std=ckpt["norm_std"]),
    ])

    return model, YOLO(yolo_weights), transform, ckpt["image_size"], ckpt["threshold"]


def _preprocess(image_path, detector, transform, size):
    """Crop the most confident bird (or keep the full image), pad and normalize."""
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    width, height = image.size

    # Ultralytics expects NumPy input in BGR order
    bgr = np.asarray(image)[:, :, ::-1].copy()
    boxes = detector.predict(bgr, conf=0.25, iou=0.45, imgsz=640, verbose=False)[0].boxes

    if boxes is not None and len(boxes):
        x1, y1, x2, y2 = boxes.xyxy[boxes.conf.argmax()].tolist()
        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(width, x2)), int(min(height, y2))
        if x2 > x1 and y2 > y1:
            image = image.crop((x1, y1, x2, y2))

    image = ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS,
                         color=(128, 128, 128))
    return transform(image)


def recognize_bird(anchor_path, image_paths,
                   fewshot_weights=FEWSHOT_WEIGHTS, yolo_weights=YOLO_WEIGHTS):
    """Recognize the bird in the anchor image among the given images."""
    image_paths = list(image_paths)
    if not image_paths:
        raise ValueError("image_paths is empty")

    model, detector, transform, size, threshold = _load_models(
        str(fewshot_weights), str(yolo_weights))

    batch = torch.stack([_preprocess(p, detector, transform, size)
                         for p in [anchor_path, *image_paths]])

    with torch.no_grad():
        embeddings = torch.cat([model(b.to(DEVICE)) for b in batch.split(64)])
        embeddings = F.normalize(embeddings, dim=1)

    scores = embeddings[1:] @ embeddings[0]
    best = int(scores.argmax())
    similarity = float(scores[best])

    if similarity < threshold:
        return {"match": None, "category": "no match", "similarity": similarity}

    path = image_paths[best]
    return {"match": str(path), "category": Path(path).parent.name, "similarity": similarity}
