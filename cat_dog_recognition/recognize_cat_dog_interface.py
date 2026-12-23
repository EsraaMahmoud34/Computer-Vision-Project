# ==============================================================================
#  Member 6 - Cat & Dog Breed Recognition
#  Models: ConvNeXt V2-Base (384) + EVA-02 Large (448)
# ==============================================================================
#
#  HOW TO USE:
#      from cat_dog_recognition.recognize_cat_dog_interface import recognize_cat_dog
#
#      # 1. Segmented image (default, 2-model ensemble)
#      breed = recognize_cat_dog(seg_img, "dog", mode="segmented")
#
#      # 2. Original image (no mask, 2-model ensemble)
#      breed = recognize_cat_dog(raw_img, "dog", mode="original")
#
#      # 3. Single model only (set ensemble=False, then convnext=True or eva=True)
#      breed = recognize_cat_dog(seg_img, "cat", mode="segmented", ensemble=False, convnext=True)
#      breed = recognize_cat_dog(raw_img, "dog", mode="original",  ensemble=False, eva=True)
#
#      # 4. Confidence score + auto-fallback to original if segmented mask is all black
#      breed, conf = recognize_cat_dog(
#          seg_img, "cat", mode="segmented", original_image=raw_img, return_confidence=True
#      )
#
# ==============================================================================

from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ------------------------------------------------------------------------------
# 1. WEIGHT PATHS & KAGGLE DATASETS (edit paths here if you want to set manually)
#    Leave as None to auto-find locally / on Kaggle / download via kagglehub.
#    Example: ("convnext", "Cats", "segmented"): "/kaggle/input/.../Cats_segmented.pth"
# ------------------------------------------------------------------------------
WEIGHT_PATHS = {
    ("convnext", "Cats", "original"):  None,
    ("convnext", "Cats", "segmented"): None,
    ("convnext", "Dogs", "original"):  None,
    ("convnext", "Dogs", "segmented"): None,
    ("eva", "Cats", "original"):       None,
    ("eva", "Cats", "segmented"):      None,
    ("eva", "Dogs", "original"):       None,
    ("eva", "Dogs", "segmented"):      None,
}

KAGGLE_DATASETS = {
    ("convnext", "Cats", "original"):  "sam0samir/convnextv2-base-cats-original-97-97",
    ("convnext", "Cats", "segmented"): "sam0samir/convnextv2-base-cats-segmented-98-55",
    ("convnext", "Dogs", "original"):  "sam0samir/convnextv2-base-dogs-original-98-09",
    ("convnext", "Dogs", "segmented"): "sam0samir/convnextv2-base-dogs-segmented-98-44",
    ("eva", "Cats", "original"):       "sam0samir/eva02-large-cats-original-97-97",
    ("eva", "Cats", "segmented"):      "sam0samir/eva02-large-cats-segmented-98-26",
    ("eva", "Dogs", "original"):       "sam0samir/eva02-large-dogs-original-97-73v",
    ("eva", "Dogs", "segmented"):      "sam0samir/eva02-large-dogs-segmented-98-68",
}

# ------------------------------------------------------------------------------
# 2. SETUP & HELPERS
# ------------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_ARCH_MARKERS = {"convnext": "convnextv2base", "eva": "eva02large"}
_MODEL_CACHE = {}


def _normalize_animal(animal):
    key = str(animal).strip().lower()
    if key in ("cat", "cats"):
        return "Cats"
    if key in ("dog", "dogs"):
        return "Dogs"
    raise ValueError(f"Expected animal='cat' or 'dog', got: {animal!r}")


def _normalize_mode(mode):
    key = str(mode).strip().lower()
    if key in ("segmented", "segmentation", "seg"):
        return "segmented"
    if key in ("original", "orig"):
        return "original"
    raise ValueError(f"Expected mode='segmented' or 'original', got: {mode!r}")


def _as_pil_rgb(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] in (3, 4):
        return Image.fromarray(image[:, :, :3].astype(np.uint8)).convert("RGB")
    raise TypeError("Image must be a file path, PIL Image, or RGB NumPy array.")


def _get_weight_path(arch, animal, mode):
    key = (arch, animal, mode)
    filename = f"{animal}_{mode}.pth"
    slug = KAGGLE_DATASETS[key]
    slug_name = slug.split("/", 1)[1]
    marker = _ARCH_MARKERS[arch]

    # 1. Manual path set in WEIGHT_PATHS above
    manual = WEIGHT_PATHS.get(key)
    if manual and Path(manual).exists():
        return Path(manual)

    # 2. cat_dog_recognition/weights/
    weights_dir = _HERE / "weights"
    for cand in (
        weights_dir / arch / filename,
        weights_dir / f"{arch}_{filename}",
        weights_dir / slug_name / filename,
    ):
        if cand.exists():
            return cand

    # 3. Kaggle input folder (/kaggle/input)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        direct = kaggle_input / slug_name / filename
        if direct.exists():
            return direct
        for found in kaggle_input.rglob(filename):
            if marker in str(found).lower() or slug_name in str(found).lower():
                return found

    # 4. Repo local/models/ folder (for local testing)
    local_models = _REPO_ROOT / "local" / "models"
    if local_models.exists():
        for found in local_models.rglob(filename):
            if marker in str(found).lower() and "checkpoints" in str(found).lower():
                return found

    # 5. Auto-download once from Kaggle using kagglehub
    try:
        import kagglehub
    except ImportError as exc:
        raise FileNotFoundError(
            f"Weights not found for {key}. Set WEIGHT_PATHS[{key!r}] at the top of this file, "
            f"or run `pip install kagglehub` to auto-download {slug}."
        ) from exc

    dl_dir = Path(kagglehub.dataset_download(slug))
    for pattern in (filename, "*.pth"):
        matches = list(dl_dir.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Downloaded {slug}, but no .pth file was found in {dl_dir}.")


def _load_model(arch, animal, mode):
    key = (arch, animal, mode)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    ckpt = torch.load(_get_weight_path(arch, animal, mode), map_location=_DEVICE, weights_only=False)
    img_size = int(ckpt["img_size"])
    class_names = ckpt["class_names"]
    val_resize = 416 if img_size == 384 else 480 if img_size == 448 else int(round(img_size * 1.08))

    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(class_names)).to(_DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(val_resize),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    _MODEL_CACHE[key] = (model, transform, class_names, img_size)
    return _MODEL_CACHE[key]


def _predict_probs(arch, animal, mode, pil_img, tta=True):
    model, transform, class_names, img_size = _load_model(arch, animal, mode)
    tensor = transform(pil_img).unsqueeze(0).to(_DEVICE)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(_DEVICE.type == "cuda")):
            if tta:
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


# ------------------------------------------------------------------------------
# 3. MAIN FUNCTIONS
# ------------------------------------------------------------------------------
def recognize_cat_dog(
    image,
    animal,
    mode="segmented",
    ensemble=True,
    convnext=False,
    eva=False,
    tta=True,
    eva_weight=0.5,
    original_image=None,
    return_confidence=False,
):
    """Predict a cat or dog breed using mode='segmented' (default) or mode='original'."""
    animal_key = _normalize_animal(animal)
    mode_key = _normalize_mode(mode)
    pil_img = _as_pil_rgb(image)

    # Fall back to original image if the segmented mask is completely black
    if mode_key == "segmented" and np.asarray(pil_img).max() == 0 and original_image is not None:
        pil_img = _as_pil_rgb(original_image)
        mode_key = "original"

    if ensemble:
        use_cn, use_eva = True, True
    else:
        use_cn, use_eva = bool(convnext), bool(eva)
        if not use_cn and not use_eva:
            raise ValueError("When ensemble=False, set convnext=True or eva=True.")

    if use_cn and use_eva:
        cn_probs, cn_classes = _predict_probs("convnext", animal_key, mode_key, pil_img, tta=tta)
        eva_probs, eva_classes = _predict_probs("eva", animal_key, mode_key, pil_img, tta=tta)
        if cn_classes != eva_classes:
            raise ValueError("Class order mismatch between ConvNeXt and EVA checkpoints.")
        probs = (1.0 - eva_weight) * cn_probs + eva_weight * eva_probs
        class_names = cn_classes
    elif use_cn:
        probs, class_names = _predict_probs("convnext", animal_key, mode_key, pil_img, tta=tta)
    else:
        probs, class_names = _predict_probs("eva", animal_key, mode_key, pil_img, tta=tta)

    idx = int(np.argmax(probs))
    breed, confidence = class_names[idx], float(probs[idx])
    return (breed, confidence) if return_confidence else breed


def unload_models():
    """Clear cached models from memory and free GPU VRAM."""
    _MODEL_CACHE.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
