"""Centralized checkpoint discovery, lazy zip extraction, and optional HF Hub sync."""

from __future__ import annotations

import importlib.util
import os
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
CACHE_DIR = APP_DIR / ".cache"
EXTRACTED_WEIGHTS_DIR = CACHE_DIR / "weights"
ASSETS_DIR = APP_DIR / "assets"

LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"


def _is_real_file(path: Path) -> bool:
    """Return True if path exists, is non-empty, and is not an unpulled Git LFS pointer."""
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size == 0:
            return False
        if size < 1024:
            with path.open("rb") as f:
                head = f.read(64)
            if head.startswith(LFS_HEADER):
                return False
        return True
    except OSError:
        return False


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    stage: str
    label: str
    expected_drop_path: str
    candidates: Tuple[str, ...]
    hf_filename: Optional[str] = None
    zip_source: Optional[Tuple[str, str]] = None  # (zip_rel_path, member_name)
    local_models_match: Optional[Tuple[str, str]] = None  # (marker, filename)
    optional_dep: Optional[str] = None
    note: str = ""


MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        key="stage1_convnext",
        stage="Stage 1 — Parent Classification",
        label="ConvNeXt-Tiny (Primary)",
        expected_drop_path="cat_dog_bird classification/ConvNeXt_Tiny/convnext_tiny_stage1_best_weights.pth",
        candidates=(
            "cat_dog_bird classification/ConvNeXt_Tiny/convnext_tiny_stage1_best_weights.pth",
            "cat_dog_bird classification/convnext_tiny_stage1_best_weights.pth",
            "weights/convnext_tiny_stage1_best_weights.pth",
            "weights/stage1/convnext_tiny_stage1_best_weights.pth",
        ),
        hf_filename="stage1/convnext_tiny_stage1_best_weights.pth",
        zip_source=(
            "cat_dog_bird classification/ConvNeXt_Tiny/convnext_tiny_stage1_best_weights.zip",
            "convnext_tiny_stage1_best_weights.pth",
        ),
        note="Auto-extracts from local zip on first use.",
    ),
    ModelSpec(
        key="stage1_efficientnet",
        stage="Stage 1 — Parent Classification",
        label="EfficientNet-B0 (Baseline / Ensemble)",
        expected_drop_path="cat_dog_bird classification/Effiecient net 80/efficientnet_b0_stage1_best_weights.pth",
        candidates=(
            "cat_dog_bird classification/Effiecient net 80/efficientnet_b0_stage1_best_weights.pth",
            "cat_dog_bird classification/efficientnet_b0_stage1_best_weights.pth",
            "weights/efficientnet_b0_stage1_best_weights.pth",
            "weights/stage1/efficientnet_b0_stage1_best_weights.pth",
        ),
        hf_filename="stage1/efficientnet_b0_stage1_best_weights.pth",
        note="Optional; enables EfficientNet-B0 & 65/35 ensemble mode.",
    ),
    ModelSpec(
        key="segformer",
        stage="Stage 2A — Multiclass Segmentation",
        label="SegFormer-B2 (mit_b2, 4-class)",
        expected_drop_path="segmentation/segm_model/seg_segformer_best.pth",
        candidates=(
            "segmentation/segm_model/seg_segformer_best.pth",
            "segm_model/seg_segformer_best.pth",
            "weights/seg_segformer_best.pth",
            "weights/segmentation/seg_segformer_best.pth",
        ),
        hf_filename="segmentation/seg_segformer_best.pth",
        optional_dep="segmentation_models_pytorch",
        note="Required for real black-background segmentation masks.",
    ),
    ModelSpec(
        key="seg_unet",
        stage="Stage 2A — Multiclass Segmentation",
        label="U-Net (ResNet34, 4-class)",
        expected_drop_path="segmentation/another_models/seg_unet_best (1).pth",
        candidates=(
            "segmentation/another_models/seg_unet_best (1).pth",
            "segmentation/another_models/seg_unet_best.pth",
            "segmentation/segm_model/seg_unet_best.pth",
            "weights/seg_unet_best.pth",
            "weights/segmentation/seg_unet_best.pth",
        ),
        hf_filename="segmentation/seg_unet_best.pth",
        optional_dep="segmentation_models_pytorch",
        note="CNN segmentation alternative (0.9306 val mIoU).",
    ),
    ModelSpec(
        key="yolo11m",
        stage="Stage 2B — Bird Detection",
        label="YOLO11m (Primary Detector)",
        expected_drop_path="bird_detection/weights/yolov11/best.pt",
        candidates=(
            "bird_detection/weights/yolov11/best.pt",
            "weights/yolov11_best.pt",
            "weights/detection/yolov11_best.pt",
        ),
        hf_filename="detection/yolov11_best.pt",
        optional_dep="ultralytics",
        note="Includes safe multi-threshold retry fallback.",
    ),
    ModelSpec(
        key="yolov8n",
        stage="Stage 2B — Bird Detection",
        label="YOLOv8n (Fast Detector)",
        expected_drop_path="bird_detection/weights/yolov8/best.pt",
        candidates=(
            "bird_detection/weights/yolov8/best.pt",
            "weights/yolov8_best.pt",
            "weights/detection/yolov8_best.pt",
        ),
        hf_filename="detection/yolov8_best.pt",
        optional_dep="ultralytics",
        note="Lightweight alternative (~3.1M params).",
    ),
    ModelSpec(
        key="bird_fewshot_det",
        stage="Stage 3A — Bird Few-Shot (Detection)",
        label="ResNet18 ProtoNet (Scratch, YOLO Crop)",
        expected_drop_path="Few-Shot detection-based/weights/final_bird_fewshot_model.pth",
        candidates=(
            "Few-Shot detection-based/weights/final_bird_fewshot_model.pth",
            "weights/final_bird_fewshot_model.pth",
            "weights/bird_fewshot_det/final_bird_fewshot_model.pth",
        ),
        hf_filename="bird_fewshot_det/final_bird_fewshot_model.pth",
        note="Member 4 detector-cropped bird few-shot model.",
    ),
    ModelSpec(
        key="bird_fewshot_det_resnet34",
        stage="Stage 3A — Bird Few-Shot (Detection)",
        label="ResNet34 GeM+BNNeck (Scratch, YOLO Crop)",
        expected_drop_path="Few-Shot detection-based/another experiement/expirement1/bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth",
        candidates=(
            "Few-Shot detection-based/another experiement/expirement1/bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth",
            "Few-Shot detection-based/weights/bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth",
            "weights/bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth",
        ),
        hf_filename="bird_fewshot_det/bird_fewshot_resnet34_gem_arcface_protonet_scratch.pth",
        note="2-stage ArcFace + ProtoNet ResNet34 with GeM pooling and SimpleShot centering.",
    ),
    ModelSpec(
        key="bird_fewshot_seg_frn",
        stage="Stage 3B — Bird Few-Shot (Segmentation)",
        label="FRN ResNet-12 (Segmented Bird)",
        expected_drop_path="few-shot_segmentation/best wieghts/frn_10shot_best.pth",
        candidates=(
            "few-shot_segmentation/best wieghts/frn_10shot_best.pth",
            "few-shot_segmentation/best wieghts/frn_1shot_best.pth",
            "few-shot_segmentation/best_weights/frn_10shot_best.pth",
            "few-shot_segmentation/best_weights/frn_1shot_best.pth",
            "weights/frn_10shot_best.pth",
            "weights/frn_1shot_best.pth",
            "weights/bird_fewshot_seg/frn_10shot_best.pth",
            "weights/bird_fewshot_seg/frn_1shot_best.pth",
        ),
        hf_filename="bird_fewshot_seg/frn_10shot_best.pth",
        optional_dep="easyfsl",
        note="Member 5 best segmented bird few-shot model (requires easyfsl).",
    ),
    ModelSpec(
        key="bird_fewshot_seg_resnet18",
        stage="Stage 3B — Bird Few-Shot (Segmentation)",
        label="ResNet18 ProtoNet (Segmented Bird)",
        expected_drop_path="few-shot_segmentation/best wieghts/resnet18_10shot_best.pth",
        candidates=(
            "few-shot_segmentation/best wieghts/resnet18_10shot_best.pth",
            "few-shot_segmentation/best wieghts/resnet18_5shot_best.pth",
            "few-shot_segmentation/best wieghts/resnet18_1shot_best.pth",
            "few-shot_segmentation/best_weights/resnet18_10shot_best.pth",
            "weights/resnet18_10shot_best.pth",
            "weights/resnet18_5shot_best.pth",
            "weights/resnet18_1shot_best.pth",
            "weights/bird_fewshot_seg/resnet18_10shot_best.pth",
        ),
        hf_filename="bird_fewshot_seg/resnet18_10shot_best.pth",
        note="Member 5 lightweight segmented bird few-shot model (no easyfsl needed).",
    ),
    ModelSpec(
        key="bird_bank_det",
        stage="Stage 3A — Bird Support Bank",
        label="Precomputed 195-Species Bank (Detection)",
        expected_drop_path="app/assets/bird_bank_det.pt",
        candidates=("app/assets/bird_bank_det.pt", "weights/bird_bank_det.pt"),
        hf_filename="banks/bird_bank_det.pt",
        note="Built via: python -m app.build_bird_bank --branch det",
    ),
    ModelSpec(
        key="bird_bank_det_resnet34",
        stage="Stage 3A — Bird Support Bank",
        label="Precomputed 195-Species Bank (Det · ResNet34)",
        expected_drop_path="app/assets/bird_bank_det_resnet34.pt",
        candidates=("app/assets/bird_bank_det_resnet34.pt", "weights/bird_bank_det_resnet34.pt"),
        hf_filename="banks/bird_bank_det_resnet34.pt",
        note="Built via: python -m app.build_bird_bank --branch det --det-model resnet34",
    ),
    ModelSpec(
        key="bird_bank_seg_frn",
        stage="Stage 3B — Bird Support Bank",
        label="Precomputed 195-Species Bank (Seg · FRN)",
        expected_drop_path="app/assets/bird_bank_seg_frn.pt",
        candidates=("app/assets/bird_bank_seg_frn.pt", "app/assets/bird_bank_seg.pt", "weights/bird_bank_seg_frn.pt"),
        hf_filename="banks/bird_bank_seg_frn.pt",
        note="Built via: python -m app.build_bird_bank --branch seg --seg-model frn",
    ),
    ModelSpec(
        key="bird_bank_seg_resnet18",
        stage="Stage 3B — Bird Support Bank",
        label="Precomputed 195-Species Bank (Seg · ResNet18)",
        expected_drop_path="app/assets/bird_bank_seg_resnet18.pt",
        candidates=("app/assets/bird_bank_seg_resnet18.pt", "app/assets/bird_bank_seg.pt", "weights/bird_bank_seg_resnet18.pt"),
        hf_filename="banks/bird_bank_seg_resnet18.pt",
        note="Built via: python -m app.build_bird_bank --branch seg --seg-model resnet18",
    ),
]

for _arch, _marker, _arch_label in (
    ("convnext", "convnextv2base", "ConvNeXt V2-Base (384)"),
    ("eva", "eva02large", "EVA-02 Large (448)"),
):
    for _animal in ("Cats", "Dogs"):
        for _mode in ("original", "segmented"):
            _fn = f"{_animal}_{_mode}.pth"
            MODEL_SPECS.append(
                ModelSpec(
                    key=f"cat_dog_{_arch}_{_animal}_{_mode}",
                    stage="Stage 3C — Cat & Dog Recognition",
                    label=f"{_arch_label} — {_animal} ({_mode.title()})",
                    expected_drop_path=f"cat_dog_recognition/weights/{_arch}/{_fn}",
                    candidates=(
                        f"cat_dog_recognition/weights/{_arch}/{_fn}",
                        f"cat_dog_recognition/weights/{_arch}_{_fn}",
                        f"weights/cat_dog/{_arch}/{_fn}",
                        f"weights/cat_dog/{_arch}_{_fn}",
                    ),
                    hf_filename=f"cat_dog/{_arch}/{_fn}",
                    local_models_match=(_marker, _fn),
                    note="Used in Cat/Dog ensemble & fallback modes.",
                )
            )

SPECS_BY_KEY: Dict[str, ModelSpec] = {s.key: s for s in MODEL_SPECS}


class WeightRegistry:
    """Thread-safe resolver and live scanner for all project model checkpoints."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = Path(repo_root)
        self._lock = threading.Lock()
        self._paths: Dict[str, Optional[Path]] = {}
        self._zip_only: Dict[str, bool] = {}
        self._local_models_index: Optional[List[Path]] = None
        self.scan()

    def _custom_root(self) -> Optional[Path]:
        raw = os.environ.get("CV_WEIGHTS_DIR", "").strip()
        if not raw:
            return None
        p = Path(raw)
        return p if p.exists() else None

    def _build_local_models_index(self) -> List[Path]:
        lm = self.repo_root / "local" / "models"
        if not lm.is_dir():
            return []
        return sorted(p for p in lm.rglob("*.pth") if _is_real_file(p))

    def _find_in_local_models(self, marker: str, filename: str) -> Optional[Path]:
        if self._local_models_index is None:
            self._local_models_index = self._build_local_models_index()
        fn_low = filename.lower()
        marker_low = marker.lower()
        for p in self._local_models_index:
            plow = str(p).lower()
            if p.name.lower() == fn_low and marker_low in plow and "checkpoints" in plow:
                return p
        return None

    def _resolve_spec_unlocked(self, spec: ModelSpec) -> Tuple[Optional[Path], bool]:
        custom_root = self._custom_root()
        if custom_root is not None:
            for rel in spec.candidates:
                cand = custom_root / rel
                if _is_real_file(cand):
                    return cand, False
                cand_name = custom_root / Path(rel).name
                if _is_real_file(cand_name):
                    return cand_name, False
            if spec.hf_filename:
                cand_hf = custom_root / spec.hf_filename
                if _is_real_file(cand_hf):
                    return cand_hf, False

        for rel in spec.candidates:
            cand = self.repo_root / rel
            if _is_real_file(cand):
                return cand, False

        if spec.local_models_match is not None:
            marker, filename = spec.local_models_match
            found = self._find_in_local_models(marker, filename)
            if found is not None:
                return found, False

        if spec.zip_source is not None:
            zip_rel, member = spec.zip_source
            extracted = EXTRACTED_WEIGHTS_DIR / member
            if _is_real_file(extracted):
                return extracted, False
            zip_path = self.repo_root / zip_rel
            if _is_real_file(zip_path):
                try:
                    with zipfile.ZipFile(zip_path) as zf:
                        if any(Path(name).name == member for name in zf.namelist()):
                            return zip_path, True
                except (zipfile.BadZipFile, OSError):
                    pass

        return None, False

    def scan(self) -> List[Dict[str, object]]:
        """Re-scan all local candidate locations and return the readiness report."""
        with self._lock:
            self._local_models_index = None
            self._paths.clear()
            self._zip_only.clear()
            for spec in MODEL_SPECS:
                resolved, from_zip = self._resolve_spec_unlocked(spec)
                self._paths[spec.key] = resolved
                self._zip_only[spec.key] = from_zip
        return self.status_report()

    def _try_hf_download(self, spec: ModelSpec) -> Optional[Path]:
        repo_id = os.environ.get("HF_WEIGHTS_REPO", "").strip()
        if not repo_id or not spec.hf_filename:
            return None
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            return None

        token = os.environ.get("HF_TOKEN", "").strip() or None
        local_dir = Path(os.environ.get("CV_WEIGHTS_DIR", "").strip() or (CACHE_DIR / "hf_weights"))
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            dl = hf_hub_download(
                repo_id=repo_id,
                filename=spec.hf_filename,
                repo_type="model",
                local_dir=str(local_dir),
                token=token,
            )
            p = Path(dl)
            if _is_real_file(p):
                return p
        except Exception:
            return None
        return None

    def _extract_zip_source(self, zip_path: Path, member: str) -> Path:
        EXTRACTED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        target = EXTRACTED_WEIGHTS_DIR / member
        if _is_real_file(target):
            return target
        tmp_target = target.with_suffix(target.suffix + ".tmp")
        with zipfile.ZipFile(zip_path) as zf:
            match_name = next((n for n in zf.namelist() if Path(n).name == member), None)
            if match_name is None:
                raise FileNotFoundError(f"'{member}' not found inside {zip_path}")
            with zf.open(match_name) as src, tmp_target.open("wb") as dst:
                while True:
                    chunk = src.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
        tmp_target.replace(target)
        return target

    def get_path(self, key: str, allow_hf: bool = True) -> Optional[Path]:
        """Return a loadable file path for `key` (extracting zip lazily if needed)."""
        if key not in SPECS_BY_KEY:
            raise KeyError(f"Unknown model key: {key}")
        spec = SPECS_BY_KEY[key]
        with self._lock:
            path = self._paths.get(key)
            from_zip = self._zip_only.get(key, False)
            if path is not None and from_zip and spec.zip_source is not None:
                extracted = self._extract_zip_source(path, spec.zip_source[1])
                self._paths[key] = extracted
                self._zip_only[key] = False
                return extracted
            if path is not None and _is_real_file(path):
                return path
            # Re-check once in case user dropped a file after startup
            path, from_zip = self._resolve_spec_unlocked(spec)
            if path is not None:
                if from_zip and spec.zip_source is not None:
                    extracted = self._extract_zip_source(path, spec.zip_source[1])
                    self._paths[key] = extracted
                    self._zip_only[key] = False
                    return extracted
                self._paths[key] = path
                self._zip_only[key] = False
                return path

        if allow_hf:
            dl = self._try_hf_download(spec)
            if dl is not None:
                with self._lock:
                    self._paths[key] = dl
                    self._zip_only[key] = False
                return dl
        return None

    def is_available(self, key: str) -> bool:
        if key not in SPECS_BY_KEY:
            return False
        spec = SPECS_BY_KEY[key]
        if spec.optional_dep and not _module_available(spec.optional_dep):
            return False
        with self._lock:
            p = self._paths.get(key)
            return p is not None and _is_real_file(p)

    def status_report(self) -> List[Dict[str, object]]:
        dep_cache: Dict[str, bool] = {}
        rows: List[Dict[str, object]] = []
        with self._lock:
            snapshot = [(s, self._paths.get(s.key), self._zip_only.get(s.key, False)) for s in MODEL_SPECS]

        for spec, path, from_zip in snapshot:
            if spec.optional_dep:
                if spec.optional_dep not in dep_cache:
                    dep_cache[spec.optional_dep] = _module_available(spec.optional_dep)
                dep_ok = dep_cache[spec.optional_dep]
            else:
                dep_ok = True

            file_ok = path is not None and _is_real_file(path)
            size_mb: Optional[float] = None
            rel_path: Optional[str] = None
            if file_ok and path is not None:
                size_mb = round(path.stat().st_size / (1024 * 1024), 1)
                try:
                    rel_path = str(path.resolve().relative_to(self.repo_root.resolve())).replace("\\", "/")
                except ValueError:
                    rel_path = str(path).replace("\\", "/")

            note = spec.note
            if from_zip and file_ok:
                note = "Ready (stored in zip; auto-extracts on first inference)."
            elif file_ok and not dep_ok and spec.optional_dep:
                note = f"Checkpoint found, but Python package '{spec.optional_dep}' is not installed."
            elif not file_ok and not dep_ok and spec.optional_dep:
                note = f"Missing checkpoint and package '{spec.optional_dep}'."

            rows.append(
                {
                    "key": spec.key,
                    "stage": spec.stage,
                    "label": spec.label,
                    "available": bool(file_ok and dep_ok),
                    "file_found": bool(file_ok),
                    "from_zip": bool(from_zip),
                    "path": rel_path,
                    "expected_drop_path": spec.expected_drop_path,
                    "hf_filename": spec.hf_filename,
                    "size_mb": size_mb,
                    "optional_dep": spec.optional_dep,
                    "optional_dep_ok": dep_ok,
                    "note": note,
                }
            )
        return rows


REGISTRY = WeightRegistry()
