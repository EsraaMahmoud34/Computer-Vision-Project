"""Local FastAPI server powering the 3-sheet Animal Recognition Blueprint Studio."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import subprocess
import sys
import threading
import uuid
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.metrics import (
    DEFAULT_DATASET_ROOT,
    IGNORED_SUBDIR_NAMES,
    IMG_EXTS,
    compute_run_analytics,
    discover_inputs,
    discover_validation_subset,
    inspect_dataset_folder,
    load_cat_dog_training_report,
    resolve_label_from_parts,
)
from app.pipeline import (
    DEVICE,
    GPU_NAME,
    IS_CUDA,
    build_zip_bytes,
    clear_model_caches,
    load_rgb_pil,
    match_bird_detection,
    match_bird_segmentation,
    pil_to_data_url,
    run_integrated_pipeline,
    run_integrated_pipeline_stream,
    save_exam_folder,
    save_match_result,
)
from app.weights import REGISTRY, REPO_ROOT

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

MAX_ZIP_STORE = 15
MAX_RUN_STORE = 10
MAX_IMAGE_BYTES = 25 * 1024 * 1024

_STORE_LOCK = threading.Lock()
_ZIP_STORE: "OrderedDict[str, Tuple[str, Any]]" = OrderedDict()
_RUN_STORE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_ACTIVE_CANCELS: Dict[str, threading.Event] = {}


def _store_zip(download_name: str, data_or_dir: Any, run_id: Optional[str] = None) -> str:
    rid = run_id or uuid.uuid4().hex[:12]
    with _STORE_LOCK:
        while len(_ZIP_STORE) >= MAX_ZIP_STORE:
            _ZIP_STORE.popitem(last=False)
        _ZIP_STORE[rid] = (download_name, data_or_dir)
    return rid


def _store_run(run_id: str, run_data: Dict[str, Any]) -> None:
    with _STORE_LOCK:
        while len(_RUN_STORE) >= MAX_RUN_STORE:
            _RUN_STORE.popitem(last=False)
        _RUN_STORE[run_id] = run_data


def _parse_bool(raw: Optional[str], default: bool) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _parse_optional_bool(raw: Optional[str]) -> Optional[bool]:
    if raw is None or str(raw).strip().lower() in ("", "auto", "none"):
        return None
    return _parse_bool(raw, False)


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid float value: {raw!r}") from exc


def _parse_optional_int(raw: Optional[str]) -> Optional[int]:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        v = int(raw)
        return v if v > 0 else None
    except ValueError:
        return None


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "chart.png"


def _resolve_output_dir(raw: Optional[str], default_sub: str) -> Path:
    text = (raw or "").strip().strip('"')
    if not text:
        return (REPO_ROOT / "outputs" / default_sub).resolve()
    p = Path(text)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    return p


async def _read_upload_checked(upload: UploadFile) -> bytes:
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Empty file uploaded: {upload.filename}")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds 25 MB limit: {upload.filename}")
    return data


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"data: {json.dumps({'event': event, **data})}\n\n"


class PathRequest(BaseModel):
    path: str


class BrowseRequest(BaseModel):
    kind: str = "folder"  # "folder" or "file"


class SaveChartRequest(BaseModel):
    output_dir: str
    filename: str
    data_url: str


class SaveMatchRequest(BaseModel):
    output_dir: str
    anchor_name: str
    threshold: float = 0.55
    results: Dict[str, Any]


app = FastAPI(
    title="Animal Recognition",
    version="2.0.0",
    description="Local 6-stage exam pipeline and 3-sheet architectural blueprint studio.",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    models = REGISTRY.status_report()
    ready_count = sum(1 for m in models if m["available"])
    default_ds = str(DEFAULT_DATASET_ROOT.resolve()) if DEFAULT_DATASET_ROOT.is_dir() else ""
    birds_img_dir = DEFAULT_DATASET_ROOT / "Birds" / "images"
    default_support = str(birds_img_dir.resolve()) if birds_img_dir.is_dir() else ""
    return {
        "status": "ok",
        "device": str(DEVICE),
        "is_cuda": IS_CUDA,
        "gpu_name": GPU_NAME,
        "default_output_dir": str((REPO_ROOT / "outputs" / "exam_run").resolve()),
        "default_match_output_dir": str((REPO_ROOT / "outputs" / "bird_match").resolve()),
        "default_dataset_dir": default_ds,
        "default_bird_support_dir": default_support,
        "default_bird_shots": 5,
        "models_ready": ready_count,
        "models_total": len(models),
        "models": models,
    }


@app.get("/api/samples")
def api_samples() -> Dict[str, Any]:
    samples_root = (APP_DIR / "static" / "samples").resolve()
    return {
        "pipeline_dir": str(samples_root),
        "pipeline": [
            {"filename": "bird_demo.jpg", "path": str((samples_root / "bird_demo.jpg").resolve()), "url": "/static/samples/bird_demo.jpg"},
            {"filename": "cat_demo.jpg", "path": str((samples_root / "cat_demo.jpg").resolve()), "url": "/static/samples/cat_demo.jpg"},
            {"filename": "dog_demo.jpg", "path": str((samples_root / "dog_demo.jpg").resolve()), "url": "/static/samples/dog_demo.jpg"},
        ],
        "matcher_dir": str((samples_root / "matcher").resolve()),
        "matcher": {
            "anchor": {
                "filename": "anchor.jpg",
                "path": str((samples_root / "matcher" / "anchor.jpg").resolve()),
                "url": "/static/samples/matcher/anchor.jpg",
            },
            "candidates": [
                {"filename": "cand_1_match.jpg", "url": "/static/samples/matcher/cand_1_match.jpg"},
                {"filename": "cand_2.jpg", "url": "/static/samples/matcher/cand_2.jpg"},
                {"filename": "cand_3.jpg", "url": "/static/samples/matcher/cand_3.jpg"},
                {"filename": "cand_4.jpg", "url": "/static/samples/matcher/cand_4.jpg"},
            ],
        },
    }


@app.get("/api/benchmarks")
def api_benchmarks() -> Dict[str, Any]:
    cat_dog_report = load_cat_dog_training_report()
    # Exact verified notebook & JSON/.npy metrics for CVDatasetFall26
    return {
        "dataset": {
            "name": "CVDatasetFall26",
            "total_images": 17263,
            "dedup_removed": 1,
            "birds": {"subclasses": 195, "images": 11431},
            "cats": {"subclasses": 9, "images": 1714},
            "dogs": {"subclasses": 21, "images": 4119},
        },
        "tasks": {
            "classification": {
                "label": "Classification",
                "default_model": "convnext_tiny",
                "models": {
                    "convnext_tiny": {
                        "pill": "ConvNeXt-Tiny",
                        "title": "ConvNeXt-Tiny",
                        "subtitle": "Validation · 3,453 images",
                        "kpis": [
                            {"label": "Accuracy", "value": "99.97%"},
                            {"label": "Macro F1", "value": "99.94%"},
                            {"label": "Time per image", "value": "3.13 ms"},
                        ],
                        "left_kind": "confusion_matrix",
                        "left_title": "Confusion matrix",
                        "confusion_matrix": {
                            "labels": ["Bird", "Cat", "Dog"],
                            "counts": [[2288, 1, 0], [0, 345, 0], [0, 0, 819]],
                            "row_pcts": [[99.96, 0.04, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]],
                            "max_val": 2288,
                        },
                        "right_title": "Accuracy per class",
                        "bars": [
                            {"label": "Bird", "value": 99.96, "display": "99.96%"},
                            {"label": "Cat", "value": 100.0, "display": "100%"},
                            {"label": "Dog", "value": 100.0, "display": "100%"},
                        ],
                    },
                    "efficientnet_b0": {
                        "pill": "EfficientNet-B0",
                        "title": "EfficientNet-B0",
                        "subtitle": "Validation · 3,453 images",
                        "kpis": [
                            {"label": "Accuracy", "value": "99.94%"},
                            {"label": "Macro F1", "value": "99.88%"},
                            {"label": "Time per image", "value": "3.24 ms"},
                        ],
                        "left_kind": "confusion_matrix",
                        "left_title": "Confusion matrix",
                        "confusion_matrix": {
                            "labels": ["Bird", "Cat", "Dog"],
                            "counts": [[2288, 1, 0], [0, 344, 1], [0, 0, 819]],
                            "row_pcts": [[99.96, 0.04, 0.0], [0.0, 99.71, 0.29], [0.0, 0.0, 100.0]],
                            "max_val": 2288,
                        },
                        "right_title": "Accuracy per class",
                        "bars": [
                            {"label": "Bird", "value": 99.96, "display": "99.96%"},
                            {"label": "Cat", "value": 99.71, "display": "99.71%"},
                            {"label": "Dog", "value": 100.0, "display": "100%"},
                        ],
                    },
                    "ensemble_ext": {
                        "pill": "Ensemble 65/35 (13k ext)",
                        "title": "Ensemble 65/35",
                        "subtitle": "Unseen external test · 13,344 images (4,149 bird · 4,015 cat · 5,180 dog)",
                        "kpis": [
                            {"label": "Accuracy", "value": "98.83%"},
                            {"label": "Macro F1", "value": "98.83%"},
                            {"label": "Mistakes", "value": "156 / 13,344"},
                        ],
                        "left_kind": "table",
                        "left_title": "External 13,344-image comparison",
                        "table": {
                            "headers": ["Model", "Accuracy", "Macro F1", "Mistakes", "ms/img"],
                            "rows": [
                                ["Ensemble (65/35)", "98.83%", "98.83%", "156", "65.0"],
                                ["ConvNeXt-Tiny", "98.70%", "98.70%", "173", "72.2"],
                                ["EfficientNet-B0", "98.08%", "98.08%", "256", "45.0"],
                            ],
                        },
                        "right_title": "External test accuracy",
                        "bars": [
                            {"label": "Ensemble (65/35)", "value": 98.83, "display": "98.83%"},
                            {"label": "ConvNeXt-Tiny", "value": 98.70, "display": "98.70%"},
                            {"label": "EfficientNet-B0", "value": 98.08, "display": "98.08%"},
                        ],
                    },
                },
            },
            "detection": {
                "label": "Detection",
                "default_model": "yolo11m",
                "models": {
                    "yolo11m": {
                        "pill": "YOLO11m",
                        "title": "YOLO11m",
                        "subtitle": "Validation · 2,287 bird images (20.05M params)",
                        "kpis": [
                            {"label": "mAP50", "value": "98.92%"},
                            {"label": "mAP50-95", "value": "91.07%"},
                            {"label": "Time per image", "value": "20.6 ms"},
                        ],
                        "left_kind": "table",
                        "left_title": "Course val vs Birdies external (2,006)",
                        "table": {
                            "headers": ["Metric", "YOLO11m", "YOLOv8n", "Faster R-CNN"],
                            "rows": [
                                ["Precision", "98.56%", "99.01%", "99.56%"],
                                ["Recall", "98.94%", "99.26%", "99.48%"],
                                ["mAP50", "98.92%", "98.94%", "99.78%"],
                                ["mAP50-95", "91.07%", "90.68%", "91.25%"],
                                ["Mean crop IoU", "93.26%", "93.06%", "94.02%"],
                                ["Birdies mAP50", "98.7%", "98.8%", "—"],
                                ["Birdies mAP50-95", "82.9%", "82.4%", "—"],
                                ["Missed (retry)", "0 / 2,006", "1 / 2,006", "0 / 2,287"],
                            ],
                        },
                        "right_title": "IoU thresholds (course val)",
                        "bars": [
                            {"label": "IoU ≥ 0.50", "value": 99.21, "display": "99.21%"},
                            {"label": "IoU ≥ 0.75", "value": 95.89, "display": "95.89%"},
                            {"label": "Mean IoU", "value": 93.26, "display": "93.26%"},
                            {"label": "IoU ≥ 0.90", "value": 83.82, "display": "83.82%"},
                        ],
                    },
                    "yolov8n": {
                        "pill": "YOLOv8n",
                        "title": "YOLOv8n",
                        "subtitle": "Validation · 2,287 bird images (3.14M params)",
                        "kpis": [
                            {"label": "mAP50", "value": "98.94%"},
                            {"label": "mAP50-95", "value": "90.68%"},
                            {"label": "Time per image", "value": "2.96 ms"},
                        ],
                        "left_kind": "table",
                        "left_title": "Detection benchmark comparison",
                        "table": {
                            "headers": ["Metric", "YOLOv8n", "YOLO11m", "Faster R-CNN"],
                            "rows": [
                                ["Precision", "99.01%", "98.56%", "99.56%"],
                                ["Recall", "99.26%", "98.94%", "99.48%"],
                                ["mAP50", "98.94%", "98.92%", "99.78%"],
                                ["mAP50-95", "90.68%", "91.07%", "91.25%"],
                                ["Mean crop IoU", "93.06%", "93.26%", "94.02%"],
                                ["Birdies mAP50-95", "82.4%", "82.9%", "—"],
                                ["Speed (ms/img)", "2.96 ms", "20.6 ms", "84.4 ms"],
                            ],
                        },
                        "right_title": "IoU thresholds (course val)",
                        "bars": [
                            {"label": "IoU ≥ 0.50", "value": 99.17, "display": "99.17%"},
                            {"label": "IoU ≥ 0.75", "value": 95.54, "display": "95.54%"},
                            {"label": "Mean IoU", "value": 93.06, "display": "93.06%"},
                            {"label": "IoU ≥ 0.90", "value": 84.22, "display": "84.22%"},
                        ],
                    },
                    "faster_rcnn": {
                        "pill": "Faster R-CNN",
                        "title": "Faster R-CNN (ResNet50-FPN-v2)",
                        "subtitle": "Validation · 2,287 bird images (43.26M params · reference)",
                        "kpis": [
                            {"label": "mAP50", "value": "99.78%"},
                            {"label": "mAP50-95", "value": "91.25%"},
                            {"label": "Time per image", "value": "84.4 ms"},
                        ],
                        "left_kind": "table",
                        "left_title": "Two-stage reference vs YOLO",
                        "table": {
                            "headers": ["Metric", "Faster R-CNN", "YOLO11m", "YOLOv8n"],
                            "rows": [
                                ["Precision", "99.56%", "98.56%", "99.01%"],
                                ["Recall", "99.48%", "98.94%", "99.26%"],
                                ["mAP50", "99.78%", "98.92%", "98.94%"],
                                ["mAP50-95", "91.25%", "91.07%", "90.68%"],
                                ["Mean crop IoU", "94.02%", "93.26%", "93.06%"],
                                ["Missed (course)", "0 / 2,287", "1 / 2,287", "4 / 2,287"],
                            ],
                        },
                        "right_title": "IoU thresholds (course val)",
                        "bars": [
                            {"label": "IoU ≥ 0.50", "value": 99.65, "display": "99.65%"},
                            {"label": "IoU ≥ 0.75", "value": 97.77, "display": "97.77%"},
                            {"label": "Mean IoU", "value": 94.02, "display": "94.02%"},
                            {"label": "IoU ≥ 0.90", "value": 87.93, "display": "87.93%"},
                        ],
                    },
                },
            },
            "segmentation": {
                "label": "Segmentation",
                "default_model": "segformer_b2",
                "models": {
                    "segformer_b2": {
                        "pill": "SegFormer-B2",
                        "title": "SegFormer-B2 (MiT-B2)",
                        "subtitle": "Validation · 3,453 images · 320×320 · 40 epochs",
                        "kpis": [
                            {"label": "Val mIoU", "value": "94.31%"},
                            {"label": "Val Loss", "value": "0.0624"},
                            {"label": "Classes", "value": "4 (bg + 3)"},
                        ],
                        "left_kind": "table",
                        "left_title": "SegFormer-B2 vs U-Net (ResNet34)",
                        "table": {
                            "headers": ["Class", "SegFormer-B2", "U-Net (R34)", "Delta"],
                            "rows": [
                                ["Mean IoU", "94.31%", "93.06%", "+1.25%"],
                                ["Background", "97.90%", "97.50%", "+0.40%"],
                                ["Bird", "92.50%", "91.50%", "+1.00%"],
                                ["Cat", "93.50%", "91.40%", "+2.10%"],
                                ["Dog", "93.40%", "91.80%", "+1.60%"],
                            ],
                        },
                        "right_title": "IoU per class",
                        "bars": [
                            {"label": "Background", "value": 97.9, "display": "97.9%"},
                            {"label": "Cat", "value": 93.5, "display": "93.5%"},
                            {"label": "Dog", "value": 93.4, "display": "93.4%"},
                            {"label": "Bird", "value": 92.5, "display": "92.5%"},
                        ],
                    },
                    "unet_r34": {
                        "pill": "U-Net (ResNet34)",
                        "title": "U-Net (ResNet34)",
                        "subtitle": "Validation · 3,453 images · 320×320 · 40 epochs",
                        "kpis": [
                            {"label": "Val mIoU", "value": "93.06%"},
                            {"label": "Val Loss", "value": "0.0778"},
                            {"label": "Classes", "value": "4 (bg + 3)"},
                        ],
                        "left_kind": "table",
                        "left_title": "U-Net (ResNet34) vs SegFormer-B2",
                        "table": {
                            "headers": ["Class", "U-Net (R34)", "SegFormer-B2", "Delta"],
                            "rows": [
                                ["Mean IoU", "93.06%", "94.31%", "−1.25%"],
                                ["Background", "97.50%", "97.90%", "−0.40%"],
                                ["Bird", "91.50%", "92.50%", "−1.00%"],
                                ["Cat", "91.40%", "93.50%", "−2.10%"],
                                ["Dog", "91.80%", "93.40%", "−1.60%"],
                            ],
                        },
                        "right_title": "IoU per class",
                        "bars": [
                            {"label": "Background", "value": 97.5, "display": "97.5%"},
                            {"label": "Dog", "value": 91.8, "display": "91.8%"},
                            {"label": "Bird", "value": 91.5, "display": "91.5%"},
                            {"label": "Cat", "value": 91.4, "display": "91.4%"},
                        ],
                    },
                },
            },
            "bird_fewshot": {
                "label": "Bird few-shot",
                "default_model": "frn_seg",
                "models": {
                    "frn_seg": {
                        "pill": "FRN ResNet-12",
                        "title": "FRN ResNet-12 (Segmented)",
                        "subtitle": "195 species · 5-way episodic (7,973 / 1,729 / 1,729)",
                        "kpis": [
                            {"label": "10-Shot Val", "value": "96.84%"},
                            {"label": "10-Shot Test", "value": "95.74%"},
                            {"label": "SegFormer Masks", "value": "87.49%"},
                        ],
                        "left_kind": "table",
                        "left_title": "All bird few-shot models",
                        "table": {
                            "headers": ["Model", "Branch", "1-Shot", "5-Shot", "10-Shot", "OOD / Seg"],
                            "rows": [
                                ["FRN ResNet-12", "Seg", "95.12%", "95.96%", "96.84%", "87.49% (SF)"],
                                ["ResNet34 GeM", "Det", "83.08%", "93.29%", "—", "87.21% (Ext)"],
                                ["ResNet18 Proto", "Seg", "73.40%", "87.96%", "90.04%", "—"],
                                ["ResNet18 Proto", "Det", "76.33%", "88.83%", "—", "80.47% (Ext)"],
                                ["DN4", "Seg", "64.68%", "70.44%", "71.60%", "—"],
                            ],
                        },
                        "right_title": "Best accuracy comparison",
                        "bars": [
                            {"label": "FRN ResNet-12 (10-shot)", "value": 96.84, "display": "96.84%"},
                            {"label": "ResNet34 GeM (5-shot)", "value": 93.29, "display": "93.29%"},
                            {"label": "ResNet18 Seg (10-shot)", "value": 90.04, "display": "90.04%"},
                            {"label": "ResNet18 Det (5-shot)", "value": 88.83, "display": "88.83%"},
                            {"label": "DN4 Seg (10-shot)", "value": 71.60, "display": "71.60%"},
                        ],
                    },
                    "resnet34_det": {
                        "pill": "ResNet34 Det",
                        "title": "ResNet34 GeM+BNNeck (Detected)",
                        "subtitle": "39 unseen species · 300 episodes · SimpleShot + Flip-TTA",
                        "kpis": [
                            {"label": "5-Shot Acc", "value": "93.29%"},
                            {"label": "1-Shot Acc", "value": "83.08%"},
                            {"label": "ROC-AUC", "value": "92.87%"},
                        ],
                        "left_kind": "table",
                        "left_title": "Ablation (39 unseen bird species)",
                        "table": {
                            "headers": ["Config", "5-Shot", "1-Shot", "BalAcc", "Thr"],
                            "rows": [
                                ["Raw Embeddings", "93.09%", "81.60%", "84.53%", "0.120"],
                                ["+ Flip-TTA", "93.29%", "82.37%", "85.36%", "0.125"],
                                ["+ SimpleShot Center", "93.29%", "83.08%", "86.14%", "0.105"],
                                ["+ Power(0.5)", "93.21%", "82.24%", "85.19%", "0.120"],
                                ["25 Indian Birds (OOD)", "87.21%", "70.41%", "78.20%", "0.105"],
                            ],
                        },
                        "right_title": "Match / reject & episodic",
                        "bars": [
                            {"label": "5-Shot (Unseen 39)", "value": 93.29, "display": "93.29%"},
                            {"label": "Pairwise ROC-AUC", "value": 92.87, "display": "92.87%"},
                            {"label": "5-Shot (Indian 25)", "value": 87.21, "display": "87.21%"},
                            {"label": "Match/Reject BalAcc", "value": 86.14, "display": "86.14%"},
                            {"label": "1-Shot (Unseen 39)", "value": 83.08, "display": "83.08%"},
                        ],
                    },
                    "resnet18_det": {
                        "pill": "ResNet18 Det",
                        "title": "ResNet18 ProtoNet (Detected)",
                        "subtitle": "39 unseen species · 300 episodes · Scratch 15-way",
                        "kpis": [
                            {"label": "5-Shot Acc", "value": "88.83%"},
                            {"label": "1-Shot Acc", "value": "76.33%"},
                            {"label": "BalAcc @ 0.55", "value": "82.09%"},
                        ],
                        "left_kind": "table",
                        "left_title": "Crop & threshold verification",
                        "table": {
                            "headers": ["Test Condition", "Score", "Notes"],
                            "rows": [
                                ["5-Way 5-Shot (GT crops)", "88.83%", "±0.85% (300 ep)"],
                                ["5-Way 5-Shot (YOLO11m)", "88.80%", "margin 0.00"],
                                ["5-Way 1-Shot (GT crops)", "76.33%", "±1.41% (300 ep)"],
                                ["Same-species match (TPR)", "78.22%", "thr = 0.55"],
                                ["Diff-species reject (TNR)", "85.97%", "thr = 0.55"],
                                ["25 Indian Birds (OOD)", "80.47%", "±1.07%"],
                            ],
                        },
                        "right_title": "Accuracy breakdown",
                        "bars": [
                            {"label": "5-Shot (GT crops)", "value": 88.83, "display": "88.83%"},
                            {"label": "5-Shot (YOLO11m)", "value": 88.80, "display": "88.80%"},
                            {"label": "Diff-species TNR", "value": 85.97, "display": "85.97%"},
                            {"label": "Balanced Accuracy", "value": 82.09, "display": "82.09%"},
                            {"label": "1-Shot (GT crops)", "value": 76.33, "display": "76.33%"},
                        ],
                    },
                    "resnet18_seg": {
                        "pill": "ResNet18 Seg",
                        "title": "ResNet18 ProtoNet (Segmented)",
                        "subtitle": "195 species · 5-way episodic (black-BG masks)",
                        "kpis": [
                            {"label": "10-Shot Val", "value": "90.04%"},
                            {"label": "5-Shot Val", "value": "87.96%"},
                            {"label": "1-Shot Val", "value": "73.40%"},
                        ],
                        "left_kind": "table",
                        "left_title": "Segmented few-shot comparison",
                        "table": {
                            "headers": ["Model", "1-Shot", "5-Shot", "10-Shot"],
                            "rows": [
                                ["FRN ResNet-12", "95.12%", "95.96%", "96.84%"],
                                ["ResNet18 ProtoNet", "73.40%", "87.96%", "90.04%"],
                                ["DN4", "64.68%", "70.44%", "71.60%"],
                            ],
                        },
                        "right_title": "Val accuracy by shot",
                        "bars": [
                            {"label": "10-Shot Val", "value": 90.04, "display": "90.04%"},
                            {"label": "5-Shot Val", "value": 87.96, "display": "87.96%"},
                            {"label": "1-Shot Val", "value": 73.40, "display": "73.40%"},
                        ],
                    },
                },
            },
            "cat_dog": {
                "label": "Cat and dog breed",
                "reports": cat_dog_report,
            },
        },
        # Backward-compatible flat fields
        "stage1_val_cm": {
            "labels": ["bird", "cat", "dog"],
            "counts": [[2288, 1, 0], [0, 345, 0], [0, 0, 819]],
            "row_pcts": [[99.96, 0.04, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]],
            "max_val": 2288,
            "title": "Stage 1 · ConvNeXt-Tiny Validation Confusion Matrix (n=3,453)",
        },
    }


@app.post("/api/inspect-path")
def api_inspect_path(req: PathRequest) -> Dict[str, Any]:
    try:
        info = discover_inputs(req.path, max_images=None)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Generate up to 6 evenly spaced sample thumbnails for immediate visual confirmation
    items = info.get("items") or []
    sample_previews: List[Dict[str, Any]] = []
    if items:
        k = min(6, len(items))
        if len(items) <= k:
            chosen = items
        else:
            step = (len(items) - 1) / float(k - 1)
            chosen = [items[int(round(i * step))] for i in range(k)]
        for it in chosen:
            thumb_b64 = None
            size_px = None
            try:
                pil_img = load_rgb_pil(it["path"])
                size_px = [pil_img.width, pil_img.height]
                thumb_b64 = pil_to_data_url(pil_img, max_side=240, fmt="JPEG", quality=76)
            except Exception:
                pass
            sample_previews.append({
                "filename": it["filename"],
                "true_parent": it["true_parent"],
                "true_subclass": it["true_subclass"],
                "size": size_px,
                "thumb_b64": thumb_b64,
            })

    ds_meta = {"families": {}, "val_available": False, "val_count": 0, "val_source": None}
    try:
        ds_meta = inspect_dataset_folder(req.path)
    except Exception:
        pass

    return {
        "ok": True,
        "path": info["path"],
        "is_file": info["is_file"],
        "count": info["count"],
        "mode": info["mode"],
        "has_parent_gt": info["has_parent_gt"],
        "has_subclass_gt": info["has_subclass_gt"],
        "parent_classes": info["parent_classes"],
        "subclass_count": info["subclass_count"],
        "sample_filenames": info["sample_filenames"],
        "sample_previews": sample_previews,
        "families": ds_meta["families"],
        "val_available": ds_meta["val_available"],
        "val_count": ds_meta["val_count"],
        "val_source": ds_meta["val_source"],
    }


@app.get("/api/local-thumb")
def api_local_thumb(path: str = Query(..., description="Absolute path to a local image file")) -> Response:
    p = Path(path.strip().strip('"'))
    if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
        raise HTTPException(status_code=404, detail="Image not found.")
    try:
        img = load_rgb_pil(p)
        img.thumbnail((96, 96))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=76, optimize=True)
        return Response(content=buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/browse")
def api_browse(req: BrowseRequest) -> Dict[str, Any]:
    kind = "file" if req.kind == "file" else "folder"
    if kind == "folder":
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "print(filedialog.askdirectory(title='Select Folder') or '')"
        )
    else:
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "print(filedialog.askopenfilename(title='Select Image or CSV', "
            "filetypes=[('Images & CSV', '*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff *.csv'), ('All files', '*.*')]) or '')"
        )
    try:
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
        selected = (res.stdout or "").strip()
        return {"canceled": not bool(selected), "path": selected}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Native file dialog failed: {exc}") from exc


@app.post("/api/open-folder")
def api_open_folder(req: PathRequest) -> Dict[str, Any]:
    p = Path(req.path.strip().strip('"'))
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    if not p.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder does not exist yet: {p}")
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(p))
        else:
            subprocess.Popen(["xdg-open", str(p)])
        return {"ok": True, "path": str(p)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/save-chart-png")
def api_save_chart_png(req: SaveChartRequest) -> Dict[str, Any]:
    if "," not in req.data_url:
        raise HTTPException(status_code=400, detail="Invalid PNG data URL.")
    out_dir = _resolve_output_dir(req.output_dir, "exam_run") / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = _safe_filename(req.filename)
    if not fname.lower().endswith(".png"):
        fname += ".png"
    target = out_dir / fname
    raw = base64.b64decode(req.data_url.split(",", 1)[1])
    target.write_bytes(raw)
    return {"ok": True, "path": str(target)}


@app.post("/api/run-stream")
async def api_run_stream(
    local_path: Optional[str] = Form(None),
    files: Optional[List[UploadFile]] = File(None),
    output_dir: Optional[str] = Form(None),
    stage1_model: str = Form("convnext"),
    detector_model: str = Form("yolo11m"),
    seg_arch: str = Form("segformer"),
    bird_det_enabled: str = Form("true"),
    bird_seg_enabled: str = Form("true"),
    bird_primary: str = Form("seg"),
    bird_det_model: str = Form("resnet34"),
    bird_seg_model: str = Form("frn"),
    bird_enhancement: str = Form("tight_flip"),
    bird_support_dir: Optional[str] = Form(None),
    bird_shots: Optional[str] = Form("5"),
    cat_dog_seg_enabled: str = Form("true"),
    cat_dog_arch: str = Form("auto"),
    cat_dog_tta: str = Form("auto"),
    seg_tta: str = Form("true"),
    subset: str = Form("all"),
    max_images: Optional[str] = Form(None),
) -> StreamingResponse:
    shots_val = _parse_optional_int(bird_shots) or 5
    options: Dict[str, Any] = {
        "stage1_model": stage1_model,
        "detector_model": detector_model,
        "seg_arch": seg_arch,
        "bird_det_enabled": _parse_bool(bird_det_enabled, True),
        "bird_seg_enabled": _parse_bool(bird_seg_enabled, True),
        "bird_primary": bird_primary,
        "bird_det_model": bird_det_model,
        "bird_seg_model": bird_seg_model,
        "bird_enhancement": bird_enhancement,
        "bird_shots": shots_val,
        "custom_bird_support_dir": (bird_support_dir or "").strip() or None,
        "cat_dog_seg_enabled": _parse_bool(cat_dog_seg_enabled, True),
        "cat_dog_arch": cat_dog_arch,
        "cat_dog_tta": _parse_optional_bool(cat_dog_tta),
        "seg_tta": _parse_bool(seg_tta, True),
    }
    max_n = _parse_optional_int(max_images)
    out_root = _resolve_output_dir(output_dir, "exam_run")
    want_val_only = str(subset or "all").strip().lower() in ("val", "validation", "val_only")

    # Gather inputs before streaming begins so validation errors return clean HTTP 400
    work_items: List[Dict[str, Any]] = []
    gt_mode = "unlabeled"
    subset_source: Optional[str] = None
    if local_path and local_path.strip():
        try:
            if want_val_only:
                disc = discover_validation_subset(local_path.strip(), max_images=max_n)
                subset_source = disc.get("subset_source")
            else:
                disc = discover_inputs(local_path.strip(), max_images=max_n)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not disc["items"]:
            raise HTTPException(status_code=400, detail="No valid images found at local path.")
        gt_mode = disc["mode"]
        for it in disc["items"]:
            work_items.append({
                "filename": it["filename"],
                "path": it["path"],
                "bytes": None,
                "true_parent": it["true_parent"],
                "true_subclass": it["true_subclass"],
            })
    elif files:
        for up in files:
            raw_name = (up.filename or "image.jpg").replace("\\", "/")
            parts = tuple(p for p in raw_name.split("/") if p and p not in (".", ".."))
            if not parts:
                continue
            leaf = parts[-1]
            ext = Path(leaf).suffix.lower()
            if ext not in IMG_EXTS:
                continue
            if {p.lower() for p in parts[:-1]} & IGNORED_SUBDIR_NAMES:
                continue
            raw = await up.read()
            if not raw:
                continue
            if len(raw) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail=f"File exceeds 25 MB limit: {leaf}")
            tp, ts = resolve_label_from_parts(parts)
            work_items.append({
                "filename": leaf,
                "path": None,
                "bytes": raw,
                "true_parent": tp,
                "true_subclass": ts,
            })
            if max_n and len(work_items) >= max_n:
                break
        if not work_items:
            raise HTTPException(status_code=400, detail="No valid image files found in upload.")
        if any(it["true_parent"] or it["true_subclass"] for it in work_items):
            gt_mode = "labeled"
    else:
        raise HTTPException(status_code=400, detail="Provide either a local path or upload at least one image.")

    run_id = uuid.uuid4().hex[:12]
    cancel_ev = threading.Event()
    with _STORE_LOCK:
        _ACTIVE_CANCELS[run_id] = cancel_ev

    is_batch_slim = len(work_items) > 25
    options["include_images"] = not is_batch_slim

    def _is_correct(true_p: Optional[str], true_s: Optional[str], pred_p: str, pred_s: str) -> Optional[bool]:
        if true_s:
            return true_s.strip().lower() == (pred_s or "").strip().lower()
        if true_p:
            return true_p.strip().lower() == (pred_p or "").strip().lower()
        return None

    def event_generator() -> Generator[str, None, None]:
        from urllib.parse import quote

        out_root.mkdir(parents=True, exist_ok=True)
        total = len(work_items)
        yield _sse("run_start", {
            "run_id": run_id,
            "total": total,
            "output_dir": str(out_root),
            "ground_truth_mode": gt_mode,
            "subset_source": subset_source,
            "slim_mode": is_batch_slim,
        })

        records: List[Dict[str, Any]] = []
        zip_files: Dict[str, bytes] = {}
        seen_stems: Dict[str, int] = {}
        failed_count = 0
        canceled = False

        try:
            for idx, it in enumerate(work_items, start=1):
                if cancel_ev.is_set():
                    canceled = True
                    break
                fname = it["filename"]
                yield _sse("image_start", {"run_id": run_id, "index": idx, "total": total, "filename": fname, "failed_count": failed_count})
                try:
                    raw = it["bytes"] if it["bytes"] is not None else Path(it["path"]).read_bytes()
                    final_payload = None
                    exam_files = None
                    for step_evt in run_integrated_pipeline_stream(raw, filename=fname, options=options):
                        ev_name = step_evt["event"]
                        if ev_name in ("stage1", "stage2", "stage3"):
                            if not is_batch_slim:
                                yield _sse(ev_name, {"index": idx, "filename": fname, "data": step_evt["data"]})
                        elif ev_name == "complete":
                            final_payload = step_evt["payload"]
                            exam_files = step_evt["exam_files"]

                    assert final_payload is not None and exam_files is not None
                    base_stem = Path(fname).stem or "image"
                    cnt = seen_stems.get(base_stem, 0) + 1
                    seen_stems[base_stem] = cnt
                    folder_name = base_stem if cnt == 1 else f"{base_stem}_{cnt}"
                    saved_dir = save_exam_folder(out_root, folder_name, exam_files)
                    if not is_batch_slim:
                        for arc_name, arc_data in exam_files.items():
                            zip_files[f"{folder_name}/{arc_name}"] = arc_data

                    pred_parent = final_payload["parent"]["label"] or "unknown"
                    pred_sub = final_payload["verdict"]["subclass"]
                    corr = _is_correct(it["true_parent"], it["true_subclass"], pred_parent, pred_sub)
                    thumb_url = f"/api/local-thumb?path={quote(it['path'], safe='')}" if it.get("path") else None

                    rec: Dict[str, Any] = {
                        "filename": fname,
                        "src_path": it.get("path"),
                        "thumb_url": thumb_url,
                        "saved_dir": str(saved_dir),
                        "folder_name": folder_name,
                        "archive_files": sorted(exam_files.keys()),
                        "status": "ok",
                        "true_parent": it["true_parent"],
                        "true_subclass": it["true_subclass"],
                        "pred_parent": pred_parent,
                        "pred_subclass": pred_sub,
                        "pred_subclass_pretty": final_payload["verdict"]["subclass_pretty"],
                        "correct": corr,
                        "confidence": final_payload["verdict"]["confidence"],
                        "bird_det_pred": final_payload["bird_det_pred"],
                        "bird_seg_pred": final_payload["bird_seg_pred"],
                        "bird_branches_agree": final_payload.get("bird_branches_agree"),
                        "latencies": final_payload["latencies"],
                        "total_ms": final_payload["total_ms"],
                        "notes": final_payload["notes"],
                        "txt_content": final_payload["txt_content"],
                        "details_txt": final_payload["details_txt"],
                        "original_b64": final_payload["original_b64"],
                        "stage2": final_payload["stage2"],
                        "stage3": final_payload["stage3"],
                        "parent": final_payload["parent"],
                    }
                    if is_batch_slim:
                        rec["original_b64"] = None
                        rec["stage2"] = {}
                        rec["stage3"] = {}
                    records.append(rec)
                    yield _sse(
                        "image_done",
                        {
                            "run_id": run_id,
                            "index": idx,
                            "total": total,
                            "filename": fname,
                            "true_parent": it["true_parent"],
                            "true_subclass": it["true_subclass"],
                            "verdict": final_payload["verdict"],
                            "correct": corr,
                            "failed_count": failed_count,
                            "thumb_url": thumb_url,
                            "total_ms": final_payload["total_ms"],
                            "saved_dir": str(saved_dir),
                        },
                    )
                except Exception as exc:
                    failed_count += 1
                    records.append({
                        "filename": fname,
                        "src_path": it.get("path"),
                        "thumb_url": None,
                        "status": "error",
                        "true_parent": it["true_parent"],
                        "true_subclass": it["true_subclass"],
                        "pred_parent": "error",
                        "pred_subclass": str(exc),
                        "pred_subclass_pretty": str(exc),
                        "correct": False if (it["true_parent"] or it["true_subclass"]) else None,
                        "confidence": 0.0,
                        "total_ms": 0.0,
                        "notes": [str(exc)],
                    })
                    yield _sse("image_error", {"run_id": run_id, "index": idx, "total": total, "filename": fname, "failed_count": failed_count, "error": str(exc)})
        finally:
            with _STORE_LOCK:
                _ACTIVE_CANCELS.pop(run_id, None)

        analytics = compute_run_analytics(records)

        # Save slim summary.json and summary.csv directly into output folder
        slim_records = [
            {k: v for k, v in r.items() if k not in ("original_b64", "stage2", "stage3")}
            for r in records
        ]
        summary_json = json.dumps(
            {"output_dir": str(out_root), "options": options, "canceled": canceled, "analytics": analytics, "records": slim_records},
            indent=2,
        )
        (out_root / "summary.json").write_text(summary_json, encoding="utf-8")

        csv_buf = io.StringIO()
        w = csv.writer(csv_buf)
        w.writerow(["filename", "true_parent", "true_subclass", "pred_parent", "pred_subclass", "correct", "confidence_pct", "bird_det_pred", "bird_seg_pred", "total_ms", "saved_dir"])
        for r in slim_records:
            w.writerow([
                r["filename"], r.get("true_parent") or "", r.get("true_subclass") or "",
                r.get("pred_parent"), r.get("pred_subclass"), r.get("correct") if r.get("correct") is not None else "",
                r.get("confidence"), r.get("bird_det_pred") or "", r.get("bird_seg_pred") or "", r.get("total_ms"), r.get("saved_dir") or "",
            ])
        csv_text = csv_buf.getvalue()
        (out_root / "summary.csv").write_text(csv_text, encoding="utf-8")

        if is_batch_slim:
            _store_zip(f"{out_root.name}_outputs.zip", out_root, run_id=run_id)
        else:
            zip_files["summary.json"] = summary_json.encode("utf-8")
            zip_files["summary.csv"] = csv_text.encode("utf-8")
            _store_zip(f"{out_root.name}_outputs.zip", build_zip_bytes(zip_files), run_id=run_id)

        run_obj = {
            "run_id": run_id,
            "output_dir": str(out_root),
            "download_url": f"/api/download/{run_id}",
            "options": options,
            "count": len(records),
            "failed_count": failed_count,
            "canceled": canceled,
            "subset_source": subset_source,
            "analytics": analytics,
            "records": records,
        }
        _store_run(run_id, run_obj)

        yield _sse(
            "run_complete",
            {
                "run_id": run_id,
                "output_dir": str(out_root),
                "download_url": f"/api/download/{run_id}",
                "count": len(records),
                "failed_count": failed_count,
                "canceled": canceled,
                "analytics": analytics,
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/runs/{run_id}/cancel")
def api_cancel_run(run_id: str) -> Dict[str, Any]:
    with _STORE_LOCK:
        ev = _ACTIVE_CANCELS.get(run_id)
    if ev is None:
        return {"ok": False, "run_id": run_id, "note": "Run already finished or not found."}
    ev.set()
    return {"ok": True, "run_id": run_id}


@app.get("/api/runs/{run_id}/rows")
def api_get_run_rows(
    run_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    filter: str = Query("all"),
) -> Dict[str, Any]:
    with _STORE_LOCK:
        obj = _RUN_STORE.get(run_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    recs = obj["records"]
    flt = filter.strip().lower()
    if flt == "wrong":
        filtered = [r for r in recs if r.get("correct") is False or r.get("status") == "error"]
    elif flt == "correct":
        filtered = [r for r in recs if r.get("correct") is True]
    else:
        filtered = recs
    page = filtered[offset : offset + limit]
    slim_page = [
        {
            "filename": r.get("filename"),
            "thumb_url": r.get("thumb_url"),
            "pred_parent": r.get("pred_parent"),
            "true_parent": r.get("true_parent"),
            "true_subclass": r.get("true_subclass"),
            "pred_subclass": r.get("pred_subclass"),
            "pred_subclass_pretty": r.get("pred_subclass_pretty"),
            "confidence": r.get("confidence"),
            "correct": r.get("correct"),
            "status": r.get("status"),
            "total_ms": r.get("total_ms"),
        }
        for r in page
    ]
    return {"run_id": run_id, "total": len(filtered), "offset": offset, "limit": limit, "rows": slim_page}


@app.get("/api/runs")
def api_runs() -> Dict[str, Any]:
    with _STORE_LOCK:
        items = [
            {
                "run_id": rid,
                "output_dir": obj["output_dir"],
                "count": obj["count"],
                "has_ground_truth": obj["analytics"]["has_ground_truth"],
            }
            for rid, obj in reversed(list(_RUN_STORE.items()))
        ]
    return {"runs": items}


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> Dict[str, Any]:
    with _STORE_LOCK:
        obj = _RUN_STORE.get(run_id)
    if obj is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return obj


@app.post("/api/match-bird-local")
async def api_match_bird_local(
    anchor_path: Optional[str] = Form(None),
    candidates_path: Optional[str] = Form(None),
    anchor: Optional[UploadFile] = File(None),
    candidates: Optional[List[UploadFile]] = File(None),
    branch: str = Form("both"),
    detector_model: str = Form("yolo11m"),
    det_model: str = Form("resnet18"),
    seg_arch: str = Form("segformer"),
    seg_model: str = Form("frn"),
    enhancement: str = Form("tight_flip"),
    threshold: Optional[str] = Form(None),
) -> Dict[str, Any]:
    # Anchor
    anchor_res_path: Optional[Path] = None
    try:
        if anchor_path and anchor_path.strip():
            ap = Path(anchor_path.strip().strip('"'))
            if not ap.is_file():
                raise HTTPException(status_code=400, detail=f"Anchor image not found: {ap}")
            anchor_pil = load_rgb_pil(ap)
            anchor_name = ap.name
            anchor_res_path = ap.resolve()
        elif anchor is not None:
            anchor_pil = load_rgb_pil(await _read_upload_checked(anchor))
            anchor_name = Path((anchor.filename or "anchor.jpg").replace("\\", "/")).name
        else:
            raise HTTPException(status_code=400, detail="Provide an anchor image path or upload.")
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Anchor image unreadable: {exc}") from exc

    # Candidates
    cand_items: List[Tuple[str, Any]] = []
    try:
        if candidates_path and candidates_path.strip():
            cp = Path(candidates_path.strip().strip('"'))
            if not cp.exists():
                raise HTTPException(status_code=400, detail=f"Candidate path not found: {cp}")
            if cp.is_dir():
                for f in sorted(cp.rglob("*")):
                    if f.is_file() and f.suffix.lower() in IMG_EXTS:
                        if anchor_res_path and f.resolve() == anchor_res_path:
                            continue
                        rel = str(f.relative_to(cp)).replace("\\", "/")
                        cand_items.append((rel, load_rgb_pil(f)))
            elif cp.is_file() and cp.suffix.lower() in IMG_EXTS:
                cand_items.append((cp.name, load_rgb_pil(cp)))
        elif candidates:
            for c in candidates:
                cname = Path((c.filename or f"cand_{len(cand_items)+1}.jpg").replace("\\", "/")).name
                cand_items.append((cname, load_rgb_pil(await _read_upload_checked(c))))
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Candidate image unreadable: {exc}") from exc

    if not cand_items:
        raise HTTPException(status_code=400, detail="Provide candidate bird images or a non-empty folder.")
    if len(cand_items) > 40:
        cand_items = cand_items[:40]

    thr = _parse_optional_float(threshold)
    chosen_branch = branch.strip().lower()
    results: Dict[str, Any] = {}
    if chosen_branch in ("detection", "both"):
        results["detection"] = match_bird_detection(
            anchor_pil, cand_items, threshold=thr, detector_key=detector_model, det_model=det_model, anchor_label=anchor_name
        )
    if chosen_branch in ("segmentation", "both"):
        results["segmentation"] = match_bird_segmentation(
            anchor_pil, cand_items, model_type=seg_model, enhancement=enhancement, seg_arch=seg_arch, threshold=thr, anchor_label=anchor_name
        )

    return {
        "branch": chosen_branch,
        "anchor_filename": anchor_name,
        "candidate_count": len(cand_items),
        "results": results,
    }


@app.post("/api/match-bird-save")
def api_match_bird_save(req: SaveMatchRequest) -> Dict[str, Any]:
    out = _resolve_output_dir(req.output_dir, "bird_match")
    saved = save_match_result(out, req.anchor_name, req.results, threshold=req.threshold)
    return {"ok": True, "path": str(saved)}


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    stage1_model: str = Form("convnext"),
    detector_model: str = Form("yolo11m"),
    seg_tta: str = Form("true"),
    bird_seg_model: str = Form("frn"),
    bird_enhancement: str = Form("tight_flip"),
    cat_dog_mode: str = Form("segmented"),
    cat_dog_arch: str = Form("auto"),
    cat_dog_tta: str = Form("auto"),
) -> Dict[str, Any]:
    raw = await _read_upload_checked(file)
    options = {
        "stage1_model": stage1_model,
        "detector_model": detector_model,
        "seg_tta": _parse_bool(seg_tta, True),
        "bird_seg_model": bird_seg_model,
        "bird_enhancement": bird_enhancement,
        "cat_dog_seg_enabled": not str(cat_dog_mode).lower().startswith("orig"),
        "cat_dog_arch": cat_dog_arch,
        "cat_dog_tta": _parse_optional_bool(cat_dog_tta),
    }
    try:
        payload, exam_files = run_integrated_pipeline(raw, filename=file.filename or "image.jpg", options=options)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    stem = Path(file.filename or "image").stem or "image"
    run_id = _store_zip(f"{stem}_exam_deliverables.zip", build_zip_bytes(exam_files))
    payload["run_id"] = run_id
    payload["download_url"] = f"/api/download/{run_id}"
    payload["archive_files"] = sorted(exam_files.keys())
    return payload


@app.get("/api/download/{run_id}")
def api_download(run_id: str) -> StreamingResponse:
    with _STORE_LOCK:
        entry = _ZIP_STORE.get(run_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Download not found or expired.")
    filename, data_or_dir = entry
    if isinstance(data_or_dir, (bytes, bytearray)):
        return StreamingResponse(
            io.BytesIO(data_or_dir),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    folder = Path(data_or_dir)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Output folder no longer exists on disk.")

    def _build_folder_zip() -> Generator[bytes, None, None]:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fp in sorted(folder.rglob("*")):
                if fp.is_file():
                    zf.write(fp, arcname=str(fp.relative_to(folder)).replace("\\", "/"))
        buf.seek(0)
        while True:
            chunk = buf.read(1024 * 1024)
            if not chunk:
                break
            yield chunk

    return StreamingResponse(
        _build_folder_zip(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/reload-weights")
def api_reload_weights() -> Dict[str, Any]:
    clear_model_caches()
    models = REGISTRY.scan()
    ready_count = sum(1 for m in models if m["available"])
    return {
        "status": "ok",
        "models_ready": ready_count,
        "models_total": len(models),
        "models": models,
    }
