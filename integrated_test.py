"""Standalone CLI — Integrated Test Pipeline (Practical Exam Deliverable #3).

Runs Stage 1 -> Stage 2 (Bird Detection / Multiclass Segmentation, independently toggleable)
-> Stage 3 (Bird Few-Shot Det/Seg & Cat/Dog Breed Recognition) using the exact same engine
as the local web UI.

Examples:
    python integrated_test.py --input app/static/samples --output outputs/exam_run
    python integrated_test.py --input S:\\test_images --no-cat-dog-seg --bird-primary seg
    python integrated_test.py --input dataset_val.csv --output outputs/val_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from app.metrics import compute_run_analytics, discover_inputs
from app.pipeline import run_integrated_pipeline, save_exam_folder


def main() -> int:
    parser = argparse.ArgumentParser(description="Animal Recognition — Integrated Test Pipeline (CLI)")
    parser.add_argument("--input", required=True, help="Single image, folder, labeled dataset tree, or CSV file.")
    parser.add_argument("--output", default="outputs/integrated_run", help="Output directory for per-image folders & summary.")
    parser.add_argument("--stage1", choices=["convnext", "efficientnet", "ensemble"], default="convnext")
    parser.add_argument("--detector", choices=["yolo11m", "yolov8n"], default="yolo11m")
    parser.add_argument("--seg-arch", choices=["segformer", "unet"], default="segformer")

    parser.add_argument("--bird-det", dest="bird_det", action="store_true", default=True, help="Enable Bird Detection branch (02A->03A).")
    parser.add_argument("--no-bird-det", dest="bird_det", action="store_false", help="Disable Bird Detection branch.")
    parser.add_argument("--bird-seg", dest="bird_seg", action="store_true", default=True, help="Enable Bird Segmentation branch (02B->03B).")
    parser.add_argument("--no-bird-seg", dest="bird_seg", action="store_false", help="Disable Bird Segmentation branch.")
    parser.add_argument("--bird-primary", choices=["seg", "det"], default="seg", help="Which bird branch populates Line 2 of <name>.txt.")
    parser.add_argument("--bird-det-model", choices=["resnet34", "resnet18"], default="resnet34")
    parser.add_argument("--bird-seg-model", choices=["frn", "resnet18"], default="frn")
    parser.add_argument("--bird-enhancement", choices=["tight_flip", "tight", "flip", "none"], default="tight_flip")
    parser.add_argument("--bird-support", default=None, help="Optional custom <species>/*.jpg support directory for birds.")
    parser.add_argument("--bird-shots", type=int, default=5, help="Shots per species when using a custom support directory.")

    parser.add_argument("--cat-dog-seg", dest="cat_dog_seg", action="store_true", default=True, help="Use SegFormer before Cat/Dog recognition.")
    parser.add_argument("--no-cat-dog-seg", dest="cat_dog_seg", action="store_false", help="Skip segmentation for Cats/Dogs (use Original models).")
    parser.add_argument("--cat-dog-arch", choices=["auto", "ensemble", "convnext", "eva"], default="auto")
    parser.add_argument("--tta", dest="tta", action="store_true", default=None, help="Force 4x TTA on Cat/Dog.")
    parser.add_argument("--no-tta", dest="tta", action="store_false", help="Disable 4x TTA on Cat/Dog.")
    parser.add_argument("--seg-tta", dest="seg_tta", action="store_true", default=True)
    parser.add_argument("--no-seg-tta", dest="seg_tta", action="store_false")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit on number of images to process.")
    args = parser.parse_args()

    discovery = discover_inputs(args.input, max_images=args.max_images)
    items = discovery["items"]
    if not items:
        print(f"No valid images found at: {args.input}", file=sys.stderr)
        return 1

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    options: Dict[str, Any] = {
        "stage1_model": args.stage1,
        "detector_model": args.detector,
        "seg_arch": args.seg_arch,
        "bird_det_enabled": args.bird_det,
        "bird_seg_enabled": args.bird_seg,
        "bird_primary": args.bird_primary,
        "bird_det_model": args.bird_det_model,
        "bird_seg_model": args.bird_seg_model,
        "bird_enhancement": args.bird_enhancement,
        "bird_shots": args.bird_shots,
        "custom_bird_support_dir": args.bird_support,
        "cat_dog_seg_enabled": args.cat_dog_seg,
        "cat_dog_arch": args.cat_dog_arch,
        "cat_dog_tta": args.tta,
        "seg_tta": args.seg_tta,
        "include_images": False,
    }

    print(f"Found {len(items)} image(s) | Ground truth mode: {discovery['mode']} | Output: {out_root.resolve()}")
    print("-" * 88)

    records: List[Dict[str, Any]] = []
    seen_stems: Dict[str, int] = {}
    t_all = time.perf_counter()

    for idx, it in enumerate(items, start=1):
        img_path = Path(it["path"])
        raw = img_path.read_bytes()
        payload, exam_files = run_integrated_pipeline(raw, filename=img_path.name, options=options)

        base_stem = img_path.stem or "image"
        cnt = seen_stems.get(base_stem, 0) + 1
        seen_stems[base_stem] = cnt
        folder_name = base_stem if cnt == 1 else f"{base_stem}_{cnt}"
        saved_dir = save_exam_folder(out_root, folder_name, exam_files)

        pred_parent = payload["parent"]["label"] or "unknown"
        pred_sub = payload["verdict"]["subclass"]
        conf = float(payload["verdict"]["confidence"])
        gt_txt = f" | true={it['true_parent']}/{it['true_subclass']}" if (it["true_parent"] or it["true_subclass"]) else ""
        print(f"[{idx:3d}/{len(items)}] {img_path.name:28s} -> {pred_parent:4s} / {pred_sub:26s} ({conf:5.1f}%) {payload['total_ms']:7.0f} ms{gt_txt}")

        records.append({
            "filename": img_path.name,
            "path": str(img_path),
            "saved_dir": str(saved_dir),
            "status": "ok",
            "true_parent": it["true_parent"],
            "true_subclass": it["true_subclass"],
            "pred_parent": pred_parent,
            "pred_subclass": pred_sub,
            "confidence": conf,
            "bird_det_pred": payload["bird_det_pred"],
            "bird_seg_pred": payload["bird_seg_pred"],
            "latencies": payload["latencies"],
            "total_ms": payload["total_ms"],
            "notes": payload["notes"],
        })

    analytics = compute_run_analytics(records)
    summary_payload = {
        "input": discovery["path"],
        "output": str(out_root.resolve()),
        "options": options,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "analytics": analytics,
        "records": records,
    }
    (out_root / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    csv_path = out_root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "true_parent", "true_subclass", "pred_parent", "pred_subclass", "confidence_pct", "bird_det_pred", "bird_seg_pred", "total_ms", "saved_dir"])
        for r in records:
            w.writerow([r["filename"], r["true_parent"] or "", r["true_subclass"] or "", r["pred_parent"], r["pred_subclass"], r["confidence"], r["bird_det_pred"] or "", r["bird_seg_pred"] or "", r["total_ms"], r["saved_dir"]])

    print("-" * 88)
    print(f"Done in {summary_payload['elapsed_s']:.2f}s | Parents: {analytics['parent_counts']}")
    if analytics.get("parent_report"):
        pr = analytics["parent_report"]
        print(f"Parent Accuracy  : {pr['accuracy']*100:.2f}% ({pr['correct']}/{pr['total']}) | Macro-F1: {pr['macro_avg']['f1']:.4f}")
    if analytics.get("subclass_report"):
        sr = analytics["subclass_report"]
        print(f"Subclass Accuracy: {sr['accuracy']*100:.2f}% ({sr['correct']}/{sr['total']}) | Macro-F1: {sr['macro_avg']['f1']:.4f}")
    if analytics.get("bird_agreement"):
        ba = analytics["bird_agreement"]
        print(f"Bird Det=Seg     : {ba['agreed']}/{ba['total_birds']} ({ba['agreement_pct']:.1f}%)")
    print(f"Saved summary    : {(out_root / 'summary.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
