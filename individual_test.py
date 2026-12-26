"""Unified Individual Test Script (Deliverable #4) — Few-Shot Bird Recognition.

Runs BOTH Few-Shot Bird Recognition branches in one command on the same
Anchor image vs N unseen bird candidate images:
  1. Segmentation-based Few-Shot (Member 5): SegFormer + (frn | resnet18)
     with enhancement choices (none | tight | flip | tight_flip)
  2. Detection-based Few-Shot (Member 4): YOLO11m + (resnet34 | resnet18)
     with enhancement choices (yolo_safe | yolo | none)

Examples:
  # Run BOTH segmentation (frn + tight_flip) and detection (resnet34 + yolo_safe)
  python individual_test.py --anchor anchor.jpg --candidates ./unseen_birds

  # Choose specific models and enhancements for both branches
  python individual_test.py --anchor anchor.jpg --candidates ./unseen_birds ^
      --seg-model resnet18 --seg-enhancement tight_flip ^
      --det-model resnet34 --det-enhancement yolo_safe

  # Compare anchor against N specific image files with no threshold
  python individual_test.py --anchor anchor.jpg --candidates bird1.jpg bird2.jpg bird3.jpg --no-threshold
"""

import argparse
from pathlib import Path
import sys
import time

_ROOT = Path(__file__).resolve().parent
_SEG_DIR = _ROOT / "few-shot_segmentation"
_DET_DIR = _ROOT / "Few-Shot detection-based"
sys.path.insert(0, str(_SEG_DIR))
sys.path.insert(0, str(_DET_DIR))

from bird_fewshot_seg import (  # noqa: E402
    ENHANCEMENT_MODES as SEG_ENHANCEMENT_MODES,
    FRN_WEIGHTS as SEG_FRN_WEIGHTS,
    IMG_EXTS,
    RESNET18_WEIGHTS as SEG_RESNET18_WEIGHTS,
    SEG_WEIGHTS,
    recognize_bird_seg,
)
from bird_fewshot import (  # noqa: E402
    RESNET18_WEIGHTS as DET_RESNET18_WEIGHTS,
    RESNET34_WEIGHTS as DET_RESNET34_WEIGHTS,
    YOLO_WEIGHTS,
    recognize_bird as recognize_bird_det,
)

# Default "no match" thresholds:
# - Segmentation: FRN uses exp(-dist) in (0, 1]; ResNet18 uses cosine sim in [-1, 1]
# - Detection: None -> uses the checkpoint's calibrated threshold (0.105 for resnet34, 0.55 for resnet18)
DEFAULT_SEG_THRESHOLDS = {
    "frn": 0.30,
    "resnet18": 0.40,
}

DET_ENHANCEMENT_MODES = {
    "yolo_safe": (True, True),   # YOLO11m crop + multi-scale fallback
    "yolo": (True, False),       # YOLO11m crop (standard conf=0.25)
    "none": (False, False),      # Full image without YOLO crop
}


def collect_candidate_images(items):
    """Collect candidate image paths from files and/or directories."""
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(
                sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS)
            )
        elif p.is_file():
            if p.suffix.lower() in IMG_EXTS:
                paths.append(p)
        else:
            raise FileNotFoundError(f"Candidate path not found: {p}")

    seen = set()
    unique = []
    for p in paths:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def _format_seg_section(args, cand_paths, res, threshold, elapsed):
    tight_crop, use_flip = SEG_ENHANCEMENT_MODES[args.seg_enhancement]
    ranked = sorted(
        zip(cand_paths, res["all_scores"], res["all_confidences"]),
        key=lambda x: x[1],
        reverse=True,
    )
    lines = [
        "=== [1] SEGMENTATION-BASED FEW-SHOT (Member 5) ===",
        f"Model       : {args.seg_model.upper()} (enhancement={args.seg_enhancement}: tight_crop={tight_crop}, flip={use_flip})",
        f"Threshold   : {'disabled' if threshold is None else f'{threshold:.4f}'}",
        "--- Comparison Against All Unseen Images ---",
    ]
    for rank, (path, sim, conf) in enumerate(ranked, start=1):
        lines.append(
            f"  {rank:2d}. [{path.parent.name}] {path.name} -> similarity={sim:.4f} (rel_prob={conf:.4f})"
        )
    if res["match"] is None:
        lines.append(
            f"Result      : no match (max similarity {res['similarity']:.4f} < threshold {threshold:.4f})"
        )
    else:
        best_path = Path(res["match"])
        lines.append(f"Result      : {res['category']}")
        lines.append(f"Best Match  : {best_path.name} ({best_path})")
        lines.append(f"Similarity  : {res['similarity']:.4f}")
    lines.append(f"Time        : {elapsed:.3f}s")
    return lines


def _format_det_section(args, cand_paths, res, no_threshold, elapsed):
    use_det, safe_det = DET_ENHANCEMENT_MODES[args.det_enhancement]
    used_thr = res["threshold"]
    ranked = sorted(
        zip(cand_paths, res["scores"]),
        key=lambda x: x[1],
        reverse=True,
    )
    lines = [
        "=== [2] DETECTION-BASED FEW-SHOT (Member 4) ===",
        f"Model       : {args.det_model.upper()} (enhancement={args.det_enhancement}: use_detector={use_det}, safe_detect={safe_det})",
        f"Threshold   : {'disabled' if no_threshold else f'{used_thr:.4f}'}",
        "--- Comparison Against All Unseen Images ---",
    ]
    for rank, (path, sim) in enumerate(ranked, start=1):
        lines.append(f"  {rank:2d}. [{path.parent.name}] {path.name} -> similarity={sim:.4f}")
    if res["match"] is None:
        lines.append(
            f"Result      : no match (max similarity {res['similarity']:.4f} < threshold {used_thr:.4f})"
        )
    else:
        best_path = Path(res["match"])
        lines.append(f"Result      : {res['category']}")
        lines.append(f"Best Match  : {best_path.name} ({best_path})")
        lines.append(f"Similarity  : {res['similarity']:.4f}")
    lines.append(f"Time        : {elapsed:.3f}s")
    return lines


def main():
    parser = argparse.ArgumentParser(
        description="Unified Individual Test Script (Deliverable #4): Segmentation + Detection Few-Shot"
    )
    parser.add_argument("--anchor", type=Path, required=True, help="Path to reference (Anchor) bird image")
    parser.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="N unseen bird image paths and/or directory containing unseen bird images",
    )
    parser.add_argument(
        "--branch",
        choices=["both", "seg", "det"],
        default="both",
        help="Which branch(es) to run: both | seg | det (default: both)",
    )

    # Segmentation branch options (Member 5)
    parser.add_argument(
        "--seg-model",
        choices=["frn", "resnet18"],
        default="frn",
        help="Segmentation few-shot model: frn | resnet18 (default: frn)",
    )
    parser.add_argument(
        "--seg-enhancement",
        choices=list(SEG_ENHANCEMENT_MODES.keys()),
        default="tight_flip",
        help="Segmentation enhancement: none | tight | flip | tight_flip (default: tight_flip)",
    )
    parser.add_argument("--seg-weights", type=Path, default=SEG_WEIGHTS, help="Path to seg_segformer_best.pth")
    parser.add_argument("--seg-fewshot-weights", type=Path, default=None, help="Override segmentation few-shot checkpoint")
    parser.add_argument(
        "--seg-threshold",
        type=float,
        default=None,
        help="Segmentation 'no match' threshold (default: 0.30 for frn, 0.40 for resnet18)",
    )

    # Detection branch options (Member 4)
    parser.add_argument(
        "--det-model",
        choices=["resnet34", "resnet18"],
        default="resnet34",
        help="Detection few-shot model: resnet34 | resnet18 (default: resnet34)",
    )
    parser.add_argument(
        "--det-enhancement",
        choices=list(DET_ENHANCEMENT_MODES.keys()),
        default="yolo_safe",
        help="Detection enhancement: yolo_safe | yolo | none (default: yolo_safe)",
    )
    parser.add_argument("--det-yolo-weights", type=Path, default=YOLO_WEIGHTS, help="Path to YOLO11m best.pt")
    parser.add_argument("--det-fewshot-weights", type=Path, default=None, help="Override detection few-shot checkpoint")
    parser.add_argument(
        "--det-threshold",
        type=float,
        default=None,
        help="Detection 'no match' threshold (default: checkpoint calibrated threshold)",
    )

    parser.add_argument(
        "--no-threshold",
        action="store_true",
        help="Disable 'no match' threshold for all selected branches",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save combined text result")
    args = parser.parse_args()

    if not args.anchor.is_file():
        raise FileNotFoundError(f"Anchor image not found: {args.anchor}")

    cand_paths = collect_candidate_images(args.candidates)
    if not cand_paths:
        raise ValueError("No valid candidate images found.")

    lines = [
        "======================================================================",
        "  Individual Few-Shot Bird Test (Anchor vs N Unseen Images)",
        "======================================================================",
        f"Anchor      : {args.anchor}",
        f"Candidates  : {len(cand_paths)} images",
        f"Branch      : {args.branch}",
        "",
    ]

    if args.branch in ("both", "seg"):
        seg_thr = None if args.no_threshold else (
            DEFAULT_SEG_THRESHOLDS[args.seg_model] if args.seg_threshold is None else args.seg_threshold
        )
        seg_fw = args.seg_fewshot_weights or (
            SEG_FRN_WEIGHTS if args.seg_model == "frn" else SEG_RESNET18_WEIGHTS
        )
        t0 = time.perf_counter()
        seg_res = recognize_bird_seg(
            anchor_path=args.anchor,
            image_paths=cand_paths,
            model_type=args.seg_model,
            enhancement=args.seg_enhancement,
            fewshot_weights=seg_fw,
            seg_weights=args.seg_weights,
            threshold=seg_thr,
        )
        seg_elapsed = time.perf_counter() - t0
        lines.extend(_format_seg_section(args, cand_paths, seg_res, seg_thr, seg_elapsed))
        lines.append("")

    if args.branch in ("both", "det"):
        use_det, safe_det = DET_ENHANCEMENT_MODES[args.det_enhancement]
        det_fw = args.det_fewshot_weights or (
            DET_RESNET34_WEIGHTS if args.det_model == "resnet34" else DET_RESNET18_WEIGHTS
        )
        det_thr = float("-inf") if args.no_threshold else args.det_threshold
        t0 = time.perf_counter()
        det_res = recognize_bird_det(
            anchor_path=args.anchor,
            image_paths=cand_paths,
            model=args.det_model,
            fewshot_weights=det_fw,
            yolo_weights=args.det_yolo_weights,
            use_detector=use_det,
            safe_detect=safe_det,
            threshold=det_thr,
        )
        det_elapsed = time.perf_counter() - t0
        lines.extend(_format_det_section(args, cand_paths, det_res, args.no_threshold, det_elapsed))
        lines.append("")

    report = "\n".join(lines)
    print(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
