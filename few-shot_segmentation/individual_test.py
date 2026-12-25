"""Individual Test Script (Deliverable #4) — Few-Shot Bird Recognition.

Compares a reference (Anchor) bird image against N unseen bird images
and identifies which unseen bird category it belongs to (most similar to),
or reports "no match" if it is not similar to any of the N images.

Examples:
  # Compare anchor against a folder of unseen bird categories (<dir>/<category>/*.jpg)
  python few-shot_segmentation/individual_test.py --anchor anchor.jpg --candidates ./unseen_birds

  # Compare anchor against N specific image files
  python few-shot_segmentation/individual_test.py --anchor anchor.jpg --candidates bird1.jpg bird2.jpg bird3.jpg

  # Choose model (frn or resnet18) and enhancement (tight_flip, tight, flip, none)
  python few-shot_segmentation/individual_test.py --anchor anchor.jpg --candidates ./unseen_birds --model resnet18 --enhancement tight_flip

  # Custom "no match" threshold (or --no-threshold to always pick the closest)
  python few-shot_segmentation/individual_test.py --anchor anchor.jpg --candidates ./unseen_birds --threshold 0.45
"""

import argparse
from pathlib import Path
import time

from bird_fewshot_seg import (
    ENHANCEMENT_MODES,
    FRN_WEIGHTS,
    IMG_EXTS,
    RESNET18_WEIGHTS,
    SEG_WEIGHTS,
    recognize_bird_seg,
)

# Default absolute similarity threshold below which we report "no match":
# - FRN uses exp(-mean_reconstruction_dist) in (0, 1]
# - ResNet18 uses cosine similarity in [-1, 1]
DEFAULT_THRESHOLDS = {
    "frn": 0.30,
    "resnet18": 0.40,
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
    # Deduplicate while preserving order
    seen = set()
    unique = []
    for p in paths:
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def main():
    parser = argparse.ArgumentParser(
        description="Individual Test Script: Anchor Bird vs N Unseen Bird Images"
    )
    parser.add_argument("--anchor", type=Path, required=True, help="Path to reference (Anchor) bird image")
    parser.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="N unseen bird image paths and/or directory containing unseen bird images",
    )
    parser.add_argument(
        "--model",
        choices=["frn", "resnet18"],
        default="frn",
        help="Few-shot model backbone (default: frn)",
    )
    parser.add_argument(
        "--enhancement",
        choices=list(ENHANCEMENT_MODES.keys()),
        default="tight_flip",
        help="Enhancement mode: none | tight | flip | tight_flip (default: tight_flip)",
    )
    parser.add_argument("--seg-weights", type=Path, default=SEG_WEIGHTS, help="Path to seg_segformer_best.pth")
    parser.add_argument("--fewshot-weights", type=Path, default=None, help="Override few-shot checkpoint path")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Similarity threshold for 'no match' (default: 0.30 for frn, 0.40 for resnet18)",
    )
    parser.add_argument(
        "--no-threshold",
        action="store_true",
        help="Disable 'no match' threshold and always return the closest image",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save text result")
    args = parser.parse_args()

    if not args.anchor.is_file():
        raise FileNotFoundError(f"Anchor image not found: {args.anchor}")

    cand_paths = collect_candidate_images(args.candidates)
    if not cand_paths:
        raise ValueError("No valid candidate images found.")

    threshold = None if args.no_threshold else (
        DEFAULT_THRESHOLDS[args.model] if args.threshold is None else args.threshold
    )
    fewshot_weights = args.fewshot_weights or (
        FRN_WEIGHTS if args.model == "frn" else RESNET18_WEIGHTS
    )
    tight_crop, use_flip = ENHANCEMENT_MODES[args.enhancement]

    t0 = time.perf_counter()
    res = recognize_bird_seg(
        anchor_path=args.anchor,
        image_paths=cand_paths,
        model_type=args.model,
        enhancement=args.enhancement,
        fewshot_weights=fewshot_weights,
        seg_weights=args.seg_weights,
        threshold=threshold,
    )
    elapsed = time.perf_counter() - t0

    # Rank all N candidate images by similarity (descending)
    ranked = sorted(
        zip(cand_paths, res["all_scores"], res["all_confidences"]),
        key=lambda x: x[1],
        reverse=True,
    )

    lines = [
        "=== Individual Few-Shot Bird Test (Anchor vs N Unseen Images) ===",
        f"Model       : {args.model.upper()} (tight_crop={tight_crop}, flip={use_flip})",
        f"Anchor      : {args.anchor}",
        f"Candidates  : {len(cand_paths)} images",
        f"Threshold   : {'disabled' if threshold is None else f'{threshold:.4f}'}",
        "",
        "--- Comparison Against All Unseen Images ---",
    ]
    for rank, (path, sim, conf) in enumerate(ranked, start=1):
        lines.append(
            f"  {rank:2d}. [{path.parent.name}] {path.name} -> similarity={sim:.4f} (rel_prob={conf:.4f})"
        )

    lines.append("")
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

    report = "\n".join(lines)
    print(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
