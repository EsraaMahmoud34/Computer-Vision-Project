"""CLI test script for Member 5 Bird Few-Shot Segmentation (SegFormer + Tight Mask + Flip + FRN/ResNet18).

Examples:
  1. Individual Unseen-Bird Test (Anchor vs N candidate images or folder):
       python few-shot_segmentation/test_fewshot_seg.py --mode match --anchor anchor.jpg --candidates c1.jpg c2.jpg c3.jpg
       python few-shot_segmentation/test_fewshot_seg.py --mode match --anchor anchor.jpg --candidates ./unseen_birds_dir --threshold 0.5

  2. Species Classification Test (Query image/folder vs Support species folders, saving .txt + mask .png):
       python few-shot_segmentation/test_fewshot_seg.py --mode classify --query bird.jpg --support ./support_species --out-dir ./outputs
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
    classify_bird_fewshot_seg,
    recognize_bird_seg,
)


def _collect_images(items):
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {p}")
    return paths


def main():
    parser = argparse.ArgumentParser(description="Test SegFormer + Tight Mask + Flip Few-Shot Bird Recognition")
    parser.add_argument("--mode", choices=["match", "classify"], required=True, help="Test mode")
    parser.add_argument("--model", choices=["frn", "resnet18"], default="frn", help="Few-shot backbone")
    parser.add_argument(
        "--enhancement",
        choices=list(ENHANCEMENT_MODES.keys()),
        default="tight_flip",
        help="Enhancement mode: 'none' (no crop/flip), 'tight', 'flip', or 'tight_flip'",
    )
    parser.add_argument("--seg-weights", type=Path, default=SEG_WEIGHTS, help="Path to seg_segformer_best.pth")
    parser.add_argument("--fewshot-weights", type=Path, default=None, help="Override few-shot checkpoint path")
    parser.add_argument("--no-tight", action="store_true", help="Override: disable tight mask cropping")
    parser.add_argument("--no-flip", action="store_true", help="Override: disable horizontal flip TTA/support")

    # Match mode args
    parser.add_argument("--anchor", type=Path, help="Anchor bird image (for --mode match)")
    parser.add_argument("--candidates", nargs="+", help="Candidate image paths or folder (for --mode match)")
    parser.add_argument("--threshold", type=float, default=None, help="Optional 'no match' threshold")

    # Classify mode args
    parser.add_argument("--query", nargs="+", help="Query image(s) or folder (for --mode classify)")
    parser.add_argument("--support", type=Path, help="Support folder with <species>/*.jpg (for --mode classify)")
    parser.add_argument("--max-shots", type=int, default=10, help="Max support images per species")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output folder for .txt and mask .png")

    args = parser.parse_args()
    tight_crop, use_flip = ENHANCEMENT_MODES[args.enhancement]
    if args.no_tight:
        tight_crop = False
    if args.no_flip:
        use_flip = False
    fw = args.fewshot_weights or (FRN_WEIGHTS if args.model == "frn" else RESNET18_WEIGHTS)

    t0 = time.perf_counter()

    if args.mode == "match":
        if not args.anchor or not args.candidates:
            parser.error("--mode match requires --anchor and --candidates")
        cand_paths = _collect_images(args.candidates)
        res = recognize_bird_seg(
            args.anchor,
            cand_paths,
            model_type=args.model,
            fewshot_weights=fw,
            seg_weights=args.seg_weights,
            tight_crop=tight_crop,
            use_flip=use_flip,
            threshold=args.threshold,
        )
        elapsed = time.perf_counter() - t0
        print(f"Model      : {args.model.upper()} (tight={tight_crop}, flip={use_flip})")
        print(f"Anchor     : {args.anchor}")
        print(f"Candidates : {len(cand_paths)}")
        print(f"Prediction : {res['category']}")
        print(f"Best Match : {res['match']}")
        print(f"Score      : {res['score']:.4f}")
        print(f"Time       : {elapsed:.3f}s")

    else:
        if not args.query or not args.support:
            parser.error("--mode classify requires --query and --support")
        query_paths = _collect_images(args.query)
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)

        for qp in query_paths:
            q_t0 = time.perf_counter()
            res = classify_bird_fewshot_seg(
                qp,
                args.support,
                model_type=args.model,
                fewshot_weights=fw,
                seg_weights=args.seg_weights,
                tight_crop=tight_crop,
                use_flip=use_flip,
                max_shots=args.max_shots,
            )
            q_elapsed = time.perf_counter() - q_t0
            print(f"{qp.name} -> Bird | {res['species']} (conf={res['confidence']:.4f}, {q_elapsed:.3f}s)")

            if args.out_dir:
                txt_path = args.out_dir / f"{qp.stem}.txt"
                mask_path = args.out_dir / f"{qp.stem}_mask.png"
                txt_path.write_text(f"Bird\n{res['species']}\n", encoding="utf-8")
                res["masked_image"].save(mask_path)

        print(f"Total Time : {time.perf_counter() - t0:.3f}s")


if __name__ == "__main__":
    main()
