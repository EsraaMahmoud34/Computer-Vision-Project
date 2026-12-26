"""Standalone CLI — Individual Unseen-Bird Test (Practical Exam Deliverable #4).

Compares one Anchor bird image against N candidate bird images using Member 4
(Detection-Based) and/or Member 5 (Segmentation-Based) few-shot models and outputs
either the best matching category or "no match".

Examples:
    python individual_bird_test.py --anchor anchor.jpg --candidates S:\\unseen_birds --branch both --output outputs/bird_match
    python individual_bird_test.py --anchor anchor.jpg --candidates c1.jpg c2.jpg c3.jpg --threshold 0.55
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

from app.metrics import IMG_EXTS
from app.pipeline import (
    load_rgb_pil,
    match_bird_detection,
    match_bird_segmentation,
    save_match_result,
)


def _collect_candidates(items: List[str], anchor_path: Path) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    anchor_res = anchor_path.resolve()
    for raw in items:
        p = Path(raw.strip().strip('"'))
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in IMG_EXTS and f.resolve() != anchor_res:
                    rel = str(f.relative_to(p)).replace("\\", "/")
                    out.append((rel, f))
        elif p.is_file() and p.suffix.lower() in IMG_EXTS:
            out.append((p.name, p))
        else:
            raise FileNotFoundError(f"Candidate path not found or unsupported: {p}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Animal Recognition — Individual Unseen-Bird Test (CLI)")
    parser.add_argument("--anchor", required=True, help="Path to anchor bird image.")
    parser.add_argument("--candidates", nargs="+", required=True, help="Folder or image paths of N candidate unseen birds.")
    parser.add_argument("--branch", choices=["detection", "segmentation", "both"], default="both")
    parser.add_argument("--detector", choices=["yolo11m", "yolov8n"], default="yolo11m")
    parser.add_argument("--bird-det-model", choices=["resnet18", "resnet34"], default="resnet18")
    parser.add_argument("--seg-arch", choices=["segformer", "unet"], default="segformer")
    parser.add_argument("--seg-model", choices=["frn", "resnet18"], default="frn")
    parser.add_argument("--enhancement", choices=["tight_flip", "tight", "flip", "none"], default="tight_flip")
    parser.add_argument("--threshold", type=float, default=None, help="Optional similarity threshold for 'no match'.")
    parser.add_argument("--output", default=None, help="Optional directory to save result.txt, details.txt, summary.json & previews.")
    args = parser.parse_args()

    anchor_path = Path(args.anchor.strip().strip('"'))
    if not anchor_path.is_file():
        print(f"Anchor image not found: {anchor_path}", file=sys.stderr)
        return 1

    cand_entries = _collect_candidates(args.candidates, anchor_path)
    if not cand_entries:
        print("No candidate images found.", file=sys.stderr)
        return 1

    anchor_pil = load_rgb_pil(anchor_path)
    cand_pils = [(lbl, load_rgb_pil(fp)) for lbl, fp in cand_entries]

    results = {}
    if args.branch in ("detection", "both"):
        results["detection"] = match_bird_detection(
            anchor_pil, cand_pils, threshold=args.threshold, detector_key=args.detector, det_model=args.bird_det_model, anchor_label=anchor_path.name
        )
    if args.branch in ("segmentation", "both"):
        results["segmentation"] = match_bird_segmentation(
            anchor_pil, cand_pils, model_type=args.seg_model, enhancement=args.enhancement, seg_arch=args.seg_arch, threshold=args.threshold, anchor_label=anchor_path.name
        )

    print(f"Anchor     : {anchor_path.name}")
    print(f"Candidates : {len(cand_pils)}")
    for branch, r in results.items():
        print("=" * 72)
        print(f"Branch     : {branch.upper()} ({r.get('model_used')})")
        if r.get("status") != "ok":
            print(f"Status     : {r.get('status')} — {r.get('note')}")
            continue
        verdict = r["best_category"] if r["verdict"] == "match" else "no match"
        print(f"Verdict    : {verdict} (best={r['best_match']}, score={r['best_similarity']:.4f}, thr={r['threshold']:.2f})")
        print(f"Latency    : {r['latency_ms']:.1f} ms")
        for idx, c in enumerate(r["ranked"], start=1):
            flag = " <-- MATCH" if c["is_match"] else ""
            print(f"  {idx:2d}. {c['filename']:36s} sim={c['similarity']:.4f}{flag}")

    if args.output:
        thr_val = args.threshold if args.threshold is not None else next((r["threshold"] for r in results.values() if r.get("status") == "ok"), 0.55)
        saved = save_match_result(Path(args.output), anchor_path.name, results, threshold=thr_val)
        print("=" * 72)
        print(f"Saved match result to: {saved.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
