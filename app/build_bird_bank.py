"""Offline CLI to precompute 195-species bird support banks for fast local inference.

Usage:
    python -m app.build_bird_bank --branch all --shots 5 --seg-model both
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

from app.pipeline import (
    DEVICE,
    _MODEL_LOCK,
    _embed_bird_det,
    _extract_seg_fs_feats,
    _load_bird_fewshot_det,
    _load_bird_fewshot_seg,
    _prepare_seg_fs_tensor,
    load_rgb_pil,
    run_bird_detection,
    run_segmentation,
)
from app.weights import ASSETS_DIR, REGISTRY

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_species(birds_dir: Path, max_shots: int):
    species = []
    for d in sorted(p for p in birds_dir.iterdir() if p.is_dir()):
        imgs = [f for f in sorted(d.iterdir()) if f.is_file() and f.suffix.lower() in IMG_EXTS][:max_shots]
        if imgs:
            species.append((d.name, imgs))
    return species


def build_det_bank(birds_dir: Path, max_shots: int, detector_key: str, out_path: Path, det_model: str = "resnet18") -> None:
    dm = "resnet34" if "34" in str(det_model or "").lower() else "resnet18"
    spec_key = "bird_fewshot_det_resnet34" if dm == "resnet34" else "bird_fewshot_det"
    if REGISTRY.get_path(spec_key) is None:
        raise FileNotFoundError(f"Member 4 checkpoint ({spec_key}) not found.")
    species = _collect_species(birds_dir, max_shots)
    if not species:
        raise ValueError(f"No species folders found in {birds_dir}")

    print(f"[DET:{dm}] Building prototype bank for {len(species)} species (up to {max_shots} shots) on {DEVICE}...", flush=True)
    with _MODEL_LOCK:
        model, tfm, size, _, mean_vec, power, use_flip = _load_bird_fewshot_det(dm)

    class_names: List[str] = []
    prototypes: List[torch.Tensor] = []
    for idx, (name, paths) in enumerate(species, start=1):
        embs = []
        for p in paths:
            img = load_rgb_pil(p)
            det = run_bird_detection(img, model_key=detector_key)
            embs.append(_embed_bird_det(det["top_crop_pil"], model, tfm, size, mean_vec, power, use_flip))
        proto = F.normalize(torch.stack(embs).mean(0), p=2, dim=0)
        class_names.append(name)
        prototypes.append(proto)
        if idx % 25 == 0 or idx == len(species):
            print(f"  [DET:{dm}] {idx}/{len(species)} species done", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "class_names": class_names,
            "prototypes": torch.stack(prototypes).half(),
            "shots": max_shots,
            "detector": detector_key,
            "det_model": dm,
        },
        out_path,
    )
    print(f"[DET:{dm}] Saved -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def build_seg_banks(
    birds_dir: Path,
    max_shots: int,
    seg_model: str,
    tight_crop: bool,
    use_flip: bool,
    assets_dir: Path,
) -> None:
    species = _collect_species(birds_dir, max_shots)
    if not species:
        raise ValueError(f"No species folders found in {birds_dir}")

    want_frn = seg_model in ("frn", "both") and REGISTRY.is_available("bird_fewshot_seg_frn")
    want_r18 = seg_model in ("resnet18", "both") and REGISTRY.is_available("bird_fewshot_seg_resnet18")
    if not want_frn and not want_r18:
        raise FileNotFoundError(f"No Member 5 checkpoint available for seg_model={seg_model!r}.")

    print(
        f"[SEG] Running SegFormer once per image for {len(species)} species "
        f"(shots={max_shots}, frn={want_frn}, resnet18={want_r18}) on {DEVICE}...",
        flush=True,
    )

    frn_model = None
    r18_model = None
    with _MODEL_LOCK:
        if want_frn:
            frn_model = _load_bird_fewshot_seg("frn")
        if want_r18:
            r18_model = _load_bird_fewshot_seg("resnet18")

    class_names: List[str] = []
    frn_pools: List[torch.Tensor] = []
    r18_protos: List[torch.Tensor] = []

    for idx, (name, paths) in enumerate(species, start=1):
        tensors = []
        for p in paths:
            img = load_rgb_pil(p)
            seg = run_segmentation(img, tta=True)
            t, _ = _prepare_seg_fs_tensor(img, seg, tight_crop=tight_crop)
            tensors.append(t)
        x = torch.stack(tensors)
        with _MODEL_LOCK:
            if want_frn and frn_model is not None:
                main_f, flip_f = _extract_seg_fs_feats(frn_model, "frn", x, use_flip=use_flip)
                # Spatial average or patch pool: keep compact fp16 pool for fast VRAM scoring
                # Downsample patch count per shot slightly via adaptive pool if huge? Keep exact FRN maps in fp16!
                pool = torch.cat([main_f, flip_f], dim=0) if flip_f is not None else main_f
                frn_pools.append(pool.reshape(-1, main_f.size(-1)).half().cpu())
            if want_r18 and r18_model is not None:
                main_r, flip_r = _extract_seg_fs_feats(r18_model, "resnet18", x, use_flip=use_flip)
                embs = F.normalize(main_r + flip_r, p=2, dim=1) if flip_r is not None else main_r
                r18_protos.append(F.normalize(embs.mean(0), p=2, dim=0).half().cpu())
        class_names.append(name)
        if idx % 25 == 0 or idx == len(species):
            print(f"  [SEG] {idx}/{len(species)} species done", flush=True)

    assets_dir.mkdir(parents=True, exist_ok=True)
    if want_frn:
        frn_out = assets_dir / "bird_bank_seg_frn.pt"
        torch.save(
            {
                "class_names": class_names,
                "model_type": "frn",
                "shots": max_shots,
                "tight_crop": tight_crop,
                "use_flip": use_flip,
                "frn_pools": frn_pools,
            },
            frn_out,
        )
        print(f"[SEG:frn] Saved -> {frn_out} ({frn_out.stat().st_size / 1e6:.2f} MB)", flush=True)

    if want_r18:
        r18_out = assets_dir / "bird_bank_seg_resnet18.pt"
        torch.save(
            {
                "class_names": class_names,
                "model_type": "resnet18",
                "shots": max_shots,
                "tight_crop": tight_crop,
                "use_flip": use_flip,
                "prototypes": torch.stack(r18_protos),
            },
            r18_out,
        )
        print(f"[SEG:resnet18] Saved -> {r18_out} ({r18_out.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute 195-species bird support banks.")
    parser.add_argument("--birds-dir", type=Path, default=Path("local/CVDatasetFall26/Birds/images"))
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--branch", choices=["det", "seg", "all"], default="all")
    parser.add_argument("--detector", choices=["yolo11m", "yolov8n"], default="yolo11m")
    parser.add_argument("--det-model", choices=["resnet18", "resnet34", "both"], default="both")
    parser.add_argument("--seg-model", choices=["frn", "resnet18", "both"], default="both")
    parser.add_argument("--no-tight", action="store_true")
    parser.add_argument("--no-flip", action="store_true")
    args = parser.parse_args()

    if not args.birds_dir.is_dir():
        raise FileNotFoundError(f"Birds directory not found: {args.birds_dir}")

    if args.branch in ("det", "all"):
        if args.det_model in ("resnet18", "both"):
            build_det_bank(args.birds_dir, args.shots, args.detector, ASSETS_DIR / "bird_bank_det.pt", det_model="resnet18")
        if args.det_model in ("resnet34", "both"):
            build_det_bank(args.birds_dir, args.shots, args.detector, ASSETS_DIR / "bird_bank_det_resnet34.pt", det_model="resnet34")
    if args.branch in ("seg", "all"):
        build_seg_banks(
            args.birds_dir,
            args.shots,
            args.seg_model,
            tight_crop=not args.no_tight,
            use_flip=not args.no_flip,
            assets_dir=ASSETS_DIR,
        )


if __name__ == "__main__":
    main()
