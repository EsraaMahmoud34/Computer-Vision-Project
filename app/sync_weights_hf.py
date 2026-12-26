"""Upload or download all project checkpoints to/from a Hugging Face Model repo.

Usage:
    # Upload all locally found checkpoints to HF Hub (after `hf auth login` or setting HF_TOKEN)
    python -m app.sync_weights_hf --upload --repo your-username/cv-animal-recognition-weights

    # Download missing checkpoints into ./weights/
    python -m app.sync_weights_hf --download --repo your-username/cv-animal-recognition-weights
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from app.weights import MODEL_SPECS, REGISTRY, REPO_ROOT


def upload_all(repo_id: str, token: str | None) -> None:
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    uploaded = 0
    skipped = 0
    for spec in MODEL_SPECS:
        if not spec.hf_filename:
            continue
        path = REGISTRY.get_path(spec.key, allow_hf=False)
        if path is None:
            print(f"[SKIP] {spec.key}: not found locally")
            skipped += 1
            continue
        print(f"[UP]   {spec.key} ({path.stat().st_size / 1e6:.1f} MB) -> {spec.hf_filename}")
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=spec.hf_filename,
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded += 1
    print(f"Done. Uploaded: {uploaded} | Skipped (missing): {skipped}")


def download_all(repo_id: str, target_dir: Path, token: str | None) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    missing = 0
    for spec in MODEL_SPECS:
        if not spec.hf_filename:
            continue
        if REGISTRY.get_path(spec.key, allow_hf=False) is not None:
            print(f"[OK]   {spec.key}: already present locally")
            continue
        try:
            p = hf_hub_download(
                repo_id=repo_id,
                filename=spec.hf_filename,
                repo_type="model",
                local_dir=str(target_dir),
                token=token,
            )
            print(f"[DOWN] {spec.key} -> {p}")
            downloaded += 1
        except Exception as exc:
            print(f"[MISS] {spec.key} ({spec.hf_filename}): {exc}")
            missing += 1
    print(f"Done. Downloaded: {downloaded} | Not in repo: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync CV project checkpoints with Hugging Face Hub.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--upload", action="store_true", help="Upload locally found weights to HF repo.")
    group.add_argument("--download", action="store_true", help="Download missing weights from HF repo.")
    parser.add_argument("--repo", required=True, help="HF Model repo id, e.g. user/cv-animal-weights")
    parser.add_argument("--dir", type=Path, default=REPO_ROOT / "weights", help="Target directory for downloads.")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip() or None
    if args.upload:
        upload_all(args.repo, token)
    else:
        download_all(args.repo, args.dir, token)


if __name__ == "__main__":
    main()
