def segmentation_test(input_path, output_dir, model_path, arch="segformer", mask_dir=None, img_size=320, tta=True):
    """Segment bird/cat/dog images with a trained checkpoint; background becomes black.

    input_path : image file or folder of images (sub-folders are kept in the output)
    output_dir : folder where the segmented PNGs are saved
    model_path : path to the .pth checkpoint
    arch       : "unet" | "deeplab" | "segformer"  (must match the checkpoint)
    mask_dir   : optional folder to also save class-id masks (0=bg 1=bird 2=cat 3=dog)
    img_size   : size the model was trained at (320)
    tta        : average with the horizontally flipped prediction
    Returns the list of saved image paths.
    """
    from pathlib import Path
    import numpy as np
    import torch
    import torch.nn.functional as F
    import segmentation_models_pytorch as smp
    from PIL import Image
    from tqdm import tqdm

    archs = {"unet": (smp.Unet, "resnet34"),
             "deeplab": (smp.DeepLabV3Plus, "resnet50"),
             "segformer": (smp.Segformer, "mit_b2")}
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet normalization, same as training
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- load model (no weight download) ---
    arch_fn, encoder = archs[arch]
    model = arch_fn(encoder, encoder_weights=None, in_channels=3, classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device).eval()
    print(f"Loaded {arch} from {model_path} on {device}")

    # --- collect images ---
    input_path, output_dir = Path(input_path), Path(output_dir)
    if input_path.is_file():
        files, root = [input_path], input_path.parent
    else:
        files, root = sorted(p for p in input_path.rglob("*") if p.suffix.lower() in exts), input_path

    saved, failed = [], []
    for p in tqdm(files, desc="Segmenting"):
        try:
            img = Image.open(p).convert("RGB")
            w, h = img.size
            x = np.asarray(img.resize((img_size, img_size), Image.BILINEAR), dtype=np.float32) / 255.0
            x = torch.from_numpy(((x - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                if tta:
                    logits = (logits + model(x.flip(3)).flip(3)) / 2
            logits = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
            mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            seg = np.asarray(img).copy()
            seg[mask == 0] = 0  # background -> black

            rel = p.relative_to(root).with_suffix(".png")
            out = output_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(seg).save(out, compress_level=1)
            saved.append(out)
            if mask_dir:
                mp = Path(mask_dir) / rel
                mp.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask).save(mp)
        except Exception as e:  # unreadable image: skip it and keep going
            failed.append((str(p), str(e)))

    print(f"Saved {len(saved)} images to {output_dir}" + (f" | failed: {len(failed)}" if failed else ""))
    for f in failed[:5]:
        print("  failed:", f)
    return saved
