"""Ground-truth discovery, confusion matrices, classification reports, and run analytics."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IGNORED_SUBDIR_NAMES = {"masks", "bboxes", "bbox", "labels", "annotations", "mask"}
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ROOT = REPO_ROOT / "local" / "CVDatasetFall26"


def normalize_parent(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    k = str(name).strip().lower()
    if k in ("bird", "birds"):
        return "bird"
    if k in ("cat", "cats"):
        return "cat"
    if k in ("dog", "dogs"):
        return "dog"
    return None


@lru_cache(maxsize=1)
def get_canonical_classes() -> Dict[str, Dict[str, str]]:
    """Return {parent: {lowercase_name: canonical_folder_name}} from CVDatasetFall26."""
    mapping: Dict[str, Dict[str, str]] = {"bird": {}, "cat": {}, "dog": {}}
    if not DEFAULT_DATASET_ROOT.is_dir():
        return mapping
    for folder, parent in (("Birds", "bird"), ("Cats", "cat"), ("Dogs", "dog")):
        img_root = DEFAULT_DATASET_ROOT / folder / "images"
        if not img_root.is_dir():
            continue
        for d in sorted(p for p in img_root.iterdir() if p.is_dir()):
            mapping[parent][d.name.lower()] = d.name
    return mapping


def _lookup_canonical_subclass(raw_name: str, parent_hint: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Return (parent, canonical_subclass) if raw_name matches a known subclass folder."""
    if not raw_name:
        return parent_hint, None
    key = str(raw_name).strip().lower()
    canon = get_canonical_classes()
    if parent_hint and key in canon.get(parent_hint, {}):
        return parent_hint, canon[parent_hint][key]
    for p in ("bird", "cat", "dog"):
        if key in canon[p]:
            return p, canon[p][key]
    return parent_hint, None


def _resolve_label_from_parts(rel_parts: Tuple[str, ...]) -> Tuple[Optional[str], Optional[str]]:
    """Infer (true_parent, true_subclass) from a file's path parts relative to the root folder."""
    # Remove filename
    dirs = [p for p in rel_parts[:-1] if p and p.lower() not in ("images", "img", "imgs", "val", "train", "test", "data")]
    if not dirs:
        return None, None

    # Pattern 1: .../Birds/images/<species>/file.jpg -> dirs = ["Birds", "<species>"]
    if len(dirs) >= 2:
        p = normalize_parent(dirs[-2])
        if p is not None:
            sub_raw = dirs[-1]
            _, sub_canon = _lookup_canonical_subclass(sub_raw, parent_hint=p)
            return p, sub_canon or sub_raw

    # Pattern 2: .../<species_or_breed>/file.jpg matched against canonical dataset names
    last = dirs[-1]
    p_match, sub_match = _lookup_canonical_subclass(last)
    if p_match is not None and sub_match is not None:
        return p_match, sub_match

    # Pattern 3: .../bird/file.jpg (parent only)
    p_only = normalize_parent(last)
    if p_only is not None:
        return p_only, None

    return None, None


def resolve_label_from_parts(rel_parts: Tuple[str, ...]) -> Tuple[Optional[str], Optional[str]]:
    return _resolve_label_from_parts(rel_parts)


def _read_csv_inputs(csv_path: Path, max_images: Optional[int] = None) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    base = csv_path.parent
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return items
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        path_col = next((cols[k] for k in ("image_path", "filepath", "path", "file", "filename", "image") if k in cols), None)
        parent_col = next((cols[k] for k in ("parent", "animal", "parent_class", "superclass", "class") if k in cols), None)
        sub_col = next((cols[k] for k in ("subclass", "breed", "species", "label", "target", "category") if k in cols), None)
        if path_col is None:
            raise ValueError("CSV must contain an image path column (e.g., image_path, path, filepath, file).")

        for row in reader:
            raw_p = (row.get(path_col) or "").strip()
            if not raw_p:
                continue
            p = Path(raw_p)
            if not p.is_absolute():
                p = (base / p).resolve()
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            tp = normalize_parent(row.get(parent_col)) if parent_col else None
            ts_raw = (row.get(sub_col) or "").strip() if sub_col else ""
            tp_res, ts_canon = _lookup_canonical_subclass(ts_raw, parent_hint=tp)
            items.append({
                "path": str(p),
                "filename": p.name,
                "true_parent": tp or tp_res,
                "true_subclass": ts_canon or (ts_raw or None),
            })
            if max_images and len(items) >= max_images:
                break
    return items


def discover_inputs(raw_path: str | Path, max_images: Optional[int] = None) -> Dict[str, Any]:
    """Discover images & optional ground-truth labels from a file, folder, dataset tree, or CSV."""
    p = Path(str(raw_path).strip().strip('"'))
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")

    items: List[Dict[str, Any]] = []
    if p.is_file():
        if p.suffix.lower() == ".csv":
            items = _read_csv_inputs(p, max_images=max_images)
        elif p.suffix.lower() in IMG_EXTS:
            # Check parent folders for optional label even for a single image
            parts = p.parts[-4:]
            tp, ts = _resolve_label_from_parts(parts)
            items = [{
                "path": str(p.resolve()),
                "filename": p.name,
                "true_parent": tp,
                "true_subclass": ts,
            }]
        else:
            raise ValueError(f"Unsupported file type: {p.suffix}")
    else:
        import os

        filtered = []
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in IGNORED_SUBDIR_NAMES)
            dp = Path(dirpath)
            for fn in sorted(filenames):
                if Path(fn).suffix.lower() in IMG_EXTS:
                    filtered.append(dp / fn)
        if max_images:
            filtered = filtered[:max_images]
        for f in filtered:
            rel = f.relative_to(p)
            tp, ts = _resolve_label_from_parts(rel.parts)
            if tp is None and ts is None:
                # Also inspect one level above root if user pointed directly at a species/breed folder
                tp, ts = _resolve_label_from_parts((p.parent.name, p.name, f.name))
            items.append({
                "path": str(f.resolve()),
                "filename": f.name,
                "true_parent": tp,
                "true_subclass": ts,
            })

    has_parent_gt = any(it["true_parent"] is not None for it in items)
    has_sub_gt = any(it["true_subclass"] is not None for it in items)
    parent_classes = sorted({it["true_parent"] for it in items if it["true_parent"]})
    sub_classes = sorted({it["true_subclass"] for it in items if it["true_subclass"]})

    return {
        "path": str(p.resolve()),
        "is_file": p.is_file(),
        "count": len(items),
        "mode": "labeled" if (has_parent_gt or has_sub_gt) else "unlabeled",
        "has_parent_gt": has_parent_gt,
        "has_subclass_gt": has_sub_gt,
        "parent_classes": parent_classes,
        "subclass_count": len(sub_classes),
        "sample_filenames": [it["filename"] for it in items[:8]],
        "items": items,
    }


def _confusion_and_report(y_true: List[str], y_pred: List[str], fixed_labels: Optional[List[str]] = None, max_cm_labels: int = 25) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    labels_all = list(fixed_labels) if fixed_labels is not None else sorted(set(y_true) | set(y_pred))
    if fixed_labels is not None:
        extras = sorted((set(y_true) | set(y_pred)) - set(labels_all))
        labels_all.extend(extras)

    # Full sklearn-style classification report
    counts_by_pair = Counter(zip(y_true, y_pred))
    true_totals = Counter(y_true)
    pred_totals = Counter(y_pred)
    n_total = len(y_true)
    correct_total = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = (correct_total / n_total) if n_total else 0.0

    rows = []
    for cls in labels_all:
        tp = counts_by_pair.get((cls, cls), 0)
        sup = true_totals.get(cls, 0)
        pred_n = pred_totals.get(cls, 0)
        prec = (tp / pred_n) if pred_n else 0.0
        rec = (tp / sup) if sup else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        rows.append({
            "label": cls,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(sup),
        })

    active_rows = [r for r in rows if r["support"] > 0]
    if active_rows:
        macro_p = sum(r["precision"] for r in active_rows) / len(active_rows)
        macro_r = sum(r["recall"] for r in active_rows) / len(active_rows)
        macro_f1 = sum(r["f1"] for r in active_rows) / len(active_rows)
        tot_sup = sum(r["support"] for r in active_rows)
        weighted_p = sum(r["precision"] * r["support"] for r in active_rows) / tot_sup
        weighted_r = sum(r["recall"] * r["support"] for r in active_rows) / tot_sup
        weighted_f1 = sum(r["f1"] * r["support"] for r in active_rows) / tot_sup
    else:
        macro_p = macro_r = macro_f1 = weighted_p = weighted_r = weighted_f1 = 0.0

    report = {
        "rows": rows,
        "accuracy": round(accuracy, 4),
        "correct": int(correct_total),
        "total": int(n_total),
        "macro_avg": {
            "precision": round(macro_p, 4),
            "recall": round(macro_r, 4),
            "f1": round(macro_f1, 4),
            "support": int(n_total),
        },
        "weighted_avg": {
            "precision": round(weighted_p, 4),
            "recall": round(weighted_r, 4),
            "f1": round(weighted_f1, 4),
            "support": int(n_total),
        },
    }

    # Confusion matrix (limit visual grid size if huge number of subclasses)
    if len(labels_all) > max_cm_labels:
        freq = Counter(y_true) + Counter(y_pred)
        cm_labels = [lbl for lbl, _ in freq.most_common(max_cm_labels)]
        truncated = True
    else:
        cm_labels = labels_all
        truncated = False

    matrix_counts = []
    matrix_pcts = []
    max_val = 0
    for yt in cm_labels:
        row_c = []
        row_p = []
        row_sum = sum(counts_by_pair.get((yt, yp), 0) for yp in cm_labels)
        for yp in cm_labels:
            v = int(counts_by_pair.get((yt, yp), 0))
            row_c.append(v)
            row_p.append(round((v / row_sum * 100.0) if row_sum else 0.0, 1))
            if v > max_val:
                max_val = v
        matrix_counts.append(row_c)
        matrix_pcts.append(row_p)

    cm = {
        "labels": cm_labels,
        "counts": matrix_counts,
        "row_pcts": matrix_pcts,
        "max_val": max_val,
        "truncated": truncated,
        "total_classes": len(labels_all),
    }
    return cm, report


def _timing_stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "total_s": 0.0, "count": 0}
    s = sorted(values)
    idx_95 = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return {
        "mean_ms": round(sum(s) / len(s), 1),
        "p95_ms": round(s[idx_95], 1),
        "total_s": round(sum(s) / 1000.0, 3),
        "count": len(s),
    }


def compute_run_analytics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute distributions, timings, Bird Det-vs-Seg agreement, and optional GT matrices."""
    parent_counts = Counter()
    subclass_counts = Counter()
    confidences: List[float] = []
    hist_bins = [0] * 10

    t_stage1: List[float] = []
    t_det: List[float] = []
    t_seg: List[float] = []
    t_rec: List[float] = []
    t_total: List[float] = []

    parent_true: List[str] = []
    parent_pred: List[str] = []
    sub_true: List[str] = []
    sub_pred: List[str] = []
    misclassified_indices: List[int] = []

    bird_det_preds: List[str] = []
    bird_seg_preds: List[str] = []

    # Per-stage rich summaries
    s1_confs: List[float] = []
    s1_models: Counter = Counter()
    s1_prob_sums: Dict[str, float] = {"bird": 0.0, "cat": 0.0, "dog": 0.0}
    s1_prob_n = 0

    det_ran = 0
    det_skipped = 0
    det_found = 0
    det_confs: List[float] = []
    det_strategies: Counter = Counter()
    det_models: Counter = Counter()
    det_per_image: List[Dict[str, Any]] = []

    seg_ran = 0
    seg_skipped = 0
    seg_fg_ratios: List[float] = []
    seg_models: Counter = Counter()
    seg_per_image: List[Dict[str, Any]] = []

    s3_bird_det_ok = 0
    s3_bird_seg_ok = 0
    s3_cd_seg = 0
    s3_cd_orig = 0
    s3_models: Counter = Counter()
    high_conf_count = 0

    for i, rec in enumerate(records):
        if rec.get("status") == "error":
            continue
        p_lbl = str(rec.get("pred_parent") or "unknown").strip().lower()
        s_lbl = str(rec.get("pred_subclass") or "unknown").strip()
        conf = float(rec.get("confidence") or 0.0)
        parent_counts[p_lbl] += 1
        subclass_counts[s_lbl] += 1
        confidences.append(conf)
        if conf >= 80.0:
            high_conf_count += 1
        b_idx = min(9, max(0, int(conf // 10)))
        hist_bins[b_idx] += 1

        lat = rec.get("latencies") or {}
        if lat.get("stage1_ms") is not None:
            t_stage1.append(float(lat["stage1_ms"]))
        if lat.get("detection_ms") is not None and lat["detection_ms"] > 0:
            t_det.append(float(lat["detection_ms"]))
        if lat.get("segmentation_ms") is not None and lat["segmentation_ms"] > 0:
            t_seg.append(float(lat["segmentation_ms"]))
        if lat.get("recognition_ms") is not None and lat["recognition_ms"] > 0:
            t_rec.append(float(lat["recognition_ms"]))
        if rec.get("total_ms") is not None:
            t_total.append(float(rec["total_ms"]))

        # Stage 1 details (optional for CLI records)
        p_info = rec.get("parent") or {}
        if p_info:
            if p_info.get("confidence") is not None:
                s1_confs.append(float(p_info["confidence"]))
            if p_info.get("model_used"):
                s1_models[str(p_info["model_used"])] += 1
            probs_map = p_info.get("probs") or {}
            if probs_map:
                s1_prob_n += 1
                for pk in ("bird", "cat", "dog"):
                    s1_prob_sums[pk] += float(probs_map.get(pk, 0.0))

        # Stage 2 details (optional for CLI records)
        s2_info = rec.get("stage2") or {}
        if "detection" in s2_info:
            d = s2_info["detection"] or {}
            if d.get("status") == "skipped":
                det_skipped += 1
            else:
                det_ran += 1
                boxes = d.get("boxes") or []
                top_c = float(boxes[0].get("confidence", 0.0)) if boxes else 0.0
                strat = str(d.get("strategy") or "")
                if boxes and top_c > 0.0 and strat != "full_frame_fallback":
                    det_found += 1
                    det_confs.append(top_c * 100.0 if top_c <= 1.0 else top_c)
                if d.get("strategy"):
                    det_strategies[str(d["strategy"])] += 1
                if d.get("model_used"):
                    det_models[str(d["model_used"])] += 1
                det_per_image.append({
                    "filename": rec.get("filename", ""),
                    "num_boxes": len(boxes),
                    "top_conf_pct": round(top_c * 100.0 if top_c <= 1.0 else top_c, 1),
                    "strategy": d.get("strategy") or "none",
                    "ms": round(float(d.get("latency_ms") or 0.0), 1),
                })

        if "segmentation" in s2_info:
            s = s2_info["segmentation"] or {}
            if s.get("status") == "skipped":
                seg_skipped += 1
            else:
                seg_ran += 1
                fg = float(s.get("fg_ratio") or 0.0)
                seg_fg_ratios.append(fg)
                if s.get("model_used"):
                    seg_models[str(s["model_used"])] += 1
                seg_per_image.append({
                    "filename": rec.get("filename", ""),
                    "fg_ratio": round(fg, 1),
                    "status": s.get("status") or "ok",
                    "parent": p_lbl,
                    "ms": round(float(s.get("latency_ms") or 0.0), 1),
                })

        # Stage 3 details (optional for CLI records)
        s3_info = rec.get("stage3") or {}
        if s3_info.get("type") == "bird":
            da = s3_info.get("detection_branch") or {}
            db = s3_info.get("segmentation_branch") or {}
            if da.get("status") == "ok":
                s3_bird_det_ok += 1
                if da.get("model_used"):
                    s3_models[str(da["model_used"])] += 1
            if db.get("status") == "ok":
                s3_bird_seg_ok += 1
                if db.get("model_used"):
                    s3_models[str(db["model_used"])] += 1
        elif s3_info.get("type") == "cat_dog":
            r3 = s3_info.get("recognition") or {}
            if r3.get("status") == "ok":
                if str(r3.get("mode_used", "")).startswith("orig"):
                    s3_cd_orig += 1
                else:
                    s3_cd_seg += 1
                if r3.get("arch_used"):
                    s3_models[str(r3["arch_used"])] += 1

        gt_p = normalize_parent(rec.get("true_parent"))
        gt_s = rec.get("true_subclass")
        is_err = False
        if gt_p:
            parent_true.append(gt_p)
            parent_pred.append(p_lbl)
            if gt_p != p_lbl:
                is_err = True
        if gt_s:
            _, gt_s_c = _lookup_canonical_subclass(gt_s, parent_hint=gt_p)
            gt_s_norm = (gt_s_c or gt_s).lower()
            pred_s_norm = s_lbl.lower()
            sub_true.append(gt_s_c or gt_s)
            sub_pred.append(s_lbl if pred_s_norm != gt_s_norm else (gt_s_c or gt_s))
            if gt_s_norm != pred_s_norm:
                is_err = True
        if is_err:
            misclassified_indices.append(i)

        if p_lbl == "bird":
            bd = rec.get("bird_det_pred")
            bs = rec.get("bird_seg_pred")
            if bd and bs:
                bird_det_preds.append(str(bd))
                bird_seg_preds.append(str(bs))

    conf_sorted = sorted(confidences)
    mean_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
    if conf_sorted:
        mid = len(conf_sorted) // 2
        median_conf = conf_sorted[mid] if len(conf_sorted) % 2 else (conf_sorted[mid - 1] + conf_sorted[mid]) / 2
    else:
        median_conf = 0.0

    # Bird Det vs Seg agreement
    bird_agreement = None
    if bird_det_preds and bird_seg_preds:
        agreed = sum(1 for a, b in zip(bird_det_preds, bird_seg_preds) if a.lower() == b.lower())
        labels = sorted(set(bird_det_preds) | set(bird_seg_preds))
        if len(labels) > 12:
            top = [lbl for lbl, _ in (Counter(bird_det_preds) + Counter(bird_seg_preds)).most_common(12)]
            labels = top
        pairs = Counter(zip(bird_det_preds, bird_seg_preds))
        counts = [[int(pairs.get((r, c), 0)) for c in labels] for r in labels]
        bird_agreement = {
            "total_birds": len(bird_det_preds),
            "agreed": agreed,
            "agreement_pct": round(agreed / len(bird_det_preds) * 100.0, 1),
            "matrix": {
                "labels": labels,
                "counts": counts,
                "max_val": max((max(row) for row in counts), default=0),
            },
        }

    parent_cm = parent_report = subclass_cm = subclass_report = None
    if parent_true:
        parent_cm, parent_report = _confusion_and_report(parent_true, parent_pred, fixed_labels=["bird", "cat", "dog"])
    if sub_true:
        subclass_cm, subclass_report = _confusion_and_report(sub_true, sub_pred, fixed_labels=None, max_cm_labels=20)

    stage_summaries = {
        "stage1": {
            "count": len(confidences),
            "mean_conf": round(sum(s1_confs) / len(s1_confs), 2) if s1_confs else 0.0,
            "mean_ms": _timing_stats(t_stage1)["mean_ms"],
            "models_used": [m for m, _ in s1_models.most_common(4)],
            "probs_avg": {
                k: round(s1_prob_sums[k] / s1_prob_n, 2) if s1_prob_n else 0.0
                for k in ("bird", "cat", "dog")
            },
        },
        "stage2_detection": {
            "ran_count": det_ran,
            "skipped_count": det_skipped,
            "detected_count": det_found,
            "mean_top_conf_pct": round(sum(det_confs) / len(det_confs), 1) if det_confs else 0.0,
            "mean_ms": _timing_stats(t_det)["mean_ms"],
            "models_used": [m for m, _ in det_models.most_common(4)],
            "strategies": dict(det_strategies),
            "per_image": det_per_image[:24],
        },
        "stage2_segmentation": {
            "ran_count": seg_ran,
            "skipped_count": seg_skipped,
            "mean_fg_ratio": round(sum(seg_fg_ratios) / len(seg_fg_ratios), 1) if seg_fg_ratios else 0.0,
            "mean_ms": _timing_stats(t_seg)["mean_ms"],
            "models_used": [m for m, _ in seg_models.most_common(4)],
            "per_image": seg_per_image[:24],
        },
        "stage3": {
            "bird_det_ok": s3_bird_det_ok,
            "bird_seg_ok": s3_bird_seg_ok,
            "cat_dog_seg_count": s3_cd_seg,
            "cat_dog_orig_count": s3_cd_orig,
            "high_conf_count": high_conf_count,
            "high_conf_pct": round((high_conf_count / len(confidences) * 100.0), 1) if confidences else 0.0,
            "mean_ms": _timing_stats(t_rec)["mean_ms"],
            "models_used": [m for m, _ in s3_models.most_common(6)],
        },
    }

    return {
        "total_images": len(records),
        "processed_ok": len(confidences),
        "has_ground_truth": bool(parent_true or sub_true),
        "has_parent_gt": bool(parent_true),
        "has_subclass_gt": bool(sub_true),
        "parent_counts": {k: int(parent_counts.get(k, 0)) for k in ("bird", "cat", "dog")},
        "subclass_counts": [
            {"label": lbl, "count": int(cnt)} for lbl, cnt in subclass_counts.most_common(15)
        ],
        "confidence_histogram": {
            "bin_labels": [f"{i*10}-{(i+1)*10}" for i in range(10)],
            "counts": hist_bins,
            "mean": round(mean_conf, 2),
            "median": round(median_conf, 2),
        },
        "stage_timings": {
            "stage1": _timing_stats(t_stage1),
            "detection": _timing_stats(t_det),
            "segmentation": _timing_stats(t_seg),
            "recognition": _timing_stats(t_rec),
            "total": _timing_stats(t_total),
        },
        "stage_summaries": stage_summaries,
        "bird_agreement": bird_agreement,
        "parent_cm": parent_cm,
        "parent_report": parent_report,
        "subclass_cm": subclass_cm,
        "subclass_report": subclass_report,
        "misclassified_indices": misclassified_indices,
    }


# ---------------------------------------------------------------------------
# Dataset Folder Inspection, Validation Split Discovery & Cat/Dog Training Report
# ---------------------------------------------------------------------------

STAGE1_VAL_CSV_CANDIDATES = (
    REPO_ROOT / "cat_dog_bird classification" / "Effiecient net 80" / "stage1_val.csv",
    REPO_ROOT / "cat_dog_bird classification" / "ConvNeXt_Tiny" / "stage1_val (2).csv",
    REPO_ROOT / "cat_dog_bird classification" / "Effiecient net 80" / "stage1_val (1).csv",
)
CAT_DOG_VAL_CSV = REPO_ROOT / "cat_dog_recognition" / "cat_dog_val_split.csv"

CN_VAL_OUT_DIR = (
    REPO_ROOT
    / "local"
    / "models"
    / "convnextv2"
    / "convnextv2_base"
    / "cat-dog-convnextv2base-ep15-16batch-lr3e-5-384x384_cat()_dog()"
    / "convnextv2_base_384_outputs"
)
EVA_VAL_OUT_DIR = (
    REPO_ROOT
    / "local"
    / "models"
    / "eva"
    / "cat-dog-eva02large-ep15-16batch-lr2e-5-448x448"
    / "outputs"
)


def _match_dataset_rel(raw_fp: str, root: Path) -> Optional[Path]:
    s = (raw_fp or "").replace("\\", "/")
    for anchor in ("Birds/", "Cats/", "Dogs/"):
        idx = s.find(anchor)
        if idx != -1:
            cand = root / s[idx:]
            if cand.is_file():
                return cand
    return None


def _resolve_val_items_from_csv(root: Path, max_images: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    # 1. Official Stage 1 3,453-image validation split
    for csv_path in STAGE1_VAL_CSV_CANDIDATES:
        if not csv_path.is_file():
            continue
        items: List[Dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                matched = _match_dataset_rel(row.get("filepath") or "", root)
                if matched is None:
                    continue
                tp = normalize_parent(row.get("parent_class"))
                ts_raw = (row.get("raw_subclass") or row.get("subclass") or "").strip()
                if "__" in ts_raw:
                    ts_raw = ts_raw.split("__", 1)[1]
                _, ts_canon = _lookup_canonical_subclass(ts_raw, parent_hint=tp)
                items.append({
                    "path": str(matched.resolve()),
                    "filename": matched.name,
                    "true_parent": tp,
                    "true_subclass": ts_canon or (ts_raw or None),
                })
                if max_images and len(items) >= max_images:
                    break
        if items:
            return items, csv_path.name

    # 2. Cat & Dog validation split CSV
    if CAT_DOG_VAL_CSV.is_file():
        items = []
        with CAT_DOG_VAL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel = (row.get("image_rel_path") or "").replace("\\", "/")
                if not rel:
                    continue
                cand = root / rel
                if not cand.is_file():
                    continue
                tp = normalize_parent(row.get("animal"))
                ts_raw = (row.get("breed") or "").strip()
                _, ts_canon = _lookup_canonical_subclass(ts_raw, parent_hint=tp)
                items.append({
                    "path": str(cand.resolve()),
                    "filename": cand.name,
                    "true_parent": tp,
                    "true_subclass": ts_canon or (ts_raw or None),
                })
                if max_images and len(items) >= max_images:
                    break
        if items:
            return items, CAT_DOG_VAL_CSV.name

    return [], None


def inspect_dataset_folder(raw_path: str | Path) -> Dict[str, Any]:
    """Return per-family counts, assets (images/masks/bboxes), and validation split availability."""
    root = Path(str(raw_path).strip().strip('"'))
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    families: Dict[str, Dict[str, Any]] = {}
    if root.is_dir():
        import os

        for folder, key in (("Birds", "birds"), ("Cats", "cats"), ("Dogs", "dogs")):
            fdir = root / folder
            if not fdir.is_dir():
                fdir = next((d for d in root.iterdir() if d.is_dir() and d.name.lower() == folder.lower()), fdir)
            if not fdir.is_dir():
                continue
            img_dir = fdir / "images"
            if not img_dir.is_dir():
                img_dir = fdir
            subclasses = [d for d in img_dir.iterdir() if d.is_dir() and d.name.lower() not in IGNORED_SUBDIR_NAMES]
            n_img = 0
            for _, dirnames, filenames in os.walk(img_dir):
                dirnames[:] = [d for d in dirnames if d.lower() not in IGNORED_SUBDIR_NAMES]
                for fn in filenames:
                    if Path(fn).suffix.lower() in IMG_EXTS:
                        n_img += 1
            families[key] = {
                "images": int(n_img),
                "subclasses": int(len(subclasses)),
                "has_images": bool(n_img > 0),
                "has_masks": (fdir / "masks").is_dir(),
                "has_bboxes": (fdir / "bboxes").is_dir(),
            }

    val_items, val_source = _resolve_val_items_from_csv(root, max_images=None) if root.is_dir() else ([], None)
    return {
        "families": families,
        "val_available": bool(val_items),
        "val_count": len(val_items),
        "val_source": val_source,
    }


def discover_validation_subset(raw_path: str | Path, max_images: Optional[int] = None) -> Dict[str, Any]:
    """Return validation-only items using official split CSVs, or deterministic 20% stratified fallback."""
    root = Path(str(raw_path).strip().strip('"'))
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    if root.is_dir():
        csv_items, csv_name = _resolve_val_items_from_csv(root, max_images=max_images)
        if csv_items:
            parent_classes = sorted({it["true_parent"] for it in csv_items if it["true_parent"]})
            sub_classes = sorted({it["true_subclass"] for it in csv_items if it["true_subclass"]})
            return {
                "path": str(root.resolve()),
                "is_file": False,
                "count": len(csv_items),
                "mode": "labeled",
                "has_parent_gt": bool(parent_classes),
                "has_subclass_gt": bool(sub_classes),
                "parent_classes": parent_classes,
                "subclass_count": len(sub_classes),
                "sample_filenames": [it["filename"] for it in csv_items[:8]],
                "subset_source": f"{csv_name} ({len(csv_items):,} images)",
                "items": csv_items,
            }

    # Deterministic 20% stratified fallback
    full = discover_inputs(root, max_images=None)
    all_items = full.get("items") or []
    rng = random.Random(42)
    by_key: Dict[str, List[Dict[str, Any]]] = {}
    for it in all_items:
        k = f"{it.get('true_parent') or 'unknown'}::{it.get('true_subclass') or 'all'}"
        by_key.setdefault(k, []).append(it)
    val_items: List[Dict[str, Any]] = []
    for k in sorted(by_key.keys()):
        bucket = list(by_key[k])
        rng.shuffle(bucket)
        take = max(1, int(round(len(bucket) * 0.2))) if len(bucket) > 1 else 1
        val_items.extend(bucket[:take])
    if max_images:
        val_items = val_items[:max_images]

    parent_classes = sorted({it["true_parent"] for it in val_items if it["true_parent"]})
    sub_classes = sorted({it["true_subclass"] for it in val_items if it["true_subclass"]})
    return {
        "path": full["path"],
        "is_file": full["is_file"],
        "count": len(val_items),
        "mode": full["mode"],
        "has_parent_gt": bool(parent_classes),
        "has_subclass_gt": bool(sub_classes),
        "parent_classes": parent_classes,
        "subclass_count": len(sub_classes),
        "sample_filenames": [it["filename"] for it in val_items[:8]],
        "subset_source": f"Deterministic 20% split ({len(val_items):,} images)",
        "items": val_items,
    }


@lru_cache(maxsize=1)
def load_cat_dog_training_report() -> Dict[str, Any]:
    """Load exact Cat/Dog validation metrics, confusion matrices, and per-breed accuracies from saved .npy files."""
    import numpy as np

    report: Dict[str, Any] = {}
    cn_probs_dir = CN_VAL_OUT_DIR / "val_probs"
    eva_probs_dir = EVA_VAL_OUT_DIR / "val_probs"
    if not cn_probs_dir.is_dir() or not eva_probs_dir.is_dir():
        return report

    cn_meta = json.loads((CN_VAL_OUT_DIR / "results.json").read_text(encoding="utf-8")) if (CN_VAL_OUT_DIR / "results.json").is_file() else {}
    eva_meta = json.loads((EVA_VAL_OUT_DIR / "results.json").read_text(encoding="utf-8")) if (EVA_VAL_OUT_DIR / "results.json").is_file() else {}

    for run_key, animal, mode in (
        ("Cats_segmented", "Cats", "segmented"),
        ("Dogs_segmented", "Dogs", "segmented"),
        ("Cats_original", "Cats", "original"),
        ("Dogs_original", "Dogs", "original"),
    ):
        cn_p_path = cn_probs_dir / f"{run_key}_probs.npy"
        eva_p_path = eva_probs_dir / f"{run_key}_probs.npy"
        y_path = cn_probs_dir / f"{run_key}_labels.npy"
        if not (cn_p_path.is_file() and eva_p_path.is_file() and y_path.is_file()):
            continue

        cp = np.load(cn_p_path)
        ep = np.load(eva_p_path)
        y = np.load(y_path)
        n_cls = int(cp.shape[1])

        img_root = DEFAULT_DATASET_ROOT / animal / "images"
        if img_root.is_dir():
            raw_names = sorted(d.name for d in img_root.iterdir() if d.is_dir())
        else:
            raw_names = []
        class_names = [n.replace("_", " ").title() for n in raw_names[:n_cls]]
        while len(class_names) < n_cls:
            class_names.append(f"Class {len(class_names)}")

        cn_ms = float(cn_meta.get(run_key, {}).get("ms_per_image", 75.0))
        eva_ms = float(eva_meta.get(run_key, {}).get("ms_per_image", 41.5))

        variants: Dict[str, Any] = {}
        for var_key, var_label, probs, ms_img in (
            ("ensemble", "Ensemble (50/50)", 0.5 * cp + 0.5 * ep, round(cn_ms + eva_ms, 1)),
            ("convnext", "ConvNeXt V2-Base (384)", cp, round(cn_ms, 1)),
            ("eva", "EVA-02 Large (448)", ep, round(eva_ms, 1)),
        ):
            preds = probs.argmax(axis=1)
            acc = float((preds == y).mean() * 100.0)
            cm = [[0] * n_cls for _ in range(n_cls)]
            for yt, yp in zip(y.tolist(), preds.tolist()):
                cm[int(yt)][int(yp)] += 1
            f1s: List[float] = []
            per_class: List[Dict[str, Any]] = []
            max_val = 0
            for c in range(n_cls):
                tp = cm[c][c]
                sup = sum(cm[c])
                pred_n = sum(cm[r][c] for r in range(n_cls))
                max_val = max(max_val, max(cm[c]))
                prec = (tp / pred_n) if pred_n else 0.0
                rec = (tp / sup) if sup else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                f1s.append(f1)
                per_class.append({
                    "label": class_names[c],
                    "value": round(rec * 100.0, 2),
                    "correct": int(tp),
                    "total": int(sup),
                })
            row_pcts = [
                [round((v / sum(row) * 100.0) if sum(row) else 0.0, 1) for v in row]
                for row in cm
            ]
            variants[var_key] = {
                "title": f"{var_label} · {animal} ({mode.title()})",
                "subtitle": f"Validation · {len(y):,} images · {n_cls} breeds",
                "kpis": [
                    {"label": "Accuracy", "value": f"{acc:.2f}%"},
                    {"label": "Macro F1", "value": f"{float(np.mean(f1s)) * 100.0:.2f}%"},
                    {"label": "Time per image", "value": f"{ms_img:.1f} ms"},
                ],
                "confusion_matrix": {
                    "labels": class_names,
                    "counts": cm,
                    "row_pcts": row_pcts,
                    "max_val": int(max_val),
                },
                "per_class": per_class,
                "errors": int((preds != y).sum()),
                "total": int(len(y)),
                "accuracy": round(acc, 2),
                "macro_f1": round(float(np.mean(f1s)) * 100.0, 2),
                "ms_per_image": ms_img,
            }
        report[run_key] = variants

    return report
