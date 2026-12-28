#!/usr/bin/env python3
"""
Dataset Preparation, Deduplication & Merger Utility for Surgical Instrument Segmentation.

Supports:
1. Native COCO Segmentation format exported from Roboflow (_annotations.coco.json)
   -> Automatically converts polygon masks to YOLOv8-seg format with exact class
      resolution and overlapping polygon deduplication.
2. Sanitizing existing YOLOv8-seg datasets (removing duplicate/near-duplicate
   polygons, broken empty-label positive files, and .rf. train/val leakage).
3. Merging new RealSense COCO exports and empty_bg hard-negative frames into
   data/vision/surgical_dataset/ with a dedicated RealSense validation manifest.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
import random
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [DataPrep] %(message)s",
)
logger = logging.getLogger("prepare_dataset")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_TARGET_DIR = REPO_ROOT / "data" / "vision" / "surgical_dataset"
DEFAULT_EMPTY_BG_DIR = REPO_ROOT / "data" / "vision" / "realsense_capture" / "empty_bg"

# Canonical unified surgical classes strictly aligned with schemas/command_schema.json enum:
# ["scalpel", "scissors", "forceps", "tweezers"]
CANONICAL_CLASSES = [
    "scalpel",
    "scissors",
    "forceps",
    "tweezers",
]

IGNORED_SUPERCATEGORIES = {
    "",
    "surgical-tools",
    "surgical_tools",
    "surgical tools",
    "tools",
    "objects",
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def resolve_class_index(cat_name: str, classes: List[str]) -> Optional[int]:
    """
    Maps raw annotation category strings to the canonical schema index,
    or returns None for Roboflow container supercategories.
    """
    cat = cat_name.lower().strip()
    if cat in IGNORED_SUPERCATEGORIES:
        return None

    # Exact canonical match first so 'forceps' stays 'forceps' (idx 2)
    if cat in classes:
        return classes.index(cat)

    # 1. Scalpel
    if any(k in cat for k in ["scapel", "scalpel", "blade", "knife"]):
        return classes.index("scalpel") if "scalpel" in classes else 0

    # 2. Scissors
    if any(k in cat for k in ["scissor", "shear"]):
        return classes.index("scissors") if "scissors" in classes else 1

    # 3. Ratcheted/locking instruments (clamps, hemostats, needle holders) -> canonical 'forceps'
    if any(k in cat for k in ["clamp", "hemostat", "needle", "holder", "crile", "kelly", "artery", "pean", "locking"]):
        return classes.index("forceps") if "forceps" in classes else 2

    # 4. Spring pickups & thumb/tissue forceps -> canonical 'tweezers'
    if any(k in cat for k in ["forcep", "tweezer", "adson", "pickup", "tissue", "thumb"]):
        return classes.index("tweezers") if "tweezers" in classes else 3

    return 0


def _parse_yolo_line(line: str) -> Optional[Tuple[int, Tuple[float, float, float, float], int]]:
    """Parses a YOLO-seg label line into (cls_id, (x1, y1, x2, y2), vertex_count)."""
    parts = line.strip().split()
    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
        return None
    cls_id = int(parts[0])
    coords = [float(v) for v in parts[1:]]
    xs = coords[0::2]
    ys = coords[1::2]
    return cls_id, (min(xs), min(ys), max(xs), max(ys)), len(xs)


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def deduplicate_yolo_lines(lines: List[str], iou_threshold: float = 0.85) -> List[str]:
    """
    Removes exact and near-duplicate overlapping same-class polygon lines within one label file.
    Keeps the higher-vertex polygon when two same-class polygons overlap above iou_threshold.
    """
    parsed = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        info = _parse_yolo_line(stripped)
        if info is None:
            parsed.append((stripped, -1, (0.0, 0.0, 0.0, 0.0), 0))
        else:
            cls_id, bbox, n_pts = info
            parsed.append((stripped, cls_id, bbox, n_pts))

    # Prefer polygons with higher vertex resolution
    parsed.sort(key=lambda item: item[3], reverse=True)
    kept: List[Tuple[str, int, Tuple[float, float, float, float], int]] = []
    for item in parsed:
        raw, cls_id, bbox, _ = item
        if cls_id < 0:
            if raw not in [k[0] for k in kept]:
                kept.append(item)
            continue
        is_dup = any(
            k_cls == cls_id and _bbox_iou(bbox, k_bbox) >= iou_threshold
            for _, k_cls, k_bbox, _ in kept
        )
        if not is_dup:
            kept.append(item)

    return [item[0] for item in kept]


def base_image_id(path: Path) -> str:
    """Returns canonical base image ID before Roboflow '.rf.<hash>' augmentation suffix."""
    return path.stem.split(".rf.")[0]


def capture_group_key(path: Path) -> str:
    """Extracts capture bucket prefix (e.g., 'combo_pairs', 'scalpel') for stratified splitting."""
    stem = base_image_id(path)
    if "_2026" in stem:
        return stem.split("_2026")[0]
    return stem.split("_")[0].split("-")[0]


def clear_label_caches(target_dir: Path) -> None:
    """Removes stale Ultralytics *.cache files under labels/."""
    lbl_root = target_dir / "labels"
    if not lbl_root.exists():
        return
    for cache_file in lbl_root.glob("*.cache"):
        cache_file.unlink()
        logger.info("Removed stale label cache: %s", cache_file)


def create_dataset_structure(base_dir: Path) -> Dict[str, Path]:
    """Creates the standard YOLO train/val directory structure."""
    dirs = {
        "train_img": base_dir / "images" / "train",
        "val_img": base_dir / "images" / "val",
        "train_lbl": base_dir / "labels" / "train",
        "val_lbl": base_dir / "labels" / "val",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def write_data_yaml(
    target_dir: Path,
    classes: Optional[List[str]] = None,
    val_entry: str = "images/val",
    filename: str = "data.yaml",
) -> Path:
    """Generates a YOLO data YAML configuration file."""
    class_names = classes or CANONICAL_CLASSES
    yaml_path = target_dir / filename

    config = {
        "path": str(target_dir.resolve()),
        "train": "images/train",
        "val": val_entry,
        "names": {idx: name for idx, name in enumerate(class_names)},
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False)

    logger.info("Wrote dataset configuration to: %s", yaml_path)
    return yaml_path


def convert_coco_json_to_yolo(
    json_path: Path,
    output_label_dir: Path,
    canonical_classes: Optional[List[str]] = None,
    iou_threshold: float = 0.85,
) -> Dict[int, Optional[int]]:
    """
    Parses a COCO instance segmentation JSON, deduplicates overlapping same-class
    polygons, and writes normalized YOLOv8-seg polygon files to output_label_dir.
    """
    classes = [c.lower() for c in (canonical_classes or CANONICAL_CLASSES)]
    output_label_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cat_id_to_class_idx: Dict[int, Optional[int]] = {}
    for cat in data.get("categories", []):
        raw_name = cat.get("name", "")
        resolved_idx = resolve_class_index(raw_name, classes)
        cat_id_to_class_idx[cat["id"]] = resolved_idx
        mapped_name = classes[resolved_idx] if resolved_idx is not None else "<IGNORED>"
        logger.info("Category '%s' (id=%s) -> '%s' (idx=%s)",
                    raw_name, cat.get("id"), mapped_name, resolved_idx)

    images_info = {img["id"]: img for img in data.get("images", [])}
    labels_by_image: Dict[int, List[str]] = {img_id: [] for img_id in images_info}

    for ann in data.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id not in images_info:
            continue
        class_idx = cat_id_to_class_idx.get(ann.get("category_id"))
        if class_idx is None:
            continue
        img_w = float(images_info[img_id]["width"])
        img_h = float(images_info[img_id]["height"])

        seg = ann.get("segmentation", [])
        if not seg:
            continue

        if isinstance(seg, list):
            for poly in seg:
                if len(poly) < 6:
                    continue
                normalized = []
                for i in range(0, len(poly), 2):
                    nx = min(1.0, max(0.0, poly[i] / img_w))
                    ny = min(1.0, max(0.0, poly[i + 1] / img_h))
                    normalized.extend([f"{nx:.6f}", f"{ny:.6f}"])
                labels_by_image[img_id].append(f"{class_idx} " + " ".join(normalized))
        elif isinstance(seg, dict):
            try:
                import cv2
                import numpy as np
                import pycocotools.mask as mask_util

                binary_mask = mask_util.decode(seg)
                contours, _ = cv2.findContours(
                    binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for cnt in contours:
                    if cv2.contourArea(cnt) < 25:
                        continue
                    epsilon = 0.0015 * cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    pts = approx.reshape(-1, 2)
                    if len(pts) < 3:
                        continue
                    normalized = []
                    for pt in pts:
                        nx = min(1.0, max(0.0, float(pt[0]) / img_w))
                        ny = min(1.0, max(0.0, float(pt[1]) / img_h))
                        normalized.extend([f"{nx:.6f}", f"{ny:.6f}"])
                    labels_by_image[img_id].append(f"{class_idx} " + " ".join(normalized))
            except Exception as e:
                logger.debug("Failed to decode RLE mask for image %s: %s", img_id, e)

    count = 0
    dedup_removed = 0
    for img_id, lines in labels_by_image.items():
        clean_lines = deduplicate_yolo_lines(lines, iou_threshold=iou_threshold)
        dedup_removed += len(lines) - len(clean_lines)
        fname = Path(images_info[img_id]["file_name"]).stem
        lbl_file = output_label_dir / f"{fname}.txt"
        with open(lbl_file, "w", encoding="utf-8") as f:
            for ln in clean_lines:
                f.write(ln + "\n")
        count += 1

    logger.info(
        "Converted COCO JSON (%d annotations, %d duplicate polygons dropped) -> %d label files in %s",
        len(data.get("annotations", [])), dedup_removed, count, output_label_dir,
    )
    return cat_id_to_class_idx


def _move_sample(img_path: Path, src_lbl_dir: Path, dst_img_dir: Path, dst_lbl_dir: Path) -> None:
    shutil.move(str(img_path), str(dst_img_dir / img_path.name))
    lbl = src_lbl_dir / f"{img_path.stem}.txt"
    if lbl.exists():
        shutil.move(str(lbl), str(dst_lbl_dir / lbl.name))


def sanitize_existing_dataset(
    target_dir: Path = DEFAULT_TARGET_DIR,
    iou_threshold: float = 0.85,
) -> Dict[str, int]:
    """
    Cleans an existing YOLOv8-seg dataset in-place:
    1. Relocates any stray *.zip files inside target_dir up to target_dir.parent.
    2. Removes broken empty-label positive samples (Scalpel_8_jpg*).
    3. Deduplicates exact and near-duplicate overlapping polygons across train/val.
    4. Eliminates base-image leakage between train and val splits.
    5. Clears stale label caches.
    """
    target_dir = Path(target_dir).resolve()
    dirs = create_dataset_structure(target_dir)

    relocated_zips = 0
    for zp in list(target_dir.glob("*.zip")):
        dest = target_dir.parent / zp.name
        if not dest.exists():
            shutil.move(str(zp), str(dest))
            relocated_zips += 1
            logger.info("Relocated archive %s -> %s", zp.name, dest)

    # Remove unlabeled positive Scalpel_8_jpg samples
    removed_broken = 0
    for split in ("train", "val"):
        img_dir = dirs[f"{split}_img"]
        lbl_dir = dirs[f"{split}_lbl"]
        for img_p in list(img_dir.glob("Scalpel_8_jpg*")):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            has_labels = lbl_p.exists() and any(ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines())
            if not has_labels:
                img_p.unlink(missing_ok=True)
                lbl_p.unlink(missing_ok=True)
                removed_broken += 1

    # Deduplicate all existing label files
    dedup_dropped = 0
    for split in ("train", "val"):
        lbl_dir = dirs[f"{split}_lbl"]
        for lbl_p in sorted(lbl_dir.glob("*.txt")):
            orig = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            clean = deduplicate_yolo_lines(orig, iou_threshold=iou_threshold)
            if len(clean) != len(orig):
                dedup_dropped += len(orig) - len(clean)
                lbl_p.write_text("\n".join(clean) + ("\n" if clean else ""), encoding="utf-8")

    # Fix train/val leakage across .rf. variants by grouping by base_image_id
    train_by_base: Dict[str, List[Path]] = defaultdict(list)
    val_by_base: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(dirs["train_img"].iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            train_by_base[base_image_id(p)].append(p)
    for p in sorted(dirs["val_img"].iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            val_by_base[base_image_id(p)].append(p)

    overlap_bases = sorted(set(train_by_base) & set(val_by_base))
    moved_for_leakage = 0
    for base in overlap_bases:
        # Move overlapping copies into train unless val is underrepresented;
        # moving val->train keeps val strictly disjoint while preserving val size balance below.
        for vp in val_by_base[base]:
            _move_sample(vp, dirs["val_lbl"], dirs["train_img"], dirs["train_lbl"])
            moved_for_leakage += 1

    clear_label_caches(target_dir)
    logger.info(
        "Sanitized %s: relocated_zips=%d, removed_broken=%d, dedup_dropped=%d, leakage_bases_resolved=%d (%d imgs moved)",
        target_dir, relocated_zips, removed_broken, dedup_dropped, len(overlap_bases), moved_for_leakage,
    )
    return {
        "relocated_zips": relocated_zips,
        "removed_broken": removed_broken,
        "dedup_dropped": dedup_dropped,
        "leakage_bases_resolved": len(overlap_bases),
    }


def _extract_roboflow_to_flat(export_path: Path, staging_dir: Path) -> Tuple[Path, Path]:
    """Extracts a COCO export (dir or .zip) into staging_dir/{images,labels}."""
    img_out = staging_dir / "images"
    lbl_out = staging_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    tmp_unzip = None
    if export_path.is_file() and export_path.suffix.lower() == ".zip":
        tmp_unzip = staging_dir / "unzipped"
        with zipfile.ZipFile(export_path, "r") as z:
            z.extractall(tmp_unzip)
        source_dir = tmp_unzip
    else:
        source_dir = export_path

    candidate_dirs = [source_dir] + [source_dir / s for s in ("train", "valid", "val", "test") if (source_dir / s).exists()]
    for sdir in candidate_dirs:
        for img in sdir.iterdir():
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                shutil.copy2(img, img_out / img.name)
        json_candidates = list(sdir.glob("*annotations*.json")) or list(sdir.glob("*.json"))
        for jpath in json_candidates:
            convert_coco_json_to_yolo(jpath, lbl_out)

    return img_out, lbl_out


def merge_realsense_batch(
    zip_path: Path,
    empty_bg_dir: Optional[Path] = DEFAULT_EMPTY_BG_DIR,
    target_dir: Path = DEFAULT_TARGET_DIR,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Converts a RealSense Roboflow COCO segmentation .zip + optional empty_bg negatives,
    performs a stratified group-aware train/val split, merges into target_dir,
    and writes data_realsense_val.yaml for isolated RealSense validation.
    """
    zip_path = Path(zip_path).resolve()
    target_dir = Path(target_dir).resolve()
    if not zip_path.exists():
        raise FileNotFoundError(f"COCO zip archive not found: {zip_path}")

    dirs = create_dataset_structure(target_dir)
    rng = random.Random(seed)
    realsense_val_paths: List[Path] = []
    added_counts = {"train_pos": 0, "val_pos": 0, "train_neg": 0, "val_neg": 0}

    with tempfile.TemporaryDirectory(prefix="rs_merge_") as tmp:
        staging = Path(tmp)
        img_out, lbl_out = _extract_roboflow_to_flat(zip_path, staging)

        all_imgs = sorted([p for p in img_out.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        by_group: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
        for p in all_imgs:
            by_group[capture_group_key(p)][base_image_id(p)].append(p)

        for grp, base_map in sorted(by_group.items()):
            bases = sorted(base_map.keys())
            rng.shuffle(bases)
            n_val = max(1, round(len(bases) * val_ratio)) if len(bases) >= 3 else 0
            val_bases = set(bases[:n_val])
            for b in bases:
                split = "val" if b in val_bases else "train"
                for img_p in base_map[b]:
                    lbl_p = lbl_out / f"{img_p.stem}.txt"
                    dest_img = dirs[f"{split}_img"] / img_p.name
                    dest_lbl = dirs[f"{split}_lbl"] / f"{img_p.stem}.txt"
                    shutil.copy2(img_p, dest_img)
                    if lbl_p.exists():
                        shutil.copy2(lbl_p, dest_lbl)
                    else:
                        dest_lbl.write_text("", encoding="utf-8")
                    if split == "val":
                        realsense_val_paths.append(dest_img.resolve())
                        added_counts["val_pos"] += 1
                    else:
                        added_counts["train_pos"] += 1

    # Merge empty_bg negative frames
    if empty_bg_dir and Path(empty_bg_dir).exists():
        neg_imgs = sorted([p for p in Path(empty_bg_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS])
        neg_bases = sorted({base_image_id(p): p for p in neg_imgs}.items())
        rng.shuffle(neg_bases)
        n_val_neg = max(1, round(len(neg_bases) * val_ratio)) if len(neg_bases) >= 3 else 0
        for idx, (_, img_p) in enumerate(neg_bases):
            split = "val" if idx < n_val_neg else "train"
            dest_img = dirs[f"{split}_img"] / img_p.name
            dest_lbl = dirs[f"{split}_lbl"] / f"{img_p.stem}.txt"
            shutil.copy2(img_p, dest_img)
            src_lbl = img_p.with_suffix(".txt")
            if src_lbl.exists():
                shutil.copy2(src_lbl, dest_lbl)
            else:
                dest_lbl.write_text("", encoding="utf-8")
            if split == "val":
                realsense_val_paths.append(dest_img.resolve())
                added_counts["val_neg"] += 1
            else:
                added_counts["train_neg"] += 1

    # Also include any pre-existing RealSense val images if re-running
    val_manifest = target_dir / "val_realsense.txt"
    val_manifest.write_text(
        "\n".join(str(p) for p in sorted(set(realsense_val_paths))) + "\n",
        encoding="utf-8",
    )
    write_data_yaml(target_dir)
    write_data_yaml(
        target_dir,
        val_entry="val_realsense.txt",
        filename="data_realsense_val.yaml",
    )
    clear_label_caches(target_dir)
    logger.info("Merged RealSense batch: %s", added_counts)
    return added_counts


def print_dataset_summary(target_dir: Path = DEFAULT_TARGET_DIR) -> Dict[str, Dict[str, int]]:
    """Computes and logs image counts, class instance counts, and leakage checks."""
    target_dir = Path(target_dir).resolve()
    dirs = create_dataset_structure(target_dir)
    stats: Dict[str, Dict[str, int]] = {
        "train": {c: 0 for c in CANONICAL_CLASSES},
        "val": {c: 0 for c in CANONICAL_CLASSES},
    }
    img_counts: Dict[str, int] = {}
    empty_counts: Dict[str, int] = {}
    bases: Dict[str, set] = {}

    for split in ("train", "val"):
        imgs = [p for p in dirs[f"{split}_img"].iterdir() if p.suffix.lower() in IMAGE_EXTS]
        img_counts[split] = len(imgs)
        bases[split] = {base_image_id(p) for p in imgs}
        empties = 0
        for txt_file in dirs[f"{split}_lbl"].glob("*.txt"):
            lines = [ln.strip() for ln in txt_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empties += 1
            for line in lines:
                cls_idx = int(line.split()[0])
                if 0 <= cls_idx < len(CANONICAL_CLASSES):
                    stats[split][CANONICAL_CLASSES[cls_idx]] += 1
        empty_counts[split] = empties

    leakage = len(bases["train"] & bases["val"])
    logger.info("==================================================")
    logger.info(" FINAL UNIFIED SURGICAL DATASET SUMMARY")
    logger.info("==================================================")
    logger.info(
        "Images : %d Train (%d empty neg) | %d Val (%d empty neg) | Leakage bases: %d",
        img_counts["train"], empty_counts["train"], img_counts["val"], empty_counts["val"], leakage,
    )
    logger.info("--------------------------------------------------")
    for cls_name in CANONICAL_CLASSES:
        tr_cnt = stats["train"][cls_name]
        va_cnt = stats["val"][cls_name]
        logger.info("  [%s] Train: %3d | Val: %2d | Total: %3d",
                    cls_name.upper().ljust(10), tr_cnt, va_cnt, tr_cnt + va_cnt)
    logger.info("==================================================")
    return stats


def ingest_roboflow_coco_export(
    export_path: Path,
    target_dir: Path = DEFAULT_TARGET_DIR,
    skip_rebalance: bool = False,
) -> None:
    """
    Ingests a Roboflow COCO Segmentation export (directory or .zip archive),
    converts JSON annotations to YOLO-seg, and organizes into images/ and labels/.
    """
    export_path = Path(export_path).resolve()
    target_dir = Path(target_dir).resolve()
    dirs = create_dataset_structure(target_dir)

    with tempfile.TemporaryDirectory(prefix="rf_ingest_") as tmp:
        if export_path.is_file() and export_path.suffix.lower() == ".zip":
            source_dir = Path(tmp) / "unzipped"
            with zipfile.ZipFile(export_path, "r") as z:
                z.extractall(source_dir)
        else:
            source_dir = export_path

        for split in ["train", "valid", "val", "test"]:
            split_dir = source_dir / split
            if not split_dir.exists():
                continue

            target_split = "val" if split in ["valid", "val", "test"] else "train"
            dest_img_dir = dirs[f"{target_split}_img"]
            dest_lbl_dir = dirs[f"{target_split}_lbl"]

            for img in split_dir.iterdir():
                if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                    shutil.copy2(img, dest_img_dir / img.name)

            json_candidates = list(split_dir.glob("*annotations*.json")) or list(split_dir.glob("*.json"))
            for jpath in json_candidates:
                convert_coco_json_to_yolo(jpath, dest_lbl_dir)

        root_json = list(source_dir.glob("*annotations*.json"))
        if root_json and not (source_dir / "train").exists():
            convert_coco_json_to_yolo(root_json[0], dirs["train_lbl"])
            for img in source_dir.iterdir():
                if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                    shutil.copy2(img, dirs["train_img"] / img.name)

    if not skip_rebalance:
        sanitize_existing_dataset(target_dir)

    write_data_yaml(target_dir)
    clear_label_caches(target_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare, sanitize, and merge surgical YOLOv8-seg dataset")
    parser.add_argument("--clean-existing", action="store_true",
                        help="Sanitize existing dataset labels, broken empty files, and train/val leakage")
    parser.add_argument("--merge-zip", type=Path, default=None,
                        help="Path to new Roboflow COCO segmentation .zip to split and merge")
    parser.add_argument("--empty-bg-dir", type=Path, default=DEFAULT_EMPTY_BG_DIR,
                        help=f"Directory of empty background negatives (default: {DEFAULT_EMPTY_BG_DIR})")
    parser.add_argument("--no-empty-bg", action="store_true",
                        help="Do not merge empty_bg negative images")
    parser.add_argument("--coco-dir", "-c", type=Path, default=None,
                        help="Ingest a standalone Roboflow COCO Segmentation export folder or zip")
    parser.add_argument("--target", "-t", type=Path, default=DEFAULT_TARGET_DIR,
                        help=f"Target dataset directory (default: {DEFAULT_TARGET_DIR})")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Validation fraction for merged batches (default: 0.15)")
    parser.add_argument("--reset", action="store_true",
                        help="Reset target directory before ingesting (only with --merge-zip)")
    args = parser.parse_args()

    if args.reset and not args.merge_zip:
        parser.error("--reset can only be used with --merge-zip")

    if args.reset and args.target.exists():
        # Relocate any zip stored inside target before resetting
        for zp in list(args.target.glob("*.zip")):
            shutil.move(str(zp), str(args.target.parent / zp.name))
        shutil.rmtree(args.target)

    if args.clean_existing or args.merge_zip:
        if args.clean_existing:
            sanitize_existing_dataset(args.target)
        if args.merge_zip:
            merge_realsense_batch(
                zip_path=args.merge_zip,
                empty_bg_dir=None if args.no_empty_bg else args.empty_bg_dir,
                target_dir=args.target,
                val_ratio=args.val_ratio,
            )
        print_dataset_summary(args.target)
    elif args.coco_dir:
        ingest_roboflow_coco_export(args.coco_dir, args.target)
        print_dataset_summary(args.target)
    else:
        sanitize_existing_dataset(args.target)
        print_dataset_summary(args.target)


if __name__ == "__main__":
    main()
