#!/usr/bin/env python3
"""
Portable YOLO Instance Segmentation Training Script for Surgical Instruments.

Fine-tunes YOLOv8n-seg (or YOLO11n-seg) on the unified surgical instrument dataset
with GPU-safe batch defaults, cache invalidation, and per-class box/mask guardrails.
Exports the best checkpoint directly to:
src/vision/models/surgical_tools_seg.pt
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import Optional

try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [SurgicalTrain] %(message)s",
)
logger = logging.getLogger("train")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_DATA_YAML = REPO_ROOT / "data" / "vision" / "surgical_dataset" / "data.yaml"
OUTPUT_MODELS_DIR = REPO_ROOT / "src" / "vision" / "models"
FINAL_CHECKPOINT_NAME = "surgical_tools_seg.pt"
DEFAULT_RUNS_PROJECT = Path("/tmp/ur_arm_yolo_runs")


def clear_dataset_caches(data_yaml: Path) -> None:
    """Removes stale YOLO label caches so label deduplication/edits take effect immediately."""
    dataset_root = data_yaml.parent
    for cache_file in (dataset_root / "labels").glob("*.cache"):
        cache_file.unlink()
        logger.info("Cleared stale label cache: %s", cache_file)


def log_per_class_metrics(val_results, split_label: str) -> float:
    """Logs per-class Box and Mask P/R/mAP@50 and returns the minimum Mask mAP@50."""
    names = getattr(val_results, "names", {})
    box = getattr(val_results, "box", None)
    seg = getattr(val_results, "seg", None)
    if box is None or seg is None:
        return 0.0

    logger.info("-----------------------------------------------------------------")
    logger.info(" PER-CLASS VALIDATION [%s]", split_label)
    logger.info("-----------------------------------------------------------------")
    logger.info("  %-12s | %7s %7s %8s | %8s", "Class", "Box P", "Box R", "Box mAP50", "Mask mAP50")
    min_mask_map50 = 1.0
    for idx, cls_name in sorted(names.items()):
        bp = float(box.p[idx]) if idx < len(box.p) else 0.0
        br = float(box.r[idx]) if idx < len(box.r) else 0.0
        bm = float(box.ap50[idx]) if idx < len(box.ap50) else 0.0
        mm = float(seg.ap50[idx]) if idx < len(seg.ap50) else 0.0
        min_mask_map50 = min(min_mask_map50, mm)
        logger.info("  %-12s | %7.3f %7.3f %8.3f  | %8.3f", cls_name, bp, br, bm, mm)
    logger.info("  %-12s | Box mAP@50: %.3f | Mask mAP@50: %.3f (mAP50-95: %.3f)",
                "OVERALL", float(box.map50), float(seg.map50), float(seg.map))
    logger.info("-----------------------------------------------------------------")
    return min_mask_map50


def train_surgical_model(
    data_yaml: Path,
    base_model: str = "yolov8n-seg.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 8,
    workers: int = 4,
    patience: int = 25,
    device: Optional[str] = None,
    project_dir: Path = DEFAULT_RUNS_PROJECT,
    val_extra_yaml: Optional[Path] = None,
    export_onnx: bool = False,
) -> Path:
    """
    Runs transfer learning on the surgical dataset and copies best weights to src/vision/models/.
    """
    if not HAS_ULTRALYTICS:
        raise ImportError(
            "The 'ultralytics' package is required for training. "
            "Install it via: pip install ultralytics"
        )

    data_yaml = Path(data_yaml).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {data_yaml}")

    clear_dataset_caches(data_yaml)

    resolved_base = Path(base_model)
    if not resolved_base.exists():
        candidate = OUTPUT_MODELS_DIR / base_model
        if candidate.exists():
            resolved_base = candidate

    logger.info("Initializing YOLO training from base: %s", resolved_base)
    logger.info("Dataset YAML: %s", data_yaml)
    logger.info(
        "Parameters: epochs=%d, imgsz=%d, batch=%d, workers=%d, device=%s, project=%s",
        epochs, imgsz, batch, workers, device or "auto", project_dir,
    )

    model = YOLO(str(resolved_base))

    # Train with domain-specific augmentations for surgical trays
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device if device else None,
        project=str(project_dir),
        name="surgical_tools_train",
        exist_ok=True,
        # Surgical tray augmentations
        degrees=180.0,       # Full 360-deg rotation invariance on flat trays
        fliplr=0.5,          # Mirror tools left-right
        flipud=0.5,          # Mirror tools up-down
        scale=0.6,           # Bridge close-up and tray-distance scales
        hsv_h=0.015,         # Mild hue shift
        hsv_s=0.4,           # Saturation jitter (drape color variations)
        hsv_v=0.4,           # Brightness jitter (specular glare)
        mosaic=1.0,          # Synthesize multi-tool tray clutter
        mixup=0.1,           # Mild mixup for partially occluded tools
        copy_paste=0.1,      # Synthesize overlapping tools on tray
        # Optimizer & Early Stopping
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        patience=patience,
        save=True,
        verbose=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Training finished but no model weights found in {save_dir / 'weights'}")

    # Validate the best checkpoint before deploying
    best_model = YOLO(str(best_pt))
    logger.info("Evaluating best checkpoint on primary validation split...")
    val_results = best_model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device if device else None,
        project=str(project_dir),
        name="val_primary",
        exist_ok=True,
        verbose=False,
    )
    min_mask_ap50 = log_per_class_metrics(val_results, "Primary Val")

    if val_extra_yaml is not None:
        val_extra_path = Path(val_extra_yaml).resolve()
        if val_extra_path.exists():
            logger.info("Evaluating best checkpoint on extra validation split: %s", val_extra_path)
            extra_results = best_model.val(
                data=str(val_extra_path),
                imgsz=imgsz,
                batch=batch,
                device=device if device else None,
                project=str(project_dir),
                name="val_extra",
                exist_ok=True,
                verbose=False,
            )
            extra_min = log_per_class_metrics(extra_results, val_extra_path.stem)
            min_mask_ap50 = min(min_mask_ap50, extra_min)

    if min_mask_ap50 < 0.50:
        logger.warning(
            "GUARDRAIL WARNING: At least one class has Mask mAP@50 = %.3f (< 0.50). "
            "Inspect predictions in %s before relying on this checkpoint.",
            min_mask_ap50, project_dir,
        )

    OUTPUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_checkpoint = OUTPUT_MODELS_DIR / FINAL_CHECKPOINT_NAME
    shutil.copy2(best_pt, target_checkpoint)
    logger.info("Successfully deployed best checkpoint to: %s", target_checkpoint)

    if export_onnx:
        logger.info("Exporting model to ONNX format...")
        onnx_path = best_model.export(format="onnx", imgsz=imgsz, half=False)
        shutil.copy2(onnx_path, OUTPUT_MODELS_DIR / "surgical_tools_seg.onnx")
        logger.info("Saved ONNX checkpoint to: %s", OUTPUT_MODELS_DIR / "surgical_tools_seg.onnx")

    return target_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train specialized YOLO surgical instrument model")
    parser.add_argument("--data", "-d", type=Path, default=DEFAULT_DATA_YAML,
                        help=f"Path to dataset data.yaml (default: {DEFAULT_DATA_YAML})")
    parser.add_argument("--val-extra", type=Path, default=None,
                        help="Optional secondary validation YAML (e.g. data_realsense_val.yaml)")
    parser.add_argument("--model", "-m", type=str, default="yolov8n-seg.pt",
                        help="Base pre-trained weights (default: yolov8n-seg.pt)")
    parser.add_argument("--epochs", "-e", type=int, default=100,
                        help="Number of training epochs (default: 100)")
    parser.add_argument("--batch", "-b", type=int, default=8,
                        help="Batch size (default: 8, GPU-safe for 4GB VRAM)")
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader worker threads (default: 4)")
    parser.add_argument("--patience", type=int, default=25,
                        help="Early stopping patience epochs (default: 25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image resolution (default: 640)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to train on, e.g. '0', 'cpu' (default: auto)")
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS_PROJECT,
                        help=f"YOLO run output folder (default: {DEFAULT_RUNS_PROJECT})")
    parser.add_argument("--onnx", action="store_true",
                        help="Export to ONNX after training")
    args = parser.parse_args()

    train_surgical_model(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        device=args.device,
        project_dir=args.project,
        val_extra_yaml=args.val_extra,
        export_onnx=args.onnx,
    )


if __name__ == "__main__":
    main()
