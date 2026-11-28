# Portable Surgical Vision Training Pipeline

This folder (`src/vision/training/`) contains the self-contained capture, dataset preparation, and training utilities for the **Surgical Instrument Instance Segmentation Model**.

Once model training is complete and the final weights are stored in `src/vision/models/surgical_tools_seg.pt`, **this entire directory can be safely archived or deleted** without breaking any runtime robot, vision, or grasp estimation functionality.

---

## Folder Contents

* **`capture_dataset.py`**: Interactive `640x480` RealSense dataset capture tool using locked manual exposure (`66000` μs) and gain (`32`) with category quotas, duplicate-frame detection, and undo support.
* **`convert_heic.py`**: Batch converts iPhone HEIC photos into normalized JPEGs with EXIF orientation correction.
* **`prepare_dataset.py`**: Sanitizes existing YOLO-seg labels (polygon IoU deduplication, train/val base-ID de-leaking), merges Roboflow COCO segmentation `.zip` exports and `empty_bg` negatives into `data/vision/surgical_dataset/`, and generates `data_realsense_val.yaml`.
* **`train.py`**: Fine-tunes YOLOv8n-seg on `data/vision/surgical_dataset/data.yaml` with tray-specific augmentations, GPU-safe batching (`batch=8`), cache clearing, and per-class box/mask mAP@50 guardrails before deploying to `src/vision/models/surgical_tools_seg.pt`.

---

## Workflow Guide

### Step 1: Capture & Label RealSense Tray Images
```bash
/home/emberfox205/miniconda3/envs/ur_arm/bin/python src/vision/training/capture_dataset.py
```
Upload the tool categories to Roboflow (`Polygons` mode, classes `scalpel`, `scissors`, `forceps`, `tweezers`) and export 1× raw **COCO Segmentation** `.zip` into `data/vision/`.

### Step 2: Clean & Merge Dataset
```bash
/home/emberfox205/miniconda3/envs/ur_arm/bin/python src/vision/training/prepare_dataset.py \
    --clean-existing \
    --merge-zip data/vision/Surgical_Tools.coco-segmentation.zip
```

### Step 3: Run Model Training & Per-Class Validation
```bash
/home/emberfox205/miniconda3/envs/ur_arm/bin/python src/vision/training/train.py \
    --data data/vision/surgical_dataset/data.yaml \
    --val-extra data/vision/surgical_dataset/data_realsense_val.yaml \
    --epochs 100 \
    --batch 8
```

The script automatically:
1. Clears stale `*.cache` files and fine-tunes from `src/vision/models/yolov8n-seg.pt`.
2. Logs per-class `Box` and `Mask mAP@50` on both `data.yaml` and `data_realsense_val.yaml`.
3. Copies the validated `best.pt` checkpoint to `src/vision/models/surgical_tools_seg.pt`.
