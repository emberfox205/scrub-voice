#!/usr/bin/env python3
"""
Interactive RealSense Dataset Capture Tool for Surgical Instrument Segmentation.

Captures clean, unannotated 640x480 BGR frames using the exact RealSense manual
exposure/gain profile of the runtime vision pipeline (src/vision/realsense_stream.py),
with a live category checklist, gripper blindspot preview guide, duplicate-frame
warning, and undo support.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Dynamic path resolution according to AGENTS.md Rule 4
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vision.detector import load_exclusion_polygon
from src.vision.realsense_stream import DEFAULT_EXPOSURE_US, DEFAULT_GAIN, RealSenseStream

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [Capture] %(message)s",
)
logger = logging.getLogger("capture_dataset")

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "vision" / "realsense_capture"


@dataclass(frozen=True)
class CaptureCategory:
    """Dataset capture bucket with target quota and operator prompt."""

    key: str
    name: str
    target_count: int
    hint: str
    is_empty_bg: bool = False


DEFAULT_CATEGORIES: List[CaptureCategory] = [
    CaptureCategory("1", "scalpel", 20, "Solo green capped scalpel (vary tray pos/angle)"),
    CaptureCategory("2", "scissors", 20, "Solo surgical scissors (closed & slightly open)"),
    CaptureCategory("3", "forceps", 20, "Solo hemostat / clamp / needle holder"),
    CaptureCategory("4", "tweezers", 15, "Solo thumb forceps / tweezers"),
    CaptureCategory("5", "combo_pairs", 15, "Scissors + forceps side-by-side on drape"),
    CaptureCategory("6", "combo_clutter", 20, "2-4 mixed tools on drape (near & away from edges)"),
    CaptureCategory("7", "empty_bg", 20, "Empty drape + white desk borders + gripper poses", is_empty_bg=True),
]


def count_existing_images(output_dir: Path, categories: List[CaptureCategory]) -> Dict[str, int]:
    """Counts existing captured JPEGs per category so sessions can resume seamlessly."""
    counts: Dict[str, int] = {}
    for cat in categories:
        cat_dir = output_dir / cat.name
        if cat_dir.exists():
            counts[cat.name] = len(list(cat_dir.glob("*.jpg")))
        else:
            counts[cat.name] = 0
    return counts


def compute_frame_mad(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Computes mean absolute pixel difference [0-255] between two frames."""
    if frame_a.shape != frame_b.shape:
        return 255.0
    small_a = cv2.resize(frame_a, (160, 120), interpolation=cv2.INTER_AREA)
    small_b = cv2.resize(frame_b, (160, 120), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(small_a, small_b)))


def save_captured_frame(
    frame_bgr: np.ndarray,
    output_dir: Path,
    category: CaptureCategory,
    seq_idx: int,
    quality: int = 95,
    write_empty_label: bool = True,
) -> Path:
    """Saves the raw BGR frame (no HUD overlays) to disk and optional empty .txt for negatives."""
    cat_dir = output_dir / category.name
    cat_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    idx = seq_idx
    out_path = cat_dir / f"{category.name}_{ts}_{idx:04d}.jpg"
    while out_path.exists():
        idx += 1
        out_path = cat_dir / f"{category.name}_{ts}_{idx:04d}.jpg"
    ok = cv2.imwrite(str(out_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"Failed to write image to {out_path}")

    if category.is_empty_bg and write_empty_label:
        (cat_dir / f"{out_path.stem}.txt").write_text("", encoding="utf-8")

    return out_path


def render_preview(
    frame_bgr: np.ndarray,
    categories: List[CaptureCategory],
    active_idx: int,
    counts: Dict[str, int],
    fps: float,
    exclusion_polygon: Optional[List[Tuple[float, float]]],
    show_mask_guide: bool,
    status_msg: str,
    warn_similar: bool,
) -> np.ndarray:
    """Draws non-destructive capture HUD and checklist onto a copy of the live frame."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Optional gripper blindspot guide (preview only, never saved to disk)
    if show_mask_guide and exclusion_polygon:
        poly_px = np.array([[int(x * w), int(y * h)] for x, y in exclusion_polygon], dtype=np.int32)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [poly_px], (20, 20, 40))
        cv2.addWeighted(overlay, 0.30, vis, 0.70, 0, vis)
        cv2.polylines(vis, [poly_px], True, (0, 0, 220), 1, cv2.LINE_AA)
        cv2.putText(
            vis, "Gripper Blindspot (Guide)", (int(w * 0.56), int(h * 0.96)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 120, 255), 1, cv2.LINE_AA,
        )

    # Top-left HUD panel
    active_cat = categories[active_idx]
    cur_cnt = counts[active_cat.name]
    total_cnt = sum(counts.values())
    total_target = sum(c.target_count for c in categories)

    panel_w = min(w, 430)
    panel_h = 84 + len(categories) * 18
    hud_overlay = vis.copy()
    cv2.rectangle(hud_overlay, (0, 0), (panel_w, panel_h), (18, 18, 18), -1)
    cv2.addWeighted(hud_overlay, 0.72, vis, 0.28, 0, vis)

    cv2.putText(
        vis, f"CAPTURE [{w}x{h}] | FPS: {fps:.1f} | Total: {total_cnt}/{total_target}",
        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 200), 1, cv2.LINE_AA,
    )
    cv2.putText(
        vis, f"Active [{active_cat.key}]: {active_cat.name.upper()} ({cur_cnt}/{active_cat.target_count})",
        (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        vis, active_cat.hint,
        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 255), 1, cv2.LINE_AA,
    )

    y_row = 82
    for idx, cat in enumerate(categories):
        cnt = counts[cat.name]
        done = cnt >= cat.target_count
        if idx == active_idx:
            color = (0, 255, 255)
            prefix = ">"
        elif done:
            color = (100, 230, 100)
            prefix = "*"
        else:
            color = (190, 190, 190)
            prefix = " "
        cv2.putText(
            vis, f"{prefix} [{cat.key}] {cat.name:<14} {cnt:>2}/{cat.target_count:<2}",
            (10, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA,
        )
        y_row += 18

    # Controls footer
    cv2.rectangle(vis, (0, h - 24), (w, h), (18, 18, 18), -1)
    cv2.putText(
        vis, "SPACE/s: Snap | 1-7: Class | n: Next | z: Undo | m: Guide | q: Quit",
        (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1, cv2.LINE_AA,
    )

    # Duplicate / status banner
    if warn_similar:
        cv2.putText(
            vis, "WARN: Frame almost identical to last shot - move tools!",
            (10, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 180, 255), 2, cv2.LINE_AA,
        )
    elif status_msg:
        cv2.putText(
            vis, status_msg,
            (10, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 120), 1, cv2.LINE_AA,
        )

    return vis


def run_capture_session(
    source: str = "realsense",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    width: int = 640,
    height: int = 480,
    fps: int = 15,
    exposure: int = DEFAULT_EXPOSURE_US,
    gain: int = DEFAULT_GAIN,
    include_tweezers: bool = True,
    min_diff_warn: float = 4.0,
    headless: bool = False,
) -> Dict[str, int]:
    """Runs the interactive RealSense dataset capture loop."""
    categories = [c for c in DEFAULT_CATEGORIES if include_tweezers or c.name != "tweezers"]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = count_existing_images(output_dir, categories)
    active_idx = next((i for i, c in enumerate(categories) if counts[c.name] < c.target_count), 0)
    exclusion_polygon = load_exclusion_polygon()

    stream = RealSenseStream(
        source=source,
        width=width,
        height=height,
        fps=fps,
        exposure=exposure,
        gain=gain,
        enable_depth=False,
    )
    backend = stream.start()
    logger.info("Capture stream active: backend=%s (%dx%d), output=%s", backend, stream.width, stream.height, output_dir)

    if backend == "sim" and hasattr(stream, "_sim") and stream._sim is not None:
        stream._sim.moveJ(stream._sim.tray_pose, duration=0.4)
        stream._sim.close_gripper(force_n=20.0, duration=0.2)

    saved_history: List[Tuple[str, Path]] = []
    last_saved_frame: Optional[np.ndarray] = None
    last_saved_cat: Optional[str] = None
    show_mask_guide = True
    status_msg = ""
    status_until = 0.0
    measured_fps = 0.0
    win_name = "RealSense Dataset Capture"

    def snap_current(frame_bgr: np.ndarray) -> None:
        nonlocal last_saved_frame, last_saved_cat, status_msg, status_until
        cat = categories[active_idx]
        seq = counts[cat.name] + 1
        saved_path = save_captured_frame(frame_bgr, output_dir, cat, seq)
        counts[cat.name] += 1
        saved_history.append((cat.name, saved_path))
        last_saved_frame = frame_bgr.copy()
        last_saved_cat = cat.name
        status_msg = f"Saved {saved_path.name} ({counts[cat.name]}/{cat.target_count})"
        status_until = time.time() + 2.0
        logger.info("[%s %d/%d] Saved %s", cat.name, counts[cat.name], cat.target_count, saved_path)

    def undo_last() -> None:
        nonlocal status_msg, status_until
        if not saved_history:
            status_msg = "Nothing to undo."
            status_until = time.time() + 1.5
            return
        cat_name, path = saved_history.pop()
        if path.exists():
            path.unlink()
        txt_path = path.with_suffix(".txt")
        if txt_path.exists():
            txt_path.unlink()
        counts[cat_name] = max(0, counts[cat_name] - 1)
        status_msg = f"Deleted {path.name}"
        status_until = time.time() + 2.0
        logger.info("Undid capture: removed %s", path.name)

    def next_incomplete_idx() -> int:
        offset = next(
            (i for i in range(1, len(categories) + 1)
             if counts[categories[(active_idx + i) % len(categories)].name]
             < categories[(active_idx + i) % len(categories)].target_count),
            None,
        )
        return (active_idx + offset) % len(categories) if offset is not None else (active_idx + 1) % len(categories)

    def run_headless_loop() -> None:
        nonlocal active_idx
        print("\nHeadless capture mode. Commands: [Enter]=snap, [1-7]=class, [n]=next, [z]=undo, [q]=quit")
        while True:
            cat = categories[active_idx]
            try:
                cmd = input(f"[{cat.key}:{cat.name} {counts[cat.name]}/{cat.target_count}] > ").strip().lower()
            except EOFError:
                break
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("", "s", " "):
                frame, _, _ = stream.get_frame()
                snap_current(frame)
            elif cmd == "n":
                active_idx = next_incomplete_idx()
            elif cmd == "z":
                undo_last()
            elif any(c.key == cmd for c in categories):
                active_idx = next(i for i, c in enumerate(categories) if c.key == cmd)

    try:
        if headless:
            run_headless_loop()
        else:
            while True:
                t0 = time.perf_counter()
                frame, _, _ = stream.get_frame()
                dt = max(time.perf_counter() - t0, 1e-4)
                cur_fps = 1.0 / dt
                measured_fps = 0.9 * measured_fps + 0.1 * cur_fps if measured_fps > 0 else cur_fps

                cur_cat = categories[active_idx]
                warn_similar = (
                    last_saved_frame is not None
                    and last_saved_cat == cur_cat.name
                    and compute_frame_mad(frame, last_saved_frame) < min_diff_warn
                )
                active_status = status_msg if time.time() < status_until else ""
                preview = render_preview(
                    frame,
                    categories=categories,
                    active_idx=active_idx,
                    counts=counts,
                    fps=measured_fps,
                    exclusion_polygon=exclusion_polygon,
                    show_mask_guide=show_mask_guide,
                    status_msg=active_status,
                    warn_similar=warn_similar,
                )

                try:
                    cv2.imshow(win_name, preview)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    logger.warning("OpenCV GUI unavailable (%s). Switching to headless mode.", exc)
                    headless = True
                    run_headless_loop()
                    break

                if key in (27, ord("q"), ord("Q")):
                    break
                elif key in (ord(" "), ord("s"), ord("S")):
                    snap_current(frame)
                elif key in (ord("m"), ord("M")):
                    show_mask_guide = not show_mask_guide
                elif key in (ord("n"), ord("N"), 9):  # 'n' or Tab
                    active_idx = next_incomplete_idx()
                elif key in (ord("z"), ord("Z"), ord("d"), ord("D"), 8):  # z/d/Backspace
                    undo_last()
                elif key != 255:
                    ch = chr(key)
                    for i, c in enumerate(categories):
                        if c.key == ch:
                            active_idx = i
                            break

                try:
                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    break

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        stream.stop()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    print("\n" + "=" * 54)
    print(f" CAPTURE SUMMARY ({output_dir})")
    print("=" * 54)
    for c in categories:
        print(f"  [{c.key}] {c.name:<14}: {counts[c.name]:>3} / {c.target_count:<3}")
    print("=" * 54)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive RealSense surgical tool dataset capture")
    parser.add_argument("--source", type=str, default="realsense",
                        help="Camera source: 'realsense' (default), 'auto', 'sim', or image path")
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--width", type=int, default=640, help="Frame width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height (default: 480)")
    parser.add_argument("--fps", type=int, default=15, help="Camera framerate (default: 15)")
    parser.add_argument("--exposure", type=int, default=DEFAULT_EXPOSURE_US,
                        help=f"Manual exposure in microseconds (default: {DEFAULT_EXPOSURE_US})")
    parser.add_argument("--gain", type=int, default=DEFAULT_GAIN,
                        help=f"Manual sensor gain (default: {DEFAULT_GAIN})")
    parser.add_argument("--no-tweezers", action="store_true",
                        help="Exclude the tweezers category from the capture checklist")
    parser.add_argument("--headless", action="store_true",
                        help="Run in terminal prompt mode without OpenCV GUI window")
    args = parser.parse_args()

    run_capture_session(
        source=args.source,
        output_dir=args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        exposure=args.exposure,
        gain=args.gain,
        include_tweezers=not args.no_tweezers,
        headless=args.headless,
    )


if __name__ == "__main__":
    main()
