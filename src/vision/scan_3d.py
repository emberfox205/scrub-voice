#!/usr/bin/env python3
"""
3D Object and Scene Scanner using Intel RealSense D415 / D400 Series.

Captures aligned RGB-D data, projects depth pixels to metric 3D point clouds (X, Y, Z, R, G, B),
applies depth range filtering and voxel downsampling, exports to standard .ply files,
and provides interactive 3D visualization.

Usage:
    # Quick single-shot 3D scan and save to PLY
    python -m src.vision.scan_3d --output scan.ply

    # 3D scan with interactive Open3D viewer (if desktop GUI display is active)
    python -m src.vision.scan_3d --output scan.ply --visualize

    # Scan with custom depth bounding (e.g. object between 0.4m and 1.2m)
    python -m src.vision.scan_3d --min-z 0.4 --max-z 1.2 --output scan.ply
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.vision.realsense_stream import CameraIntrinsics, RealSenseStream

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("vision.scan_3d")


def depth_to_pointcloud(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    min_z: float = 0.3,
    max_z: float = 1.8,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projects aligned 2D color and depth images into an unorganized 3D point cloud.

    Args:
        color_bgr: Color image in BGR format [H, W, 3].
        depth_m: Aligned depth map in meters [H, W] (float32).
        intrinsics: Camera pinhole intrinsics (fx, fy, cx, cy).
        min_z: Minimum depth cutoff in meters (default 0.3m).
        max_z: Maximum depth cutoff in meters (default 1.8m).
        stride: Pixel subsampling stride (1 = full resolution, 2 = half res).

    Returns:
        points: (N, 3) float32 array of [X, Y, Z] coordinates in camera frame (meters).
        colors: (N, 3) uint8 array of [R, G, B] values in range [0, 255].
    """
    h, w = depth_m.shape
    v_indices, u_indices = np.mgrid[0:h:stride, 0:w:stride]

    z = depth_m[::stride, ::stride]
    valid_mask = (z >= min_z) & (z <= max_z) & np.isfinite(z)

    if not np.any(valid_mask):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    u_valid = u_indices[valid_mask]
    v_valid = v_indices[valid_mask]
    z_valid = z[valid_mask]

    # Deproject pixels using camera pinhole geometry
    x_valid = (u_valid - intrinsics.cx) * z_valid / intrinsics.fx
    y_valid = (v_valid - intrinsics.cy) * z_valid / intrinsics.fy

    points = np.column_stack((x_valid, y_valid, z_valid)).astype(np.float32)

    # Convert BGR to RGB
    color_sub = color_bgr[::stride, ::stride]
    bgr_valid = color_sub[valid_mask]
    rgb_valid = bgr_valid[:, [2, 1, 0]].astype(np.uint8)

    return points, rgb_valid


def save_pointcloud_ply(
    filepath: Path | str,
    points: np.ndarray,
    colors: np.ndarray,
    binary: bool = True,
) -> None:
    """
    Saves 3D points and RGB colors to a standard Polygon File Format (.ply) file.
    Does not depend on external heavy libraries (works natively via numpy).

    Args:
        filepath: Destination file path.
        points: (N, 3) float32 array.
        colors: (N, 3) uint8 array.
        binary: If True, writes binary little-endian PLY (much faster & smaller).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    num_points = len(points)

    if binary:
        header = (
            f"ply\n"
            f"format binary_little_endian 1.0\n"
            f"element vertex {num_points}\n"
            f"property float x\n"
            f"property float y\n"
            f"property float z\n"
            f"property uchar red\n"
            f"property uchar green\n"
            f"property uchar blue\n"
            f"end_header\n"
        ).encode("utf-8")

        # Pack structured binary array for maximum I/O performance
        vertex_dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("r", "u1"), ("g", "u1"), ("b", "u1")
        ])
        structured_data = np.empty(num_points, dtype=vertex_dtype)
        structured_data["x"] = points[:, 0]
        structured_data["y"] = points[:, 1]
        structured_data["z"] = points[:, 2]
        structured_data["r"] = colors[:, 0]
        structured_data["g"] = colors[:, 1]
        structured_data["b"] = colors[:, 2]

        with open(filepath, "wb") as f:
            f.write(header)
            f.write(structured_data.tobytes())
    else:
        header = (
            f"ply\n"
            f"format ascii 1.0\n"
            f"element vertex {num_points}\n"
            f"property float x\n"
            f"property float y\n"
            f"property float z\n"
            f"property uchar red\n"
            f"property uchar green\n"
            f"property uchar blue\n"
            f"end_header\n"
        )
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(header)
            for (x, y, z), (r, g, b) in zip(points, colors):
                f.write(f"{x:.4f} {y:.4f} {z:.4f} {int(r)} {int(g)} {int(b)}\n")

    logger.info("Saved %d 3D points to %s (%.2f MB)", num_points, filepath, filepath.stat().st_size / (1024 * 1024))


def visualize_pointcloud_open3d(points: np.ndarray, colors: np.ndarray, window_name: str = "RealSense 3D Scan") -> None:
    """Displays the 3D point cloud in an interactive Open3D window if available."""
    try:
        import open3d as o3d
    except ImportError:
        logger.warning("Open3D is not installed. Skipping interactive 3D window.")
        return

    # Check if a display is available (avoid crash on headless machines)
    if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
        logger.info("No active DISPLAY detected (headless). Skipping Open3D GUI window.")
        return

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector((colors / 255.0).astype(np.float64))

    # Invert Y and Z axes to match standard graphics camera coordinate frame
    pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

    logger.info("Opening Open3D interactive viewer. Rotate with Left-Click, Pan with Shift+Left-Click, Zoom with Scroll.")
    o3d.visualization.draw_geometries([pcd], window_name=window_name, width=1024, height=768)


def scan_object(
    source: str = "auto",
    output_path: Optional[str | Path] = None,
    min_z: float = 0.3,
    max_z: float = 1.5,
    stride: int = 1,
    visualize: bool = False,
    warmup_frames: int = 10,
) -> Tuple[np.ndarray, np.ndarray, Path]:
    """
    Performs a 3D scan using the RealSense camera or simulation.

    Args:
        source: 'auto', 'realsense', 'sim', or image path.
        output_path: Path to save the resulting .ply point cloud.
        min_z: Minimum depth in meters (cutoff near noise / lens).
        max_z: Maximum depth in meters (cutoff background walls / floor).
        stride: Pixel skip step for downsampling (default 1 = every pixel).
        visualize: Whether to launch an interactive 3D visualizer.
        warmup_frames: Frames to discard for auto-exposure stabilization.

    Returns:
        Tuple of (points, colors, saved_filepath).
    """
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent.parent / "data" / "vision" / "scan_3d.ply"
    else:
        output_path = Path(output_path).resolve()

    logger.info("Initializing RealSense stream (source='%s', min_z=%.2fm, max_z=%.2fm)...", source, min_z, max_z)
    stream = RealSenseStream(source=source, enable_depth=True)
    stream.start()

    try:
        logger.info("Capturing snapshot after %d warmup frames...", warmup_frames)
        # Flush warmup frames for auto-exposure/laser projector to stabilize
        for _ in range(warmup_frames):
            color_img, depth_m, intrinsics = stream.get_frame()

        color_img, depth_m, intrinsics = stream.get_frame()

        if depth_m is None:
            # If still image or RGB-only source, generate a synthetic depth gradient for demonstration
            logger.warning("No depth stream available from source. Synthesizing depth map for demonstration.")
            h, w = color_img.shape[:2]
            depth_m = np.linspace(0.6, 1.2, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)

        # Compute 3D point cloud
        points, colors = depth_to_pointcloud(
            color_bgr=color_img,
            depth_m=depth_m,
            intrinsics=intrinsics,
            min_z=min_z,
            max_z=max_z,
            stride=stride,
        )

        logger.info("Extracted %d valid 3D points within [%.2f, %.2f]m.", len(points), min_z, max_z)

        if len(points) == 0:
            logger.warning("No 3D points found within the specified depth range [%.2fm, %.2fm]!", min_z, max_z)
        else:
            save_pointcloud_ply(output_path, points, colors, binary=True)

        if visualize and len(points) > 0:
            visualize_pointcloud_open3d(points, colors)

        return points, colors, output_path

    finally:
        stream.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Intel RealSense D415/D400 3D Object Scanner and Point Cloud Generator."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        help="Input source: 'auto' (detect camera or fallback), 'realsense', 'sim', or image path.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="scan_3d.ply",
        help="Path for output .ply point cloud file (default: scan_3d.ply).",
    )
    parser.add_argument(
        "--min-z",
        type=float,
        default=0.4,
        help="Minimum distance cutoff in meters (default: 0.4m, D415 minimum range is ~0.5m).",
    )
    parser.add_argument(
        "--max-z",
        type=float,
        default=1.5,
        help="Maximum distance cutoff in meters (default: 1.5m to isolate target object).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Subsampling stride (1 = full 640x480 resolution, 2 = half resolution).",
    )
    parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Open interactive 3D window with Open3D after capturing.",
    )

    args = parser.parse_args()
    scan_object(
        source=args.source,
        output_path=args.output,
        min_z=args.min_z,
        max_z=args.max_z,
        stride=args.stride,
        visualize=args.visualize,
    )


if __name__ == "__main__":
    main()
