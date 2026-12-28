#!/usr/bin/env python3
"""
UR10e Eye-in-Hand 6-DOF Camera Calibration (ArUco GridBoard / ChArUco).

Replaces the legacy 2-pose Touch-the-Dot script (which assumed 0° mount tilt and
forced t_tcp_cam[2] = 0) with multi-pose 6-DOF hand-eye calibration using
cv2.solvePnP + cv2.calibrateHandEye (Park-Martin).

Primary target (default):
    Taped lab 3x4 ArUco GridBoard (DICT_6X6_50, 60.0 mm markers, 6.0 mm gaps).

Usage:
    # 1. Run live calibration with the taped 3x4 lab ArUco GridBoard (default):
    python3 src/actuators/sim_ws/calibrate_offset.py --robot-ip 192.168.1.105

    # Optional: pass active PolyScope TCP [x y z rx ry rz] (m, rad) to also store
    # flange-anchored T_flange_cam (survives future fingertip swaps):
    python3 src/actuators/sim_ws/calibrate_offset.py --robot-ip 192.168.1.105 --tcp-offset 0 0 0.263 0 0 0

    # Alternative: use a printed ChArUco board instead:
    python3 src/actuators/sim_ws/calibrate_offset.py --generate-board hardware/charuco_5x7_30mm.pdf
    python3 src/actuators/sim_ws/calibrate_offset.py --board-type charuco --robot-ip 192.168.1.105
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

# Dynamic repo root resolution
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vision.realsense_stream import CameraIntrinsics, RealSenseStream

try:
    import rtde_receive
except ImportError:
    rtde_receive = None

OUTPUT_FILE = REPO_ROOT / "src" / "actuators" / "camera_extrinsics.json"
DEFAULT_BOARD_PDF = REPO_ROOT / "hardware" / "charuco_5x7_30mm.pdf"
CANDIDATE_IPS = [
    os.getenv("ROBOT_IP"),
    "192.168.1.105",
    "192.168.1.102",
    "127.0.0.1",
]


def resolve_robot_ip(specified_ip: Optional[str]) -> str:
    """Resolves the active UR10e RTDE IP address (explicit arg, env var, or port-30004 probe)."""
    if specified_ip:
        return specified_ip
    for ip in CANDIDATE_IPS:
        if not ip:
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex((ip, 30004)) == 0:
                    return ip
        except OSError:
            continue
    return "192.168.1.105"

# Primary calibration board: taped lab 3x4 ArUco GridBoard (DICT_6X6_50)
GRIDBOARD_MARKERS_X = 3
GRIDBOARD_MARKERS_Y = 4
GRIDBOARD_MARKER_MM = 60.0
GRIDBOARD_GAP_MM = 6.0
GRIDBOARD_DICT_ID = cv2.aruco.DICT_6X6_50
GRIDBOARD_DICT_NAME = "DICT_6X6_50"

# Optional ChArUco board geometry (single source of truth for PDF & detector)
# 5x7 squares @ 30 mm = 150x210 mm -> fits A4 (210x297) and US Letter (215.9x279.4)
CHARUCO_SQUARES_X = 5
CHARUCO_SQUARES_Y = 7
CHARUCO_SQUARE_MM = 30.0
CHARUCO_MARKER_MM = 22.0
CHARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
CHARUCO_DICT_NAME = "DICT_4X4_50"

# Calibration quality & capture thresholds
MIN_CORNERS_PER_VIEW = 6        # Minimum 2D-3D correspondences (corners) required for solvePnP
MIN_MARKERS_PER_VIEW = 3        # Minimum GridBoard markers (12 corners) for stable planar PnP
MIN_CALIB_POSES = 8             # Hard minimum pose count for 6-DOF hand-eye solve
RECOMMENDED_CALIB_POSES = 15    # Target pose count across varied heights, tilts, and Rz
MAX_REPROJ_ERR_PX = 3.0         # Reject individual views with bad PnP reprojection error

# Print-ready A4 PDF parameters
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
PDF_DPI = 300.0
MM_PER_INCH = 25.4


def build_gridboard(
    markers_x: int = GRIDBOARD_MARKERS_X,
    markers_y: int = GRIDBOARD_MARKERS_Y,
    marker_mm: float = GRIDBOARD_MARKER_MM,
    gap_mm: float = GRIDBOARD_GAP_MM,
    dict_id: int = GRIDBOARD_DICT_ID,
) -> Tuple[Any, Any]:
    """Builds the OpenCV ArUco GridBoard and sub-pixel ArucoDetector."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.GridBoard(
        (int(markers_x), int(markers_y)),
        float(marker_mm) / 1000.0,
        float(gap_mm) / 1000.0,
        aruco_dict,
    )
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    return board, detector


def build_charuco_board(
    squares_x: int = CHARUCO_SQUARES_X,
    squares_y: int = CHARUCO_SQUARES_Y,
    square_mm: float = CHARUCO_SQUARE_MM,
    marker_mm: float = CHARUCO_MARKER_MM,
    dict_id: int = CHARUCO_DICT_ID,
) -> Tuple[Any, Any]:
    """Builds the OpenCV ChArUco board and detector for the given physical dimensions."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_mm) / 1000.0,
        float(marker_mm) / 1000.0,
        aruco_dict,
    )
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def generate_charuco_pdf(
    output_path: Path = DEFAULT_BOARD_PDF,
    squares_x: int = CHARUCO_SQUARES_X,
    squares_y: int = CHARUCO_SQUARES_Y,
    square_mm: float = CHARUCO_SQUARE_MM,
    marker_mm: float = CHARUCO_MARKER_MM,
) -> Path:
    """
    Generates an exact-scale A4 PDF containing the ChArUco calibration board,
    printing instructions, and a 150 mm ruler bar to verify 100% print scaling.
    """
    from PIL import Image, ImageDraw, ImageFont

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    px_per_mm = PDF_DPI / MM_PER_INCH
    page_w = int(round(A4_WIDTH_MM * px_per_mm))
    page_h = int(round(A4_HEIGHT_MM * px_per_mm))

    board_w_mm = squares_x * square_mm
    board_h_mm = squares_y * square_mm
    board_w_px = int(round(board_w_mm * px_per_mm))
    board_h_px = int(round(board_h_mm * px_per_mm))

    if board_w_px >= page_w or board_h_px >= page_h:
        raise ValueError(
            f"Board ({board_w_mm:.1f}x{board_h_mm:.1f} mm) does not fit on A4 ({A4_WIDTH_MM}x{A4_HEIGHT_MM} mm)."
        )

    board, _ = build_charuco_board(squares_x, squares_y, square_mm, marker_mm)
    board_gray = board.generateImage((board_w_px, board_h_px), marginSize=0, borderBits=1)

    # Create white A4 page and paste board centered horizontally, slightly above vertical center
    page = Image.new("RGB", (page_w, page_h), color=(255, 255, 255))
    board_pil = Image.fromarray(board_gray).convert("RGB")
    ox = (page_w - board_w_px) // 2
    oy = int(round(24.0 * px_per_mm))
    page.paste(board_pil, (ox, oy))

    draw = ImageDraw.Draw(page)
    # Thin crop/alignment frame around board boundary (1 px light gray)
    draw.rectangle([ox - 1, oy - 1, ox + board_w_px, oy + board_h_px], outline=(180, 180, 180), width=1)

    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 38)
        font_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    # Header
    draw.text(
        (ox, int(round(10.0 * px_per_mm))),
        f"UR10e Hand-Eye Calibration — ChArUco {squares_x}x{squares_y} ({CHARUCO_DICT_NAME})",
        fill=(20, 20, 20),
        font=font_title,
    )

    # Footer instructions & exact-scale verification bar
    footer_y = oy + board_h_px + int(round(12.0 * px_per_mm))
    lines = [
        f"Square: {square_mm:.1f} mm  |  Marker: {marker_mm:.1f} mm  |  Total board: {board_w_mm:.1f} x {board_h_mm:.1f} mm",
        "PRINT AT 100% / ACTUAL SIZE (disable Fit-to-Page). Tape completely flat onto a rigid backing.",
        f"Verify with a ruler before calibrating: {squares_x} squares across = {board_w_mm:.1f} mm.",
    ]
    for i, line in enumerate(lines):
        draw.text((ox, footer_y + i * 42), line, fill=(30, 30, 30), font=font_body)

    # Verification ruler bar matching exact board width
    bar_y = footer_y + len(lines) * 42 + int(round(6.0 * px_per_mm))
    draw.line([(ox, bar_y), (ox + board_w_px, bar_y)], fill=(0, 0, 0), width=3)
    for sq_i in range(squares_x + 1):
        tx = ox + int(round(sq_i * square_mm * px_per_mm))
        tick_h = 22 if sq_i in (0, squares_x) else 12
        draw.line([(tx, bar_y - tick_h), (tx, bar_y + tick_h)], fill=(0, 0, 0), width=3)
    draw.text((ox, bar_y + 26), f"0 mm", fill=(0, 0, 0), font=font_body)
    draw.text((ox + board_w_px - 140, bar_y + 26), f"{board_w_mm:.0f} mm", fill=(0, 0, 0), font=font_body)

    page.save(str(output_path), "PDF", resolution=PDF_DPI)
    return output_path


def pose6_to_matrix(pose6: Sequence[float]) -> np.ndarray:
    """Converts UR [x, y, z, rx, ry, rz] (meters, axis-angle rad) to a 4x4 SE(3) matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R.from_rotvec(np.asarray(pose6[3:6], dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(pose6[:3], dtype=np.float64)
    return T


def detect_gridboard_pose(
    image_bgr: np.ndarray,
    board: Any,
    detector: Any,
    intrinsics: CameraIntrinsics,
    dist_coeffs: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """
    Detects ArUco GridBoard markers in image_bgr and solves target-to-camera pose via cv2.solvePnP.
    Returns dict with rvec, tvec, num_corners, num_markers, reproj_err_px, marker_corners, marker_ids,
    or None if detection/PnP fails.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    m_corners, m_ids, _ = detector.detectMarkers(gray)

    if m_corners is None or m_ids is None or len(m_ids) < MIN_MARKERS_PER_VIEW:
        return None

    obj_pts, img_pts = board.matchImagePoints(m_corners, m_ids)
    if obj_pts is None or img_pts is None or len(obj_pts) < MIN_CORNERS_PER_VIEW:
        return None

    camera_matrix = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros((5, 1), dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        camera_matrix,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist)
    reproj_err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2, axis=1))))

    return {
        "rvec": rvec.reshape(3).astype(np.float64),
        "tvec": tvec.reshape(3).astype(np.float64),
        "num_corners": int(len(obj_pts)),
        "num_markers": int(len(m_ids)),
        "reproj_err_px": reproj_err,
        "marker_corners": m_corners,
        "marker_ids": m_ids,
    }


def detect_charuco_pose(
    image_bgr: np.ndarray,
    board: Any,
    detector: Any,
    intrinsics: CameraIntrinsics,
    dist_coeffs: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """
    Detects ChArUco corners in image_bgr and solves target-to-camera pose via cv2.solvePnP.
    Returns dict with rvec, tvec, num_corners, reproj_err_px, charuco_corners, charuco_ids,
    or None if detection/PnP fails.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    c_corners, c_ids, m_corners, m_ids = detector.detectBoard(gray)

    if c_corners is None or c_ids is None or len(c_ids) < MIN_CORNERS_PER_VIEW:
        return None

    obj_pts, img_pts = board.matchImagePoints(c_corners, c_ids)
    if obj_pts is None or img_pts is None or len(obj_pts) < MIN_CORNERS_PER_VIEW:
        return None

    camera_matrix = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros((5, 1), dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        camera_matrix,
        dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist)
    reproj_err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2, axis=1))))

    return {
        "rvec": rvec.reshape(3).astype(np.float64),
        "tvec": tvec.reshape(3).astype(np.float64),
        "num_corners": int(len(c_ids)),
        "reproj_err_px": reproj_err,
        "charuco_corners": c_corners,
        "charuco_ids": c_ids,
        "marker_corners": m_corners,
        "marker_ids": m_ids,
    }


def _solve_park_martin_numpy(
    R_g2b: Sequence[np.ndarray],
    t_g2b: Sequence[np.ndarray],
    R_t2c: Sequence[np.ndarray],
    t_t2c: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure NumPy/SciPy Park-Martin (1994) AX = XB eye-in-hand solver.
    Used automatically when OpenCV's cv2.calibrateHandEye is unavailable in the active env.
    """
    n = len(R_g2b)
    M = np.zeros((3, 3), dtype=np.float64)
    pairs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for i in range(n):
        Ti_g = np.eye(4, dtype=np.float64)
        Ti_g[:3, :3] = R_g2b[i]
        Ti_g[:3, 3] = t_g2b[i].reshape(3)
        Ti_c = np.eye(4, dtype=np.float64)
        Ti_c[:3, :3] = R_t2c[i]
        Ti_c[:3, 3] = t_t2c[i].reshape(3)
        Ti_g_inv = np.linalg.inv(Ti_g)

        for j in range(i + 1, n):
            Tj_g = np.eye(4, dtype=np.float64)
            Tj_g[:3, :3] = R_g2b[j]
            Tj_g[:3, 3] = t_g2b[j].reshape(3)
            Tj_c = np.eye(4, dtype=np.float64)
            Tj_c[:3, :3] = R_t2c[j]
            Tj_c[:3, 3] = t_t2c[j].reshape(3)

            # Eye-in-hand relative motions: A X = X B
            A = Ti_g_inv @ Tj_g
            B = Ti_c @ np.linalg.inv(Tj_c)

            alpha = R.from_matrix(A[:3, :3]).as_rotvec()
            beta = R.from_matrix(B[:3, :3]).as_rotvec()
            # Skip near-pure-translation pairs (< 2 deg rotation) for numerical stability
            if np.linalg.norm(alpha) < math.radians(2.0) or np.linalg.norm(beta) < math.radians(2.0):
                continue

            M += np.outer(beta, alpha)
            pairs.append((A[:3, :3], A[:3, 3], B[:3, :3], B[:3, 3]))

    if len(pairs) < 2:
        raise ValueError("Insufficient rotational variety between captured poses (need varied wrist tilts/rotations).")

    # Closed-form optimal rotation R_X minimizing sum ||alpha_k - R_X beta_k||^2
    U, _, Vt = np.linalg.svd(M)
    det_sign = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R_tcp_cam = Vt.T @ np.diag([1.0, 1.0, det_sign]) @ U.T

    # Linear least-squares translation: (R_A - I) t_X = R_X t_B - t_A
    C_rows = []
    d_rows = []
    I3 = np.eye(3, dtype=np.float64)
    for R_A, t_A, _, t_B in pairs:
        C_rows.append(R_A - I3)
        d_rows.append(R_tcp_cam @ t_B - t_A)

    C = np.vstack(C_rows)
    d = np.concatenate(d_rows)
    t_tcp_cam, _, _, _ = np.linalg.lstsq(C, d, rcond=None)
    return R_tcp_cam, t_tcp_cam.reshape(3)


def solve_hand_eye_charuco(
    tcp_poses_base: Sequence[Sequence[float]],
    rvecs_target2cam: Sequence[np.ndarray],
    tvecs_target2cam: Sequence[np.ndarray],
    method: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Solves eye-in-hand 6-DOF transform T_tcp_cam from N >= MIN_CALIB_POSES robot/board
    observations and evaluates stationary-board consistency residuals across all views.
    Uses cv2.calibrateHandEye when available, otherwise falls back to pure NumPy/SciPy
    Park-Martin (1994) AX = XB solver.
    """
    n = len(tcp_poses_base)
    if n < MIN_CALIB_POSES:
        raise ValueError(f"Need at least {MIN_CALIB_POSES} valid poses for 6-DOF calibration, got {n}.")

    R_g2b: List[np.ndarray] = []
    t_g2b: List[np.ndarray] = []
    R_t2c: List[np.ndarray] = []
    t_t2c: List[np.ndarray] = []

    for pose6, rvec, tvec in zip(tcp_poses_base, rvecs_target2cam, tvecs_target2cam):
        T_b_g = pose6_to_matrix(pose6)
        R_g2b.append(T_b_g[:3, :3])
        t_g2b.append(T_b_g[:3, 3].reshape(3, 1))
        R_c_t, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        R_t2c.append(R_c_t)
        t_t2c.append(np.asarray(tvec, dtype=np.float64).reshape(3, 1))

    if hasattr(cv2, "calibrateHandEye"):
        cv_method = getattr(cv2, "CALIB_HAND_EYE_PARK", 1) if method is None else method
        R_tcp_cam, t_tcp_cam = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=cv_method)
        t_tcp_cam = t_tcp_cam.reshape(3)
    else:
        R_tcp_cam, t_tcp_cam = _solve_park_martin_numpy(R_g2b, t_g2b, R_t2c, t_t2c)

    T_tcp_cam = np.eye(4, dtype=np.float64)
    T_tcp_cam[:3, :3] = R_tcp_cam
    T_tcp_cam[:3, 3] = t_tcp_cam

    # Evaluate physical consistency: board pose in base should be constant across all captures
    board_ts = []
    board_Rs = []
    for Rg, tg, Rt, tt in zip(R_g2b, t_g2b, R_t2c, t_t2c):
        T_b_g = np.eye(4)
        T_b_g[:3, :3] = Rg
        T_b_g[:3, 3] = tg.reshape(3)
        T_c_t = np.eye(4)
        T_c_t[:3, :3] = Rt
        T_c_t[:3, 3] = tt.reshape(3)
        T_b_t = T_b_g @ T_tcp_cam @ T_c_t
        board_ts.append(T_b_t[:3, 3])
        board_Rs.append(T_b_t[:3, :3])

    board_ts_arr = np.asarray(board_ts, dtype=np.float64)
    mean_t = board_ts_arr.mean(axis=0)
    trans_errs_mm = np.linalg.norm(board_ts_arr - mean_t, axis=1) * 1000.0
    rms_trans_mm = float(np.sqrt(np.mean(trans_errs_mm ** 2)))
    max_trans_mm = float(np.max(trans_errs_mm))

    mean_R = R.from_matrix(board_Rs).mean().as_matrix()
    rot_errs_deg = [
        float(np.degrees(R.from_matrix(mean_R.T @ Ri).magnitude()))
        for Ri in board_Rs
    ]
    rms_rot_deg = float(np.sqrt(np.mean(np.square(rot_errs_deg))))

    # Camera optical axis tilt relative to TCP +Z
    cam_z_in_tcp = R_tcp_cam[:, 2]
    optical_tilt_deg = float(np.degrees(np.arccos(np.clip(cam_z_in_tcp[2], -1.0, 1.0))))

    return {
        "T_tcp_cam": T_tcp_cam,
        "R_tcp_cam": R_tcp_cam,
        "t_tcp_cam": t_tcp_cam,
        "rotvec_tcp_cam": R.from_matrix(R_tcp_cam).as_rotvec(),
        "rms_board_trans_mm": rms_trans_mm,
        "max_board_trans_mm": max_trans_mm,
        "rms_board_rot_deg": rms_rot_deg,
        "optical_tilt_deg": optical_tilt_deg,
        "num_poses": n,
    }


def build_extrinsics_payload(
    solve_result: Dict[str, Any],
    existing_data: Optional[Dict[str, Any]] = None,
    active_tcp_in_flange: Optional[Sequence[float]] = None,
    board_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds the canonical camera_extrinsics.json dictionary preserving exclusion polygon & notes."""
    existing = existing_data or {}
    T_tc = solve_result["T_tcp_cam"]
    R_tc = solve_result["R_tcp_cam"]
    t_tc = solve_result["t_tcp_cam"]
    rotvec_tc = solve_result["rotvec_tcp_cam"]

    notes = dict(existing.get("notes", {}))
    board_type = (board_meta or {}).get("board_type", "gridboard")
    notes.update(
        {
            "calibration_method": f"{board_type}_6dof_park",
            "optical_tilt_deg": round(float(solve_result["optical_tilt_deg"]), 2),
            "rms_board_translation_err_mm": round(float(solve_result["rms_board_trans_mm"]), 3),
            "max_board_translation_err_mm": round(float(solve_result["max_board_trans_mm"]), 3),
            "rms_board_rotation_err_deg": round(float(solve_result["rms_board_rot_deg"]), 3),
            "num_calibration_poses": int(solve_result["num_poses"]),
            "usage_warning": f"Full 6-DOF Hand-Eye matrix calibrated via multi-pose {board_type}.",
        }
    )
    if board_meta:
        notes["calibration_board"] = board_meta

    payload: Dict[str, Any] = {
        "hand_eye_transform_tcp_to_cam": {
            "matrix_4x4": np.round(T_tc, 6).tolist(),
            "rotation_matrix": np.round(R_tc, 6).tolist(),
            "rotation_rotvec": np.round(rotvec_tc, 6).tolist(),
            "translation_m": np.round(t_tc, 6).tolist(),
            "translation_mm": np.round(t_tc * 1000.0, 2).tolist(),
        },
        "gripper_exclusion_polygon": existing.get(
            "gripper_exclusion_polygon",
            [
                [0.500, 1.000],
                [0.525, 0.780],
                [0.555, 0.690],
                [0.620, 0.650],
                [0.740, 0.650],
                [0.820, 0.700],
                [1.000, 0.780],
                [1.000, 1.000],
            ],
        ),
        "notes": notes,
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
    }

    # If active PolyScope TCP [x, y, z, rx, ry, rz] was provided, also store flange-anchored
    # T_flange_cam = T_flange_tcp @ T_tcp_cam so future fingertip swaps only need a TCP update.
    if active_tcp_in_flange is not None:
        T_flange_tcp = pose6_to_matrix(active_tcp_in_flange)
        T_flange_cam = T_flange_tcp @ T_tc
        R_fc = T_flange_cam[:3, :3]
        t_fc = T_flange_cam[:3, 3]
        payload["active_tcp_in_flange"] = [round(float(v), 6) for v in active_tcp_in_flange]
        payload["hand_eye_transform_flange_to_cam"] = {
            "matrix_4x4": np.round(T_flange_cam, 6).tolist(),
            "rotation_matrix": np.round(R_fc, 6).tolist(),
            "rotation_rotvec": np.round(R.from_matrix(R_fc).as_rotvec(), 6).tolist(),
            "translation_m": np.round(t_fc, 6).tolist(),
            "translation_mm": np.round(t_fc * 1000.0, 2).tolist(),
        }

    return payload


def run_live_calibration(args: argparse.Namespace) -> None:
    """Interactive UR10e + RealSense multi-pose 6-DOF calibration session (GridBoard or ChArUco)."""
    if rtde_receive is None:
        print("[ERROR] ur_rtde is not installed. Run on the robot controller host (e.g., Raspberry Pi).")
        sys.exit(1)

    robot_ip = resolve_robot_ip(args.robot_ip)
    is_grid = args.board_type == "gridboard"

    if is_grid:
        board, detector = build_gridboard(
            markers_x=args.markers_x,
            markers_y=args.markers_y,
            marker_mm=args.marker_mm,
            gap_mm=args.gap_mm,
        )
        board_label = f"ArUco GridBoard {args.markers_x}x{args.markers_y} ({GRIDBOARD_DICT_NAME}, {args.marker_mm}mm / gap {args.gap_mm}mm)"
        board_meta = {
            "board_type": "gridboard",
            "markers_x": args.markers_x,
            "markers_y": args.markers_y,
            "marker_mm": args.marker_mm,
            "gap_mm": args.gap_mm,
            "dictionary": GRIDBOARD_DICT_NAME,
        }
    else:
        board, detector = build_charuco_board(
            squares_x=args.squares_x,
            squares_y=args.squares_y,
            square_mm=args.square_mm,
            marker_mm=args.charuco_marker_mm,
        )
        board_label = f"ChArUco {args.squares_x}x{args.squares_y} ({CHARUCO_DICT_NAME}, {args.square_mm}mm)"
        board_meta = {
            "board_type": "charuco",
            "squares_x": args.squares_x,
            "squares_y": args.squares_y,
            "square_mm": args.square_mm,
            "marker_mm": args.charuco_marker_mm,
            "dictionary": CHARUCO_DICT_NAME,
        }

    print("=" * 72)
    print(f" UR10e 6-DOF HAND-EYE CALIBRATION — {board_label}")
    print("=" * 72)
    print(f"Connecting to UR RTDE at {robot_ip}:30004...")
    try:
        rtde_r = rtde_receive.RTDEReceiveInterface(robot_ip)
    except Exception as e:
        print(f"[ERROR] Could not connect to robot: {e}")
        sys.exit(1)

    stream = RealSenseStream(
        source=args.source,
        enable_depth=False,
        fps=args.fps,
        auto_exposure=True,
    )
    stream.start()
    intrinsics = stream.intrinsics
    if intrinsics is None:
        stream.stop()
        rtde_r.disconnect()
        raise RuntimeError("Camera intrinsics unavailable.")

    print(
        f"Camera active ({intrinsics.width}x{intrinsics.height}, "
        f"fx={intrinsics.fx:.1f}, fy={intrinsics.fy:.1f}, cx={intrinsics.cx:.1f}, cy={intrinsics.cy:.1f})"
    )
    print("\nInstructions:")
    print("  1. Keep the board taped completely flat & stationary during all captures.")
    print(f"  2. Capture {RECOMMENDED_CALIB_POSES}-20 varied poses (heights, +/-20 deg pitch/roll, Rz -90..+90).")
    print("  3. Controls: [SPACE] or [ENTER] = capture pose | [u] = undo last | [q] = finish & solve\n")

    tcp_poses: List[List[float]] = []
    rvecs: List[np.ndarray] = []
    tvecs: List[np.ndarray] = []
    use_gui = not args.no_gui

    try:
        while True:
            color_img, _, intrinsics = stream.get_frame()
            det = (
                detect_gridboard_pose(color_img, board, detector, intrinsics)
                if is_grid
                else detect_charuco_pose(color_img, board, detector, intrinsics)
            )

            if use_gui:
                vis = color_img.copy()
                if det is not None:
                    if is_grid:
                        cv2.aruco.drawDetectedMarkers(vis, det["marker_corners"], det["marker_ids"])
                        det_desc = f"{det['num_markers']} markers / {det['num_corners']} corners"
                    else:
                        cv2.aruco.drawDetectedCornersCharuco(vis, det["charuco_corners"], det["charuco_ids"], (0, 255, 0))
                        det_desc = f"{det['num_corners']} corners"
                    status = (
                        f"DETECTED ({det_desc}, reproj={det['reproj_err_px']:.2f}px) "
                        f"| Captures: {len(tcp_poses)}/{RECOMMENDED_CALIB_POSES}"
                    )
                    color_hud = (0, 230, 0) if det["reproj_err_px"] <= MAX_REPROJ_ERR_PX else (0, 165, 255)
                else:
                    status = f"NO BOARD | Captures: {len(tcp_poses)}/{RECOMMENDED_CALIB_POSES}"
                    color_hud = (0, 0, 255)

                cv2.putText(vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_hud, 1)
                cv2.putText(
                    vis,
                    "[SPACE] Capture  [u] Undo  [q] Solve & Save",
                    (12, vis.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    1,
                )
                cv2.imshow("UR10e 6-DOF Hand-Eye Calibration", vis)
                key = cv2.waitKey(30) & 0xFF
            else:
                prompt = f"[Captures: {len(tcp_poses)}] Press ENTER to capture, 'u' undo, 'q' solve > "
                cmd = input(prompt).strip().lower()
                key = ord("q") if cmd == "q" else (ord("u") if cmd == "u" else 13)

            if key in (ord(" "), 13, 10):
                if det is None:
                    req = f">= {MIN_MARKERS_PER_VIEW} markers" if is_grid else f">= {MIN_CORNERS_PER_VIEW} corners"
                    print(f"  [SKIP] Board not detected (need {req}).")
                    continue
                if det["reproj_err_px"] > MAX_REPROJ_ERR_PX:
                    print(
                        f"  [SKIP] High PnP reprojection error ({det['reproj_err_px']:.2f} px > {MAX_REPROJ_ERR_PX} px)."
                    )
                    continue
                tcp_pose = [float(v) for v in rtde_r.getActualTCPPose()]
                tcp_poses.append(tcp_pose)
                rvecs.append(det["rvec"])
                tvecs.append(det["tvec"])
                print(
                    f"  [#{len(tcp_poses):02d}] Captured | corners={det['num_corners']:2d} "
                    f"| reproj={det['reproj_err_px']:.2f}px | tcp_xyz={[round(v, 4) for v in tcp_pose[:3]]}"
                )
            elif key == ord("u"):
                if tcp_poses:
                    tcp_poses.pop()
                    rvecs.pop()
                    tvecs.pop()
                    print(f"  [UNDO] Removed last pose. Captures remaining: {len(tcp_poses)}")
            elif key in (ord("q"), 27):
                break
    finally:
        stream.stop()
        if use_gui:
            cv2.destroyAllWindows()
        rtde_r.disconnect()

    if len(tcp_poses) < MIN_CALIB_POSES:
        print(f"\n[ABORTED] Only {len(tcp_poses)} poses captured (need >= {MIN_CALIB_POSES}). File not modified.")
        sys.exit(1)

    res = solve_hand_eye_charuco(tcp_poses, rvecs, tvecs)
    print("\n" + "=" * 72)
    print(" 6-DOF HAND-EYE CALIBRATION RESULTS (Park-Martin)")
    print("=" * 72)
    print(f" Poses used           : {res['num_poses']}")
    print(f" t_tcp_cam (mm)       : {[round(v * 1000.0, 2) for v in res['t_tcp_cam']]}")
    print(f" Optical tilt (deg)   : {res['optical_tilt_deg']:.2f}°")
    print(f" Board RMS trans err  : {res['rms_board_trans_mm']:.2f} mm (max {res['max_board_trans_mm']:.2f} mm)")
    print(f" Board RMS rot err    : {res['rms_board_rot_deg']:.2f}°")
    print("=" * 72)

    if res["rms_board_trans_mm"] > 5.0:
        print("[WARNING] RMS error > 5 mm. Check board flatness, marker/gap measurements, or pose variety.")

    confirm = input(f"\nSave to {args.output}? [y/N] > ").strip().lower()
    if confirm != "y":
        print("Cancelled. Existing calibration file untouched.")
        return

    existing_data: Dict[str, Any] = {}
    out_path = Path(args.output)
    if out_path.exists():
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
        except Exception:
            pass

    payload = build_extrinsics_payload(
        solve_result=res,
        existing_data=existing_data,
        active_tcp_in_flange=args.tcp_offset,
        board_meta=board_meta,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"✓ Saved 6-DOF calibration to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UR10e 6-DOF Eye-in-Hand Camera Calibration (Default: 3x4 ArUco GridBoard)"
    )
    parser.add_argument(
        "--board-type",
        type=str,
        choices=["gridboard", "charuco"],
        default="gridboard",
        help="Calibration target type (default: gridboard for the taped 3x4 lab sheet)",
    )
    parser.add_argument(
        "--generate-board",
        type=Path,
        default=None,
        metavar="PDF_PATH",
        help=f"Generate print-ready A4 ChArUco PDF (e.g., {DEFAULT_BOARD_PDF}) and exit",
    )
    parser.add_argument("--robot-ip", type=str, default=None, help="UR10e IP address (default: 192.168.1.105)")
    parser.add_argument("--source", type=str, default="realsense", help="Camera source (default: realsense)")
    parser.add_argument("--fps", type=int, default=15, help="Camera FPS (default: 15)")

    # Primary GridBoard options (lab 3x4 DICT_6X6_50 sheet)
    parser.add_argument("--markers-x", type=int, default=GRIDBOARD_MARKERS_X, help="GridBoard columns (default: 3)")
    parser.add_argument("--markers-y", type=int, default=GRIDBOARD_MARKERS_Y, help="GridBoard rows (default: 4)")
    parser.add_argument(
        "--marker-mm", type=float, default=GRIDBOARD_MARKER_MM,
        help="GridBoard black marker width in mm (default: 60.0)",
    )
    parser.add_argument(
        "--gap-mm", type=float, default=GRIDBOARD_GAP_MM,
        help="GridBoard white gap between markers in mm (default: 6.0)",
    )

    # Optional ChArUco options
    parser.add_argument("--squares-x", type=int, default=CHARUCO_SQUARES_X, help="ChArUco squares X (default: 5)")
    parser.add_argument("--squares-y", type=int, default=CHARUCO_SQUARES_Y, help="ChArUco squares Y (default: 7)")
    parser.add_argument(
        "--square-mm", type=float, default=CHARUCO_SQUARE_MM,
        help="ChArUco square size in mm (default: 30.0)",
    )
    parser.add_argument(
        "--charuco-marker-mm", type=float, default=CHARUCO_MARKER_MM,
        help="ChArUco inner marker size in mm (default: 22.0)",
    )

    parser.add_argument(
        "--tcp-offset",
        type=float,
        nargs=6,
        default=None,
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="Active PolyScope TCP [m, rad] in flange frame to also save flange-anchored T_flange_cam",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Output JSON path")
    parser.add_argument("--no-gui", action="store_true", help="Headless terminal capture mode (no cv2.imshow)")
    args = parser.parse_args()

    if args.generate_board is not None:
        out = generate_charuco_pdf(
            output_path=args.generate_board,
            squares_x=args.squares_x,
            squares_y=args.squares_y,
            square_mm=args.square_mm,
            marker_mm=args.charuco_marker_mm,
        )
        print(f"✓ Generated print-ready ChArUco PDF: {out}")
        print(
            f"  Board: {args.squares_x}x{args.squares_y} ({CHARUCO_DICT_NAME}), "
            f"square={args.square_mm:.1f} mm, marker={args.charuco_marker_mm:.1f} mm"
        )
        print("  Print at 100% / Actual Size and verify the 150 mm ruler bar before calibrating.")
        return

    run_live_calibration(args)


if __name__ == "__main__":
    main()
