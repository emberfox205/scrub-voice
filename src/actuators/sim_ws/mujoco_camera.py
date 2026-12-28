#!/usr/bin/env python3
"""
Software Optical Pinhole Perspective Projection Rasterizer.

Generates aligned BGR color and float32 depth maps matching the wrist-mounted
RealSense D435 camera when native MuJoCo OpenGL rendering is unavailable.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from src.vision.realsense_stream import CameraIntrinsics

__all__ = ["render_pinhole_perspective_frame"]


def render_pinhole_perspective_frame(
    *,
    tcp_pose: Sequence[float],
    actual_q: Sequence[float],
    tray_pose: Sequence[float],
    waypoints: Dict[str, Any],
    trolley_pos: Sequence[float],
    scalpel_pos: Sequence[float],
    scissors_pos: Sequence[float],
    camera_name: str = "wrist_realsense",
    width: int = 640,
    height: int = 480,
) -> Tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
    """
    Renders a synthetic aligned BGR + depth (meters) frame of the surgical tray,
    scalpel, and scissors using pinhole perspective projection.
    """
    del camera_name  # Reserved for multi-camera extensions
    fovy_deg = 58.0
    fovy_rad = math.radians(fovy_deg)
    fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
    fx = fy
    cx = width / 2.0
    cy = height / 2.0
    intrinsics = CameraIntrinsics(
        fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height
    )

    color_bgr = np.full((height, width, 3), (45, 45, 50), dtype=np.uint8)
    depth_m = np.full((height, width), 0.50, dtype=np.float32)

    p_tcp = tcp_pose[:3]
    tray_wp = waypoints.get("tray_pose", {})
    tray_tcp: List[float] = (
        tray_wp["tcp_pose"]
        if isinstance(tray_wp, dict) and "tcp_pose" in tray_wp
        else [-0.5338, -0.745, 0.1906]
    )

    tray_joint_diff = np.linalg.norm(np.array(actual_q) - np.array(tray_pose))
    if tray_joint_diff < 0.05:
        delta_x = delta_y = delta_z = 0.0
    else:
        delta_x = p_tcp[0] - tray_tcp[0]
        delta_y = p_tcp[1] - tray_tcp[1]
        delta_z = p_tcp[2] - tray_tcp[2]

    cam_center_x = trolley_pos[0] + delta_x
    cam_center_y = trolley_pos[1] + delta_y
    cam_height = tray_tcp[2] + delta_z

    def project_pt(x_w: float, y_w: float, z_w: float) -> Tuple[int, int, float]:
        z_cam = max(0.04, cam_height - z_w)
        x_cam = x_w - cam_center_x
        y_cam = y_w - cam_center_y
        u = int(round(cx + (x_cam * fx) / z_cam))
        v = int(round(cy + (y_cam * fy) / z_cam))
        return u, v, z_cam

    # 1. Trolley table top (center trolley_pos, size 0.40 x 0.32)
    u_t1, v_t1, d_t = project_pt(trolley_pos[0] - 0.20, trolley_pos[1] - 0.16, 0.011)
    u_t2, v_t2, _ = project_pt(trolley_pos[0] + 0.20, trolley_pos[1] + 0.16, 0.011)
    tx1, tx2 = max(0, min(u_t1, u_t2)), min(width, max(u_t1, u_t2))
    ty1, ty2 = max(0, min(v_t1, v_t2)), min(height, max(v_t1, v_t2))
    if tx2 > tx1 and ty2 > ty1:
        color_bgr[ty1:ty2, tx1:tx2] = (145, 145, 150)
        depth_m[ty1:ty2, tx1:tx2] = float(d_t)

    # 2. Tray on trolley (center trolley_pos, size 0.32 x 0.24, floor 0.022)
    u_tr1, v_tr1, d_tr = project_pt(trolley_pos[0] - 0.16, trolley_pos[1] - 0.12, 0.022)
    u_tr2, v_tr2, _ = project_pt(trolley_pos[0] + 0.16, trolley_pos[1] + 0.12, 0.022)
    trx1, trx2 = max(0, min(u_tr1, u_tr2)), min(width, max(u_tr1, u_tr2))
    try1, try2 = max(0, min(v_tr1, v_tr2)), min(height, max(v_tr1, v_tr2))
    if trx2 > trx1 and try2 > try1:
        color_bgr[try1:try2, trx1:trx2] = (80, 40, 4)
        cv2.rectangle(color_bgr, (trx1, try1), (trx2, try2), (60, 30, 3), 3)
        depth_m[try1:try2, trx1:trx2] = float(d_tr)

    # 3. Scalpel resting alongside in tray
    u_sc, v_sc, d_sc = project_pt(scalpel_pos[0], scalpel_pos[1], scalpel_pos[2])
    if 0 <= u_sc < width and 0 <= v_sc < height:
        cv2.line(color_bgr, (u_sc, v_sc - 5), (u_sc, v_sc - 65), (210, 210, 215), 10)
        cv2.line(color_bgr, (u_sc, v_sc), (u_sc, v_sc + 35), (235, 235, 240), 4)
        r_box = 18
        sy1, sy2 = max(0, v_sc - 70), min(height, v_sc + 40)
        sx1, sx2 = max(0, u_sc - r_box), min(width, u_sc + r_box)
        depth_m[sy1:sy2, sx1:sx2] = np.minimum(depth_m[sy1:sy2, sx1:sx2], float(d_sc))

    # 4. Kitchen Scissors in tray
    su, sv, d_s = project_pt(scissors_pos[0], scissors_pos[1], scissors_pos[2])
    if 0 <= su < width and 0 <= sv < height:
        cv2.ellipse(color_bgr, (su - 14, sv - 60), (10, 24), 10, 0, 360, (25, 25, 210), -1)
        cv2.ellipse(color_bgr, (su + 14, sv - 60), (10, 24), -10, 0, 360, (25, 25, 210), -1)
        cv2.ellipse(color_bgr, (su - 14, sv - 60), (5, 15), 10, 0, 360, (80, 40, 4), -1)
        cv2.ellipse(color_bgr, (su + 14, sv - 60), (5, 15), -10, 0, 360, (80, 40, 4), -1)

        cv2.line(color_bgr, (su - 8, sv - 35), (su, sv), (215, 215, 220), 8)
        cv2.line(color_bgr, (su + 8, sv - 35), (su, sv), (215, 215, 220), 8)
        cv2.circle(color_bgr, (su, sv), 8, (215, 215, 220), -1)
        cv2.circle(color_bgr, (su, sv), 3, (160, 160, 165), -1)

        cv2.line(color_bgr, (su - 3, sv), (su - 4, sv + 45), (225, 225, 230), 4)
        cv2.line(color_bgr, (su + 3, sv), (su + 4, sv + 45), (225, 225, 230), 4)

        sy1, sy2 = max(0, sv - 88), min(height, sv + 52)
        sx1, sx2 = max(0, su - 28), min(width, su + 28)
        depth_m[sy1:sy2, sx1:sx2] = np.minimum(depth_m[sy1:sy2, sx1:sx2], float(d_s))

    return color_bgr, depth_m, intrinsics
