#!/usr/bin/env python3
"""
Oriented Grasp Pose Estimator for Universal Robots UR10e & OnRobot RG-2.

Extracts principal geometric axes via PCA and Minimum Area Bounding Boxes,
calculates affordance-safe shank grip points, deprojects pixels to 3D camera
space, and maps coordinates to UR10e base space using camera_extrinsics.json.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from src.vision.detector import DetectionResult
from src.vision.realsense_stream import CameraIntrinsics

logger = logging.getLogger("vision.grasp_estimator")

DEFAULT_EXTRINSICS_PATH = (
    Path(__file__).resolve().parent.parent / "actuators" / "camera_extrinsics.json"
)

# Nominal surgical tool clamped shank / handle thickness in mm
DEFAULT_TOOL_NOMINAL_SHANK_WIDTH_MM: Dict[str, float] = {
    "scalpel": 5.0,
    "knife": 5.0,
    "forceps": 8.0,
    "tweezer": 8.0,
    "tweezers": 8.0,
    "pickup": 8.0,
    "scissors": 14.0,
    "hemostat": 14.0,
    "clamp": 14.0,
}

PRE_GRASP_CLEARANCE_MM = 18.0
MIN_GRIPPER_OPEN_MM = 25.0
MAX_GRIPPER_OPEN_MM = 65.0

# Depth filtering & live 3D tray-plane fallback parameters
MIN_VALID_DEPTH_M = 0.05              # Reject near-zero / stereo dropout pixels
MAX_VALID_DEPTH_M = 1.50              # Reject far background / stereo flying pixels
DEPTH_PATCH_WINDOW_PX = 5             # Local patch size around rounded grasp pixel
MIN_ERODED_MASK_DEPTH_PIXELS = 3      # Min valid pixels in 1-px eroded mask before falling back to raw mask
TRAY_RING_INNER_DILATE_PX = 3         # Buffer outside tool mask to exclude boundary flying pixels
TRAY_RING_OUTER_DILATE_PX = 20        # Outer radius of matte tray ring used for 3D plane fit
TRAY_PLANE_MIN_POINTS = 20            # Minimum valid ring points for a stable SVD plane fit
TRAY_PLANE_INLIER_THRESH_M = 0.015    # 2nd-pass residual trim (15 mm) rejecting adjacent tools/noise
TRAY_PLANE_MAX_STEREO_DEV_M = 0.04    # Max stereo-vs-plane deviation (40 mm) before rejecting flying pixels
TRAY_PLANE_MIN_RAY_DENOM = 1e-4       # Guard against rays nearly parallel to the fitted tray plane
MIN_TOOL_HALF_HEIGHT_M = 0.002        # Lower bound for nominal tool centerline offset above tray (2 mm)
MAX_TOOL_HALF_HEIGHT_M = 0.010        # Upper bound for nominal tool centerline offset above tray (10 mm)
DEFAULT_TOOL_HALF_HEIGHT_M = 0.004    # Fallback centerline offset when tool class has no nominal width (4 mm)

# Mask PCA & local shank re-centering parameters
PCA_MAX_MASK_POINTS = 4000            # Stride-cap for fast SVD/PCA on Raspberry Pi 4
SHANK_RECENTER_SLICE_HALF_PX = 4.0    # Longitudinal half-band (+/- 4 px) for transverse midpoint snap
SHANK_RECENTER_MIN_PIXELS = 3         # Minimum mask pixels in local slice required to re-center


@dataclass
class GraspEstimate:
    """Comprehensive grasp pose and kinematic target definition."""
    label: str
    confidence: float

    # 2D Image Space
    pixel_grasp: Tuple[float, float]         # (u, v) grasp target
    pixel_tip: Tuple[float, float]           # (u, v) working tip
    pixel_tail: Tuple[float, float]          # (u, v) handle base
    yaw_deg: float                           # In-plane orientation [-180, 180] deg
    tool_length_px: float                    # Measured length in pixels
    tool_width_px: float                     # Measured thickness across minor axis

    # 3D Camera Frame (Meters)
    camera_coords_m: Tuple[float, float, float]  # (X_cam, Y_cam, Z_cam)

    # UR10e Cartesian Base Space [X, Y, Z, Rx, Ry, Rz]
    robot_approach_pose: List[float]         # Scan / approach height
    robot_pick_pose: List[float]             # Table contact pick height

    # Gripper Actuation
    gripper_open_width_mm: float             # Recommended pre-grasp finger opening

    # Depth Telemetry (defaults preserve backward compatibility with existing callers/tests)
    depth_source: str = "stereo"             # "stereo" | "tray_plane_fallback" | "none" | "fallback_scan_height"
    depth_valid_ratio: float = 1.0           # Fraction of valid depth pixels in the queried masked patch


class GraspEstimator:
    """
    Transforms 2D object masks into executable UR10e pick poses.
    """

    def __init__(
        self,
        extrinsics_path: Optional[Path] = None,
        camera_base_tcp: Optional[List[float]] = None,
    ) -> None:
        self.extrinsics_path = Path(extrinsics_path or DEFAULT_EXTRINSICS_PATH)
        self.dx_m = -0.04309
        self.dy_m = 0.01528
        self.dz_m = -0.14484
        self.scan_height_m = 0.17045
        self.contact_height_m = 0.0151
        self.camera_base_tcp = [-0.54601, 0.0026, 0.17045, -0.30124, 3.1271, -0.00019]
        self.calib_base_tcp = list(self.camera_base_tcp)

        # 6-DOF Hand-Eye Extrinsics (Eye-in-Hand: Tool Flange/TCP to Camera)
        self.hand_eye_R: Optional[np.ndarray] = None
        self.hand_eye_t: Optional[np.ndarray] = None
        self.hand_eye_T: Optional[np.ndarray] = None

        self._load_extrinsics()

        if camera_base_tcp is not None:
            self.set_camera_base_tcp(camera_base_tcp)
        else:
            wp_path = self.extrinsics_path.parent / "waypoints.json"
            if wp_path.exists():
                try:
                    with open(wp_path, "r", encoding="utf-8") as f:
                        wps = json.load(f)
                    if "tray_pose" in wps and "tcp_pose" in wps["tray_pose"]:
                        self.set_camera_base_tcp(wps["tray_pose"]["tcp_pose"])
                except Exception:
                    pass

    def set_camera_base_tcp(self, tcp_pose: List[float]) -> None:
        """Sets active camera reference TCP pose and dynamically updates pick heights."""
        self.camera_base_tcp = [float(v) for v in tcp_pose]
        self.scan_height_m = float(tcp_pose[2])

    def _load_extrinsics(self) -> None:
        if not self.extrinsics_path.exists():
            logger.warning("Extrinsics config not found at %s. Using default offsets.", self.extrinsics_path)
            return

        try:
            with open(self.extrinsics_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            trans = data.get("translation_offset_m", {})
            self.dx_m = float(trans.get("dx", self.dx_m))
            self.dy_m = float(trans.get("dy", self.dy_m))
            self.dz_m = float(trans.get("dz", self.dz_m))

            notes = data.get("notes", {})
            self.scan_height_m = float(notes.get("calibrated_scan_height_tcp_z_m", self.scan_height_m))
            self.contact_height_m = float(notes.get("table_contact_height_tcp_z_m", self.contact_height_m))

            poses = data.get("calibration_poses", {})
            if "camera_tcp" in poses:
                self.calib_base_tcp = [float(v) for v in poses["camera_tcp"]]
                self.camera_base_tcp = list(self.calib_base_tcp)

            # 6-DOF Hand-Eye Transformation Matrix (TCP to Camera)
            # Prefer flange-anchored transform + active_tcp_in_flange when present so fingertip
            # swaps only require updating active_tcp_in_flange rather than recalibrating the camera.
            flange_data = data.get("hand_eye_transform_flange_to_cam", {})
            active_tcp = data.get("active_tcp_in_flange")
            he_data = data.get("hand_eye_transform_tcp_to_cam", {})

            if "matrix_4x4" in flange_data and isinstance(active_tcp, list) and len(active_tcp) == 6:
                t_flange_cam = np.array(flange_data["matrix_4x4"], dtype=np.float64)
                t_flange_tcp = np.eye(4, dtype=np.float64)
                t_flange_tcp[:3, :3] = R.from_rotvec(np.asarray(active_tcp[3:6], dtype=np.float64)).as_matrix()
                t_flange_tcp[:3, 3] = np.asarray(active_tcp[:3], dtype=np.float64)
                self.hand_eye_T = np.linalg.inv(t_flange_tcp) @ t_flange_cam
                self.hand_eye_R = self.hand_eye_T[:3, :3]
                self.hand_eye_t = self.hand_eye_T[:3, 3]
            elif "matrix_4x4" in he_data:
                self.hand_eye_T = np.array(he_data["matrix_4x4"], dtype=np.float64)
                self.hand_eye_R = self.hand_eye_T[:3, :3]
                self.hand_eye_t = self.hand_eye_T[:3, 3]
            elif "rotation_matrix" in he_data and "translation_m" in he_data:
                self.hand_eye_R = np.array(he_data["rotation_matrix"], dtype=np.float64)
                self.hand_eye_t = np.array(he_data["translation_m"], dtype=np.float64)
                self.hand_eye_T = np.eye(4, dtype=np.float64)
                self.hand_eye_T[:3, :3] = self.hand_eye_R
                self.hand_eye_T[:3, 3] = self.hand_eye_t
            else:
                logger.warning(
                    "No 6-DOF hand-eye matrix found in %s. Run calibrate_offset.py with ChArUco board.",
                    self.extrinsics_path,
                )

            logger.info("Loaded camera extrinsics: ΔX=%.1fmm, ΔY=%.1fmm, ΔZ=%.1fmm (6-DOF Hand-Eye active)",
                        self.dx_m * 1000, self.dy_m * 1000, self.dz_m * 1000)
        except Exception as e:
            logger.error("Failed to parse %s: %s", self.extrinsics_path, e)

    @staticmethod
    def compose_tray_rotation(base_tcp: List[float], yaw_rad: float) -> List[float]:
        """
        Composes the camera/tray TCP orientation with a planar yaw rotation around tool Z.
        Ensures TCP tool Z remains strictly normal to the table floor [0, 0, -1] without tilting.
        """
        rot_base = R.from_rotvec(base_tcp[3:6])
        rot_yaw = R.from_rotvec([0.0, 0.0, float(yaw_rad)])
        rot_target = (rot_base * rot_yaw).as_rotvec()
        return [float(v) for v in rot_target]

    def estimate(
        self,
        detection: DetectionResult,
        intrinsics: CameraIntrinsics,
        depth_map_m: Optional[np.ndarray] = None,
        camera_base_tcp: Optional[List[float]] = None,
    ) -> Optional[GraspEstimate]:
        """
        Calculates grasp parameters for a single detection result.
        """
        if detection.mask is None:
            # Generate rectangular mask from bbox if no segmentation mask
            x1, y1, x2, y2 = detection.bbox
            mask = np.zeros((intrinsics.height, intrinsics.width), dtype=np.uint8)
            mask[y1:y2, x1:x2] = 255
        else:
            mask = detection.mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # Take largest continuous contour
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 50:
            return None

        # 1. Minimum Area Rectangle for dimensions
        rect = cv2.minAreaRect(cnt)
        (center_u, center_v), (rect_w, rect_h), _ = rect
        tool_length = max(rect_w, rect_h)
        tool_width = max(1.0, min(rect_w, rect_h))

        # 2. Principal Component Analysis (PCA) for orientation vector
        # Prefer filled mask interior pixels over sparse CHAIN_APPROX_SIMPLE contour vertices
        # so asymmetric handle rings do not bias center_pca and major_axis off narrow shanks.
        if detection.mask is not None:
            ys_m, xs_m = np.nonzero(mask > 0)
            if len(xs_m) >= 3:
                step = max(1, len(xs_m) // PCA_MAX_MASK_POINTS)
                pts = np.column_stack((xs_m[::step], ys_m[::step])).astype(np.float32)
            else:
                pts = cnt.reshape(-1, 2).astype(np.float32)
        else:
            pts = cnt.reshape(-1, 2).astype(np.float32)

        mean, eigenvectors = cv2.PCACompute(pts, mean=None)

        center_pca = mean[0]                 # [cx, cy]
        major_axis = eigenvectors[0]         # [vx, vy] (lengthwise direction)
        minor_axis = eigenvectors[1]         # [nx, ny] (transverse direction)

        # Normalize direction vectors
        norm = np.linalg.norm(major_axis)
        if norm > 1e-6:
            major_axis /= norm
        else:
            major_axis = np.array([1.0, 0.0], dtype=np.float32)

        minor_norm = np.linalg.norm(minor_axis)
        if minor_norm > 1e-6:
            minor_axis /= minor_norm
        else:
            minor_axis = np.array([-major_axis[1], major_axis[0]], dtype=np.float32)

        # In-plane yaw angle in degrees of tool longitudinal axis
        tool_axis_deg = float(np.degrees(np.arctan2(major_axis[1], major_axis[0])))

        # Gripper fingers close ACROSS the shank (transverse / normal to major axis)
        # Offset by 90 degrees and normalize within [-90, 90] to minimize wrist rotation
        gripper_yaw_deg = tool_axis_deg - 90.0 if tool_axis_deg > 0.0 else tool_axis_deg + 90.0

        # 3. Project points onto major axis to find the two extreme ends
        projections = np.dot(pts - center_pca, major_axis)
        min_p, max_p = np.min(projections), np.max(projections)

        end_a = center_pca + min_p * major_axis
        end_b = center_pca + max_p * major_axis

        # 4. Determine tip vs tail (handle)
        # End with smaller local cross-section/area is considered the working tip
        sub_dist = (max_p - min_p) * 0.15
        pts_near_a = pts[projections < (min_p + sub_dist)]
        pts_near_b = pts[projections > (max_p - sub_dist)]

        spread_a = np.std(np.dot(pts_near_a - end_a, minor_axis)) if len(pts_near_a) > 2 else 1.0
        spread_b = np.std(np.dot(pts_near_b - end_b, minor_axis)) if len(pts_near_b) > 2 else 1.0

        if abs(spread_a - spread_b) > 4.0:
            tip_pt, tail_pt = (end_a, end_b) if spread_a <= spread_b else (end_b, end_a)
        else:
            tip_pt, tail_pt = (end_a, end_b) if end_a[1] <= end_b[1] else (end_b, end_a)

        # 5. Affordance Shank Offset
        # For scissors: ~45% from blade tip targets the solid shank neck behind the box-lock pivot
        # For ringed forceps/hemostats/clamps: box-lock / shank pivot is ~38% from tip
        # For spring tweezers/pickups: center grip is ~50%
        # For scalpels/knives: shank / neck grip is ~50% (behind blade mount)
        label_lower = detection.label.lower()
        if "scissor" in label_lower:
            ratio = 0.45
        elif "hemostat" in label_lower or "clamp" in label_lower or "forceps" in label_lower:
            ratio = 0.38
        elif "tweezer" in label_lower or "tweezers" in label_lower or "pickup" in label_lower:
            ratio = 0.50
        elif "pen" in label_lower or "brush" in label_lower:
            ratio = 0.45
        elif "knife" in label_lower or "scalpel" in label_lower:
            ratio = 0.50
        else:
            ratio = 0.40

        grasp_pt = tip_pt + ratio * (tail_pt - tip_pt)
        if detection.mask is not None:
            grasp_pt = self._recenter_grasp_on_shank(mask, grasp_pt, major_axis, minor_axis, tool_width)
        gu, gv = float(grasp_pt[0]), float(grasp_pt[1])

        # Measure local shank thickness at grasp_pt instead of full-tool minAreaRect width
        local_shank_px = (
            self._measure_local_shank_width_px(mask, grasp_pt, major_axis, minor_axis, tool_width)
            if detection.mask is not None
            else tool_width
        )

        # 6. Deproject to 3D Camera Coordinates (masked stereo + live 3D tray-plane fallback)
        nominal_shank_mm = self._nominal_shank_width_mm(label_lower)
        tool_half_height_m = (
            float(np.clip((nominal_shank_mm / 1000.0) * 0.5, MIN_TOOL_HALF_HEIGHT_M, MAX_TOOL_HALF_HEIGHT_M))
            if nominal_shank_mm > 0.0
            else DEFAULT_TOOL_HALF_HEIGHT_M
        )
        depth_m, depth_source, depth_valid_ratio = self._resolve_depth(
            depth_map_m=depth_map_m,
            mask=mask if detection.mask is not None else None,
            intrinsics=intrinsics,
            gu=gu,
            gv=gv,
            tool_half_height_m=tool_half_height_m,
        )
        x_cam, y_cam, z_cam = intrinsics.deproject_pixel_to_point(gu, gv, depth_m)

        # 7. Coordinate Transformation: Camera Frame -> UR10e Robot Base Frame
        # When arm is at calibrated tray_pose, camera optical axis points down towards the tray
        # Optical center corresponds to camera_base_tcp [X_base, Y_base]
        # In camera frame: +X is image right, +Y is image down
        # At overhead tray scan pose, camera frame maps to base frame with translation offsets
        ref_tcp = camera_base_tcp if camera_base_tcp is not None else self.camera_base_tcp
        scan_z = float(ref_tcp[2]) if camera_base_tcp is not None else self.scan_height_m
        pick_z = float(self.contact_height_m)

        # 6-DOF Hand-Eye coordinate projection:
        # P_tool = R_tcp_cam * P_cam + t_tcp_cam
        # P_base = R_base_tcp * P_tool + t_base_tcp
        # Ensures full rotation, height, and translation invariance across arbitrary tray poses.
        if self.hand_eye_R is not None and self.hand_eye_t is not None and depth_map_m is not None:
            p_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float64)
            p_tcp = self.hand_eye_R @ p_cam + self.hand_eye_t
            r_base_tcp = R.from_rotvec(ref_tcp[3:6]).as_matrix()
            t_base_tcp = np.array(ref_tcp[:3], dtype=np.float64)
            p_base = r_base_tcp @ p_tcp + t_base_tcp
            x_base_target = float(p_base[0])
            y_base_target = float(p_base[1])
        else:
            # Fallback rotation-aware coordinate projection:
            # Maps camera displacement and mount offset through the relative tool orientation
            r_calib = R.from_rotvec(self.calib_base_tcp[3:6])
            r_current = R.from_rotvec(ref_tcp[3:6])
            r_rel = r_current * r_calib.inv()

            v_calib = np.array([x_cam + self.dx_m, y_cam + self.dy_m, 0.0], dtype=np.float64)
            v_base = r_rel.apply(v_calib)

            x_base_target = ref_tcp[0] + float(v_base[0])
            y_base_target = ref_tcp[1] + float(v_base[1])

        # Spatial rotation composition keeping tool Z normal to table floor [0, 0, -1]
        target_rot = self.compose_tray_rotation(ref_tcp, math.radians(gripper_yaw_deg))

        approach_pose = [
            round(x_base_target, 4),
            round(y_base_target, 4),
            round(scan_z, 4),
            round(float(target_rot[0]), 4),
            round(float(target_rot[1]), 4),
            round(float(target_rot[2]), 4),
        ]

        pick_pose = [
            round(x_base_target, 4),
            round(y_base_target, 4),
            round(pick_z, 4),
            round(float(target_rot[0]), 4),
            round(float(target_rot[1]), 4),
            round(float(target_rot[2]), 4),
        ]

        # 8. RG-2 Finger Opening Width (mm)
        # Convert local shank pixel width to estimated mm via pinhole ratio, floored by nominal shank thickness
        px_to_mm = (depth_m / intrinsics.fx) * 1000.0
        local_shank_mm = local_shank_px * px_to_mm
        eff_shank_mm = max(local_shank_mm, nominal_shank_mm)
        # Pre-open fingers with clearance around local shank (compact cap avoids wide linkage retraction)
        gripper_open_mm = float(
            np.clip(eff_shank_mm + PRE_GRASP_CLEARANCE_MM, MIN_GRIPPER_OPEN_MM, MAX_GRIPPER_OPEN_MM)
        )

        return GraspEstimate(
            label=detection.label,
            confidence=detection.confidence,
            pixel_grasp=(round(gu, 1), round(gv, 1)),
            pixel_tip=(round(float(tip_pt[0]), 1), round(float(tip_pt[1]), 1)),
            pixel_tail=(round(float(tail_pt[0]), 1), round(float(tail_pt[1]), 1)),
            yaw_deg=round(gripper_yaw_deg, 1),
            tool_length_px=round(float(tool_length), 1),
            tool_width_px=round(float(local_shank_px), 1),
            camera_coords_m=(round(x_cam, 4), round(y_cam, 4), round(z_cam, 4)),
            robot_approach_pose=approach_pose,
            robot_pick_pose=pick_pose,
            gripper_open_width_mm=round(gripper_open_mm, 1),
            depth_source=depth_source,
            depth_valid_ratio=round(float(depth_valid_ratio), 3),
        )

    @staticmethod
    def _nominal_shank_width_mm(label: str) -> float:
        """Returns nominal tool shank thickness floor (mm) for canonical surgical tools."""
        label_lower = label.lower()
        for k_tool, width_mm in DEFAULT_TOOL_NOMINAL_SHANK_WIDTH_MM.items():
            if k_tool in label_lower:
                return width_mm
        return 0.0

    @staticmethod
    def _recenter_grasp_on_shank(
        mask: np.ndarray,
        grasp_pt: np.ndarray,
        major_axis: np.ndarray,
        minor_axis: np.ndarray,
        fallback_width_px: float,
    ) -> np.ndarray:
        """
        Re-centers grasp_pt transversely along minor_axis onto the midpoint of the
        local mask slice (|s| <= SHANK_RECENTER_SLICE_HALF_PX) so asymmetric handles
        cannot pull the grasp target off the shank centerline.
        """
        h, w = mask.shape[:2]
        gu, gv = float(grasp_pt[0]), float(grasp_pt[1])
        half_roi = max(32, int(math.ceil(fallback_width_px)))
        u1, u2 = max(0, int(round(gu)) - half_roi), min(w, int(round(gu)) + half_roi + 1)
        v1, v2 = max(0, int(round(gv)) - half_roi), min(h, int(round(gv)) + half_roi + 1)
        if u2 <= u1 or v2 <= v1:
            return grasp_pt

        ys, xs = np.nonzero(mask[v1:v2, u1:u2] > 0)
        if len(xs) < SHANK_RECENTER_MIN_PIXELS:
            return grasp_pt

        pts_roi = np.column_stack((xs + u1, ys + v1)).astype(np.float32)
        delta = pts_roi - grasp_pt
        s_vals = np.dot(delta, major_axis)
        band = np.abs(s_vals) <= SHANK_RECENTER_SLICE_HALF_PX
        if np.count_nonzero(band) < SHANK_RECENTER_MIN_PIXELS:
            return grasp_pt

        t_band = np.dot(delta[band], minor_axis)
        t_mid = 0.5 * (float(np.min(t_band)) + float(np.max(t_band)))
        return grasp_pt + t_mid * minor_axis

    @staticmethod
    def _measure_local_shank_width_px(
        mask: np.ndarray,
        grasp_pt: np.ndarray,
        major_axis: np.ndarray,
        minor_axis: np.ndarray,
        fallback_width_px: float,
    ) -> float:
        """
        Measures the tool mask cross-section thickness along minor_axis within a local
        longitudinal band centered at grasp_pt, avoiding handle-ring minAreaRect inflation.
        """
        h, w = mask.shape[:2]
        gu, gv = float(grasp_pt[0]), float(grasp_pt[1])
        half_roi = max(32, int(math.ceil(fallback_width_px)))
        u1, u2 = max(0, int(gu) - half_roi), min(w, int(gu) + half_roi + 1)
        v1, v2 = max(0, int(gv) - half_roi), min(h, int(gv) + half_roi + 1)
        if u2 <= u1 or v2 <= v1:
            return fallback_width_px

        ys, xs = np.nonzero(mask[v1:v2, u1:u2] > 0)
        if len(xs) < 3:
            return fallback_width_px

        pts_roi = np.column_stack((xs + u1, ys + v1)).astype(np.float32)
        delta = pts_roi - grasp_pt
        s_vals = np.dot(delta, major_axis)
        t_vals = np.dot(delta, minor_axis)

        band = np.abs(s_vals) <= 6.0
        if np.count_nonzero(band) < 5:
            band = np.abs(s_vals) <= 12.0
        if np.count_nonzero(band) < 3:
            return fallback_width_px

        s_band = np.round(s_vals[band]).astype(np.int32)
        t_band = t_vals[band]
        station_widths: List[float] = []
        for s_bin in np.unique(s_band):
            t_slice = t_band[s_band == s_bin]
            if len(t_slice) > 0:
                station_widths.append(float(np.max(t_slice) - np.min(t_slice) + 1.0))

        if not station_widths:
            return fallback_width_px

        return max(1.0, float(np.percentile(station_widths, 80)))

    def estimate_all(
        self,
        detections: List[DetectionResult],
        intrinsics: CameraIntrinsics,
        depth_map_m: Optional[np.ndarray] = None,
        camera_base_tcp: Optional[List[float]] = None,
    ) -> List[GraspEstimate]:
        """Calculates grasp parameters for all detections."""
        estimates: List[GraspEstimate] = []
        for det in detections:
            est = self.estimate(det, intrinsics, depth_map_m, camera_base_tcp=camera_base_tcp)
            if est is not None:
                estimates.append(est)
        return estimates

    def _query_masked_patch(
        self,
        depth_map_m: np.ndarray,
        u: int,
        v: int,
        window_size: int = DEPTH_PATCH_WINDOW_PX,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[float], float]:
        """
        Returns (median_depth_m, valid_ratio) inside a local window around (u, v).
        When a tool mask is supplied, restricts depth sampling to the 1-px eroded
        interior mask (falling back to the raw mask if fewer than
        MIN_ERODED_MASK_DEPTH_PIXELS valid pixels remain) to exclude background
        tray pixels and stereo boundary artifacts.
        """
        h, w = depth_map_m.shape[:2]
        half = window_size // 2
        u1, u2 = max(0, u - half), min(w, u + half + 1)
        v1, v2 = max(0, v - half), min(h, v + half + 1)
        if u2 <= u1 or v2 <= v1:
            return None, 0.0

        patch = depth_map_m[v1:v2, u1:u2]
        valid_mask = np.isfinite(patch) & (patch > MIN_VALID_DEPTH_M) & (patch < MAX_VALID_DEPTH_M)

        if mask is not None:
            mask_patch = mask[v1:v2, u1:u2] > 0
            eroded = cv2.erode(mask_patch.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
            eroded_valid = valid_mask & eroded
            if np.count_nonzero(eroded_valid) >= MIN_ERODED_MASK_DEPTH_PIXELS:
                denom = max(1, int(np.count_nonzero(eroded)))
                return float(np.median(patch[eroded_valid])), float(np.count_nonzero(eroded_valid)) / denom

            raw_valid = valid_mask & mask_patch
            denom = max(1, int(np.count_nonzero(mask_patch)))
            if np.count_nonzero(raw_valid) > 0:
                return float(np.median(patch[raw_valid])), float(np.count_nonzero(raw_valid)) / denom
            return None, 0.0

        total_px = max(1, patch.size)
        valid_depths = patch[valid_mask]
        if len(valid_depths) > 0:
            return float(np.median(valid_depths)), float(len(valid_depths)) / total_px
        return None, 0.0

    @staticmethod
    def _fit_tray_plane_depth(
        depth_map_m: np.ndarray,
        mask: Optional[np.ndarray],
        intrinsics: CameraIntrinsics,
        gu: float,
        gv: float,
        tool_half_height_m: float = DEFAULT_TOOL_HALF_HEIGHT_M,
    ) -> Optional[float]:
        """
        Fits a 3D plane (n · P + b = 0) in camera coordinates to valid depth pixels
        in a dilated ring on the matte tray surrounding the tool mask, then intersects
        the grasp-pixel ray with that plane and subtracts tool_half_height_m.

        Because this runs purely in camera coordinates using live tray depth, it
        tolerates arbitrary tray height/tilt changes and does not depend on PolyScope
        TCP Z or calibrated camera height.
        """
        if mask is None:
            return None

        mask_bin = (mask > 0).astype(np.uint8)
        k_inner = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * TRAY_RING_INNER_DILATE_PX + 1, 2 * TRAY_RING_INNER_DILATE_PX + 1),
        )
        k_outer = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * TRAY_RING_OUTER_DILATE_PX + 1, 2 * TRAY_RING_OUTER_DILATE_PX + 1),
        )
        inner = cv2.dilate(mask_bin, k_inner)
        outer = cv2.dilate(mask_bin, k_outer)
        ring = (outer > 0) & (inner == 0)

        valid_ring = ring & np.isfinite(depth_map_m) & (depth_map_m > MIN_VALID_DEPTH_M) & (depth_map_m < MAX_VALID_DEPTH_M)
        vs, us = np.nonzero(valid_ring)
        if len(us) < TRAY_PLANE_MIN_POINTS:
            return None

        # Stride-cap points to keep SVD sub-millisecond on Raspberry Pi 4
        if len(us) > PCA_MAX_MASK_POINTS:
            step = max(1, len(us) // PCA_MAX_MASK_POINTS)
            us = us[::step]
            vs = vs[::step]

        zs = depth_map_m[vs, us].astype(np.float64)
        xs = (us.astype(np.float64) - intrinsics.cx) * zs / intrinsics.fx
        ys = (vs.astype(np.float64) - intrinsics.cy) * zs / intrinsics.fy
        pts = np.column_stack((xs, ys, zs))

        # Pass 1: initial SVD plane fit
        centroid = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
        normal = vt[-1]
        offset = -float(np.dot(normal, centroid))

        # Pass 2: trim outliers (> TRAY_PLANE_INLIER_THRESH_M) from adjacent tools/noise
        residuals = np.abs(pts @ normal + offset)
        inliers = pts[residuals <= TRAY_PLANE_INLIER_THRESH_M]
        if len(inliers) < TRAY_PLANE_MIN_POINTS:
            return None

        centroid = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
        normal = vt[-1]
        offset = -float(np.dot(normal, centroid))

        # Intersect ray P(t) = t * [(gu - cx)/fx, (gv - cy)/fy, 1] with n · P + b = 0
        ray = np.array(
            [(gu - intrinsics.cx) / intrinsics.fx, (gv - intrinsics.cy) / intrinsics.fy, 1.0],
            dtype=np.float64,
        )
        denom = float(np.dot(normal, ray))
        if abs(denom) < TRAY_PLANE_MIN_RAY_DENOM:
            return None

        z_tray = float(-offset / denom)
        z_tool = z_tray - float(tool_half_height_m)
        if not (MIN_VALID_DEPTH_M < z_tool < MAX_VALID_DEPTH_M):
            return None
        return z_tool

    def _resolve_depth(
        self,
        depth_map_m: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        intrinsics: CameraIntrinsics,
        gu: float,
        gv: float,
        tool_half_height_m: float = DEFAULT_TOOL_HALF_HEIGHT_M,
    ) -> Tuple[float, str, float]:
        """
        Resolves grasp optical depth Z_cam using a layered strategy:
          1. Masked stereo median inside the tool mask (validated against live tray plane).
          2. Live 3D tray-plane ray–plane fallback when shiny steel drops out or stereo
             deviates by > TRAY_PLANE_MAX_STEREO_DEV_M from the surrounding tray plane.
          3. Last-resort fallback to self.scan_height_m (logged with WARNING) only when
             no depth map is provided ('none') or both tool and tray have zero depth.
        """
        if depth_map_m is None:
            return self.scan_height_m, "none", 0.0

        u_idx = int(round(gu))
        v_idx = int(round(gv))
        z_stereo, valid_ratio = self._query_masked_patch(
            depth_map_m, u_idx, v_idx, window_size=DEPTH_PATCH_WINDOW_PX, mask=mask
        )
        z_plane = self._fit_tray_plane_depth(
            depth_map_m, mask, intrinsics, gu, gv, tool_half_height_m=tool_half_height_m
        )

        if z_stereo is not None:
            if z_plane is None or abs(z_stereo - z_plane) <= TRAY_PLANE_MAX_STEREO_DEV_M:
                return z_stereo, "stereo", valid_ratio
            logger.warning(
                "Masked stereo depth (%.4f m) deviates > %.0f mm from fitted tray plane (%.4f m); "
                "using tray_plane_fallback.",
                z_stereo,
                TRAY_PLANE_MAX_STEREO_DEV_M * 1000.0,
                z_plane,
            )
            return z_plane, "tray_plane_fallback", valid_ratio

        if z_plane is not None:
            logger.info(
                "Tool depth dropout at (%.1f, %.1f); recovered Z_cam=%.4f m via tray_plane_fallback.",
                gu, gv, z_plane,
            )
            return z_plane, "tray_plane_fallback", valid_ratio

        logger.warning(
            "Both tool mask and surrounding tray ring lack valid depth at (%.1f, %.1f); "
            "falling back to scan_height_m=%.4f m.",
            gu, gv, self.scan_height_m,
        )
        return self.scan_height_m, "fallback_scan_height", 0.0

    def _query_depth(
        self,
        depth_map_m: Optional[np.ndarray],
        u: int,
        v: int,
        window_size: int = DEPTH_PATCH_WINDOW_PX,
        mask: Optional[np.ndarray] = None,
    ) -> float:
        """Queries depth with local median filtering (optionally mask-constrained)."""
        if depth_map_m is None:
            return self.scan_height_m
        z_val, _ = self._query_masked_patch(depth_map_m, u, v, window_size=window_size, mask=mask)
        return z_val if z_val is not None else self.scan_height_m
