#!/usr/bin/env python3
"""
Pure UR10e + RG-2 Kinematics, Camera-Frame Transforms, and Workspace/Singularity Guard.

Zero hardware/simulator dependencies (NumPy + SciPy only) so both physical UR10e
controllers and MuJoCo simulation share a single source of truth.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

logger = logging.getLogger("actuators.kinematics")

DEFAULT_EXTRINSICS_PATH = Path(__file__).resolve().parent / "camera_extrinsics.json"

# Holistic 3D workspace safety envelope (UR10e base frame, meters)
MIN_TCP_Z_M = 0.08
MIN_BASE_XY_RADIUS_M = 0.18
MAX_SHOULDER_REACH_M = 1.15
SHOULDER_ORIGIN_M = np.array([0.0, 0.0, 0.181], dtype=float)

# Joint continuity, joint limits (UR10e + RealSense cable-wrap guard), & SVD singularity thresholds
MAX_JOINT_STEP_RAD = math.radians(45.0)
MAX_CAMERA_TILT_CONE_RAD = math.radians(60.0)
SINGULARITY_WARN_COND = 30.0
SINGULARITY_CRITICAL_COND = 100.0

JOINT_NAMES: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
JOINT_LIMITS_RAD: Tuple[Tuple[float, float], ...] = (
    (-6.10, 6.10),
    (-6.10, 6.10),
    (-3.05, 3.05),          # Matches scene.xml elbow size3_limited (±pi) with margin
    (-6.10, 6.10),
    (-6.10, 6.10),
    (-math.pi, math.pi),    # RealSense USB-C cable-wrap guard on wrist_3
)

# OpenCV / RealSense optical axes (+X right, +Y down, +Z forward)
CAMERA_DIRECTION_VECTORS: Dict[str, np.ndarray] = {
    "LEFT": np.array([-1.0, 0.0, 0.0], dtype=float),
    "RIGHT": np.array([1.0, 0.0, 0.0], dtype=float),
    "UP": np.array([0.0, -1.0, 0.0], dtype=float),
    "DOWN": np.array([0.0, 1.0, 0.0], dtype=float),
    "FORWARD": np.array([0.0, 0.0, 1.0], dtype=float),
    "BACKWARD": np.array([0.0, 0.0, -1.0], dtype=float),
}

# Signed unit rotation axes in OpenCV camera coordinates (+X right, +Y down, +Z forward)
# Right-hand rule: +X rotates +Z toward -Y (UP); +Y rotates +Z toward +X (RIGHT)
CAMERA_TILT_AXES: Dict[str, np.ndarray] = {
    "UP": np.array([1.0, 0.0, 0.0], dtype=float),
    "DOWN": np.array([-1.0, 0.0, 0.0], dtype=float),
    "RIGHT": np.array([0.0, 1.0, 0.0], dtype=float),
    "LEFT": np.array([0.0, -1.0, 0.0], dtype=float),
}


# ---------------------------------------------------------------------------
# Spatial Transformation & UR10e + RG-2 Forward Kinematics / Jacobian
# ---------------------------------------------------------------------------

def rotvec_to_rotmat(r: np.ndarray | Sequence[float]) -> np.ndarray:
    """Converts a 3D axis-angle rotation vector (radians) to a 3x3 rotation matrix."""
    return R.from_rotvec(r).as_matrix()


def rotmat_to_rotvec(rot_mat: np.ndarray) -> np.ndarray:
    """Converts a 3x3 rotation matrix to a 3D axis-angle rotation vector (radians)."""
    return R.from_matrix(rot_mat).as_rotvec()


def pose_trans(p_from: List[float], p_offset: List[float]) -> List[float]:
    """
    Computes the spatial transformation T_result = T_from * T_offset,
    matching the exact specification of URScript / ur_rtde `poseTrans`.
    Both p_from and p_offset are [X, Y, Z, Rx, Ry, Rz] (p_offset can also be [X, Y, Z]).
    """
    if len(p_from) != 6:
        raise ValueError(f"p_from must have 6 elements, got {len(p_from)}")

    p1 = np.array(p_from[:3], dtype=float)
    rot1 = R.from_rotvec(p_from[3:6])

    p_off = list(p_offset)
    if len(p_off) == 3:
        p_off = p_off + [0.0, 0.0, 0.0]
    elif len(p_off) != 6:
        raise ValueError(f"p_offset must have 3 or 6 elements, got {len(p_offset)}")

    p2 = np.array(p_off[:3], dtype=float)
    rot2 = R.from_rotvec(p_off[3:6])

    p_res = p1 + rot1.apply(p2)
    rot_res = rot1 * rot2
    r_res = rot_res.as_rotvec()

    return [float(x) for x in np.concatenate([p_res, r_res])]


def _quat_to_mat(q: Tuple[float, float, float, float] | List[float]) -> np.ndarray:
    """Converts MuJoCo quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def _analytical_hand_link_pose(q: np.ndarray | Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes forward kinematics (pos, rotmat) of hand_link in UR-10e base frame
    matching scene.xml definitions.
    """
    def rotz(th: float) -> np.ndarray:
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def roty(th: float) -> np.ndarray:
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    # Base: rotated 180 deg around Z
    t_mat = np.eye(4)
    t_mat[:3, :3] = np.diag([-1.0, -1.0, 1.0])

    # Shoulder link: pos [0, 0, 0.181], joint shoulder_pan_joint around Z
    t_shoulder = np.eye(4)
    t_shoulder[:3, 3] = [0.0, 0.0, 0.181]
    t_shoulder[:3, :3] = rotz(float(q[0]))
    t_mat = t_mat @ t_shoulder

    # Upper arm: pos [0, 0.176, 0], quat [1, 0, 1, 0] (90 deg about Y), joint shoulder_lift_joint around Y
    r_u = _quat_to_mat([1.0 / math.sqrt(2.0), 0.0, 1.0 / math.sqrt(2.0), 0.0])
    t_upper = np.eye(4)
    t_upper[:3, 3] = [0.0, 0.176, 0.0]
    t_upper[:3, :3] = r_u @ roty(float(q[1]))
    t_mat = t_mat @ t_upper

    # Forearm: pos [0, -0.137, 0.613], joint elbow_joint around Y
    t_forearm = np.eye(4)
    t_forearm[:3, 3] = [0.0, -0.137, 0.613]
    t_forearm[:3, :3] = roty(float(q[2]))
    t_mat = t_mat @ t_forearm

    # Wrist 1: pos [0, 0, 0.571], quat [1, 0, 1, 0] (90 deg about Y), joint wrist_1_joint around Y
    r_w1 = _quat_to_mat([1.0 / math.sqrt(2.0), 0.0, 1.0 / math.sqrt(2.0), 0.0])
    t_w1 = np.eye(4)
    t_w1[:3, 3] = [0.0, 0.0, 0.571]
    t_w1[:3, :3] = r_w1 @ roty(float(q[3]))
    t_mat = t_mat @ t_w1

    # Wrist 2: pos [0, 0.135, 0], joint wrist_2_joint around Z
    t_w2 = np.eye(4)
    t_w2[:3, 3] = [0.0, 0.135, 0.0]
    t_w2[:3, :3] = rotz(float(q[4]))
    t_mat = t_mat @ t_w2

    # Wrist 3: pos [0, 0, 0.12], joint wrist_3_joint around Y
    t_w3 = np.eye(4)
    t_w3[:3, 3] = [0.0, 0.0, 0.12]
    t_w3[:3, :3] = roty(float(q[5]))
    t_mat = t_mat @ t_w3

    # Hand link: pos [0, 0.1168, 0] + [0.007, 0, 0] in adapter frame = [0.0, 0.1238, 0.0] in wrist_3
    r_hand = _quat_to_mat([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    t_hand = np.eye(4)
    t_hand[:3, 3] = [0.0, 0.1238, 0.0]
    t_hand[:3, :3] = r_hand
    t_mat = t_mat @ t_hand

    return t_mat[:3, 3], t_mat[:3, :3]


def ur10e_rg2_fk(q: np.ndarray | Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Computes forward kinematics (TCP pos, TCP rotmat) along the UR-10e + RG-2 tree."""
    p_hand, r_hand = _analytical_hand_link_pose(q)
    t_hand = np.eye(4)
    t_hand[:3, 3] = p_hand
    t_hand[:3, :3] = r_hand

    t_tcp = np.eye(4)
    t_tcp[:3, 3] = [0.2131, -0.00195, 0.00451]
    t_tcp[:3, :3] = np.array([
        [-0.00131, 0.00319, 0.99999],
        [-0.99999, -0.00355, -0.00130],
        [0.00354, -0.99999, 0.00319],
    ])
    t_mat = t_hand @ t_tcp

    return t_mat[:3, 3], t_mat[:3, :3]


def ur10e_rg2_jacobian(q: np.ndarray | Sequence[float]) -> np.ndarray:
    """Computes the 6x6 TCP site Jacobian for arm joints via central differences."""
    eps = 1e-6
    jacp = np.zeros((3, 6))
    jacr = np.zeros((3, 6))
    for i in range(6):
        qp = np.array(q, dtype=float)
        qp[i] += eps
        qm = np.array(q, dtype=float)
        qm[i] -= eps
        pp, rp = ur10e_rg2_fk(qp)
        pm, rm = ur10e_rg2_fk(qm)
        jacp[:, i] = (pp - pm) / (2.0 * eps)
        jacr[:, i] = R.from_matrix(rp @ rm.T).as_rotvec() / (2.0 * eps)
    return np.vstack([jacp, jacr])


# ---------------------------------------------------------------------------
# Camera-Frame Transforms & Workspace / Singularity Pre-Flight Gate
# ---------------------------------------------------------------------------

def load_camera_extrinsics(extrinsics_path: Optional[Path] = None) -> np.ndarray:
    """Loads the 4x4 TCP-to-camera SE(3) transform from camera_extrinsics.json (orthonormalized)."""
    path = Path(extrinsics_path or DEFAULT_EXTRINSICS_PATH)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t_mat = np.array(data["hand_eye_transform_tcp_to_cam"]["matrix_4x4"], dtype=float)
    t_mat[:3, :3] = R.from_matrix(t_mat[:3, :3]).as_matrix()
    return t_mat


def load_camera_rotation(extrinsics_path: Optional[Path] = None) -> np.ndarray:
    """Loads the 3x3 TCP-to-camera rotation matrix from camera_extrinsics.json."""
    return load_camera_extrinsics(extrinsics_path)[:3, :3].copy()


def _invert_se3(t_mat: np.ndarray) -> np.ndarray:
    """Computes the exact analytical inverse of a 4x4 SE(3) homogeneous transform."""
    r_inv = t_mat[:3, :3].T
    t_inv = np.eye(4, dtype=float)
    t_inv[:3, :3] = r_inv
    t_inv[:3, 3] = -(r_inv @ t_mat[:3, 3])
    return t_inv


def compute_camera_translation(
    current_tcp: Sequence[float],
    direction: str,
    distance_m: float,
    r_tcp_cam: np.ndarray,
) -> List[float]:
    """
    Computes target TCP pose [X, Y, Z, Rx, Ry, Rz] for a pure linear translation
    along a canonical camera-frame axis, keeping TCP orientation unchanged.
    """
    unit_cam = CAMERA_DIRECTION_VECTORS[direction.upper()]
    r_base_tcp = rotvec_to_rotmat(current_tcp[3:6])
    delta_base = (r_base_tcp @ r_tcp_cam) @ (unit_cam * float(distance_m))
    target_pos = np.array(current_tcp[:3], dtype=float) + delta_base
    return [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])] + [
        float(v) for v in current_tcp[3:6]
    ]


def compute_camera_tilt(
    current_tcp: Sequence[float],
    direction: str,
    angle_rad: float,
    t_tcp_cam: np.ndarray,
) -> List[float]:
    """
    Computes target TCP pose [X, Y, Z, Rx, Ry, Rz] for an intrinsic pitch/yaw
    rotation pivoted around the camera optical center (preserving camera origin).
    """
    axis_cam = CAMERA_TILT_AXES[direction.upper()]

    t_base_tcp = np.eye(4, dtype=float)
    t_base_tcp[:3, :3] = rotvec_to_rotmat(current_tcp[3:6])
    t_base_tcp[:3, 3] = np.asarray(current_tcp[:3], dtype=float)

    t_base_cam = t_base_tcp @ t_tcp_cam
    r_delta = R.from_rotvec(axis_cam * float(angle_rad)).as_matrix()

    t_base_cam_new = np.eye(4, dtype=float)
    t_base_cam_new[:3, :3] = t_base_cam[:3, :3] @ r_delta
    t_base_cam_new[:3, 3] = t_base_cam[:3, 3]

    t_base_tcp_new = t_base_cam_new @ _invert_se3(t_tcp_cam)
    rot_vec = rotmat_to_rotvec(t_base_tcp_new[:3, :3])
    return [
        float(t_base_tcp_new[0, 3]),
        float(t_base_tcp_new[1, 3]),
        float(t_base_tcp_new[2, 3]),
        float(rot_vec[0]),
        float(rot_vec[1]),
        float(rot_vec[2]),
    ]


def check_joint_limits(q: Sequence[float]) -> Optional[str]:
    """Validates a 6-DoF joint configuration against UR10e and cable-wrap limits."""
    for name, val, (lo, hi) in zip(JOINT_NAMES, q, JOINT_LIMITS_RAD):
        v = float(val)
        if v < lo or v > hi:
            return (
                f"Joint '{name}'={math.degrees(v):.1f} deg exceeds safe limit "
                f"[{math.degrees(lo):.0f}, {math.degrees(hi):.0f}] deg."
            )
    return None


def check_tilt_cone(
    target_tcp: Sequence[float],
    reference_tcp: Sequence[float],
    r_tcp_cam: np.ndarray,
    max_cone_rad: float = MAX_CAMERA_TILT_CONE_RAD,
) -> Optional[str]:
    """
    Validates that the target camera optical axis (+Z) stays within `max_cone_rad`
    of the reference camera optical axis (typically `camera_start_pose`).
    """
    z_target = (rotvec_to_rotmat(target_tcp[3:6]) @ r_tcp_cam)[:, 2]
    z_ref = (rotvec_to_rotmat(reference_tcp[3:6]) @ r_tcp_cam)[:, 2]
    cos_ang = float(np.clip(np.dot(z_target, z_ref), -1.0, 1.0))
    cone_rad = math.acos(cos_ang)
    if cone_rad > max_cone_rad:
        return (
            f"Cumulative camera tilt ({math.degrees(cone_rad):.1f} deg) exceeds "
            f"safe tilt cone limit ({math.degrees(max_cone_rad):.0f} deg from camera_start_pose)."
        )
    return None


def jacobian_condition_number(q: np.ndarray | Sequence[float]) -> float:
    """Returns Jacobian condition number sigma_max / (sigma_min + 1e-9)."""
    s = np.linalg.svd(ur10e_rg2_jacobian(q), compute_uv=False)
    return float(s[0] / (s[-1] + 1e-9))


def check_workspace_bounds(pos: Sequence[float]) -> Optional[str]:
    """Validates a 3D TCP position against holistic UR10e workspace safety bounds."""
    p = np.asarray(pos[:3], dtype=float)
    if p[2] < MIN_TCP_Z_M:
        return f"Target Z={p[2]:.3f}m violates safety floor (Z_min={MIN_TCP_Z_M:.2f}m)."

    r_xy = float(math.hypot(p[0], p[1]))
    if r_xy < MIN_BASE_XY_RADIUS_M:
        return (
            f"Target base radius {r_xy:.3f}m enters inner base/shoulder exclusion zone "
            f"(min={MIN_BASE_XY_RADIUS_M:.2f}m)."
        )

    r_shoulder = float(np.linalg.norm(p - SHOULDER_ORIGIN_M))
    if r_shoulder > MAX_SHOULDER_REACH_M:
        return (
            f"Target shoulder reach {r_shoulder:.3f}m exceeds safe reach limit "
            f"(max={MAX_SHOULDER_REACH_M:.2f}m)."
        )

    return None


def validate_linear_move(
    current_tcp: Sequence[float],
    target_tcp: Sequence[float],
    current_q: Sequence[float],
    ik_fn: Callable[..., List[float]],
    steps: int = 5,
) -> Optional[str]:
    """
    Samples a Cartesian moveL segment (linear XYZ + SLERP orientation) from
    current_tcp to target_tcp and checks:
      1. Holistic 3D workspace bounds
      2. Continuous IK reachability and joint-step limit (<= 45 deg)
      3. UR10e joint and wrist_3 cable-wrap limits
      4. Jacobian SVD singularity condition number (warn >= 30, reject >= 100)

    Returns None if safe to execute, or a human-readable rejection reason.
    """
    p0 = np.asarray(current_tcp[:3], dtype=float)
    p1 = np.asarray(target_tcp[:3], dtype=float)
    r0_mat = rotvec_to_rotmat(current_tcp[3:6])
    r1_mat = rotvec_to_rotmat(target_tcp[3:6])
    rot_angle = float(np.linalg.norm(rotmat_to_rotvec(r1_mat @ r0_mat.T)))
    slerp = (
        Slerp([0.0, 1.0], R.from_matrix([r0_mat, r1_mat]))
        if rot_angle > 1e-9
        else None
    )
    const_rot = [float(v) for v in target_tcp[3:6]]
    q_prev = np.asarray(current_q, dtype=float)

    for i in range(1, steps + 1):
        alpha = i / float(steps)
        p_t = p0 + alpha * (p1 - p0)

        bound_err = check_workspace_bounds(p_t)
        if bound_err is not None:
            return bound_err

        rot_t = (
            [float(v) for v in slerp([alpha]).as_rotvec()[0]]
            if slerp is not None
            else const_rot
        )
        pose_t = [float(p_t[0]), float(p_t[1]), float(p_t[2])] + rot_t
        q_next_list = ik_fn(pose_t, qnear=q_prev.tolist())
        if not q_next_list or len(q_next_list) != 6:
            return f"Target linear path unreachable by IK at step {i}/{steps}."

        q_next = np.asarray(q_next_list, dtype=float)
        max_dq = float(np.max(np.abs(q_next - q_prev)))
        if max_dq > MAX_JOINT_STEP_RAD:
            return (
                f"Excessive joint jump ({math.degrees(max_dq):.1f} deg > "
                f"{math.degrees(MAX_JOINT_STEP_RAD):.0f} deg) along linear path."
            )

        joint_err = check_joint_limits(q_next)
        if joint_err is not None:
            return joint_err

        cond = jacobian_condition_number(q_next)
        if cond >= SINGULARITY_CRITICAL_COND:
            return (
                f"Critical singularity detected along path "
                f"(cond(J)={cond:.1f} >= {SINGULARITY_CRITICAL_COND:.0f})."
            )
        if cond >= SINGULARITY_WARN_COND:
            logger.warning(
                "Approaching singularity along linear path (step %d/%d, cond(J)=%.1f)",
                i, steps, cond,
            )

        q_prev = q_next

    return None
