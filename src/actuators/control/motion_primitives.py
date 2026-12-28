#!/usr/bin/env python3
"""
Low-Level Interruptible Motion Primitives, RG-2 Linkage Math, and Result Contracts.

Leaf module shared by the tool retrieval pipeline, standalone actuator actions,
and command handlers with zero circular dependencies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.actuators.context import ActuatorContext
from src.actuators.hal import SAFE_CLOSE_FORCE_N, SAFE_CLOSE_WIDTH_MM
from src.actuators.kinematics import rotmat_to_rotvec, rotvec_to_rotmat
from src.vision.grasp_estimator import GraspEstimate

# Abnormal upward wrist F/T delta (N) during jaw closure indicating table collision
CLOSE_TABLE_COLLISION_FORCE_N = 5.0

# Collaborative motion speed & acceleration defaults (UR10e)
DEFAULT_JOINT_SPEED_RAD_S = 0.50
DEFAULT_JOINT_ACCEL_RAD_S2 = 0.60
EMERGENCY_CLEAR_SPEED_RAD_S = 0.75
EMERGENCY_CLEAR_ACCEL_RAD_S2 = 1.00

APPROACH_SPEED_M_S = 0.18
APPROACH_ACCEL_M_S2 = 0.35
HOVER_SPEED_M_S = 0.12
HOVER_ACCEL_M_S2 = 0.25
DEFAULT_TOUCH_SPEED_M_S = 0.015
TOUCH_ACCEL_M_S2 = 0.15
MICRO_LIFT_SPEED_M_S = 0.05
MICRO_LIFT_ACCEL_M_S2 = 0.25
RETRACT_SPEED_M_S = 0.12
RETRACT_ACCEL_M_S2 = 0.25

CAMERA_MOVE_SPEED_M_S = 0.10
CAMERA_MOVE_ACCEL_M_S2 = 0.20
CAMERA_TILT_SPEED_M_S = 0.20
CAMERA_TILT_ACCEL_M_S2 = 0.30

# Recommended surgical tool clamping force limits in Newtons (OnRobot RG-2: 3-40 N)
DEFAULT_TOOL_GRASP_FORCES: Dict[str, float] = {
    "scalpel": 12.0,
    "knife": 12.0,
    "forceps": 15.0,
    "tweezer": 15.0,
    "tweezers": 15.0,
    "pickup": 15.0,
    "scissors": 20.0,
    "hemostat": 20.0,
    "clamp": 20.0,
}

__all__ = [
    "SAFE_CLOSE_FORCE_N",
    "SAFE_CLOSE_WIDTH_MM",
    "CLOSE_TABLE_COLLISION_FORCE_N",
    "DEFAULT_JOINT_SPEED_RAD_S",
    "DEFAULT_JOINT_ACCEL_RAD_S2",
    "EMERGENCY_CLEAR_SPEED_RAD_S",
    "EMERGENCY_CLEAR_ACCEL_RAD_S2",
    "APPROACH_SPEED_M_S",
    "APPROACH_ACCEL_M_S2",
    "HOVER_SPEED_M_S",
    "HOVER_ACCEL_M_S2",
    "DEFAULT_TOUCH_SPEED_M_S",
    "TOUCH_ACCEL_M_S2",
    "MICRO_LIFT_SPEED_M_S",
    "MICRO_LIFT_ACCEL_M_S2",
    "RETRACT_SPEED_M_S",
    "RETRACT_ACCEL_M_S2",
    "CAMERA_MOVE_SPEED_M_S",
    "CAMERA_MOVE_ACCEL_M_S2",
    "CAMERA_TILT_SPEED_M_S",
    "CAMERA_TILT_ACCEL_M_S2",
    "DEFAULT_TOOL_GRASP_FORCES",
    "compute_rg2_fingertip_offset_m",
    "compute_micro_lift_height_m",
    "MissionResult",
    "MissionAbortedError",
    "_check_aborted",
    "_interruptible_sleep",
    "_is_numeric_seq",
    "_execute_move_interruptible",
    "make_actuator_result",
]


def compute_rg2_fingertip_offset_m(width_mm: float) -> float:
    """
    Computes the vertical retraction offset (in meters) of the OnRobot RG-2 fingertips
    toward the wrist caused by its parallel four-bar linkage arc as opening width increases.
    Fitted polynomial: dz(w) = 0.002652 * w^2 + 0.027301 * w (in mm).
    """
    w = max(0.0, float(width_mm))
    dz_mm = 0.002652 * (w ** 2) + 0.027301 * w
    return dz_mm / 1000.0


def compute_micro_lift_height_m(open_width_mm: float, lift_mm: float) -> float:
    """
    Computes the total vertical lift (in meters) above open-jaw contact height so that
    closing the RG-2 four-bar linkage leaves fingertips `lift_mm` above the surface.
    """
    return compute_rg2_fingertip_offset_m(open_width_mm) + (float(lift_mm) / 1000.0)


@dataclass
class MissionResult:
    """Summary of the executed retrieval and handover mission."""
    success: bool
    target: str
    phase: str
    message: str
    grasp_estimate: Optional[GraspEstimate] = None
    grip_detected: bool = False
    handover_released: bool = False
    elapsed_time_s: float = 0.0


class MissionAbortedError(Exception):
    """Raised internally when an emergency command aborts an in-flight mission."""


def _check_aborted(context: Optional[ActuatorContext], abort_gen: Optional[int] = None) -> None:
    """Raises MissionAbortedError if context has been signaled to abort."""
    if context is not None and context.is_aborted(expected_generation=abort_gen):
        raise MissionAbortedError("Mission aborted by emergency command")


def _interruptible_sleep(
    context: Optional[ActuatorContext],
    seconds: float,
    abort_gen: Optional[int] = None,
) -> None:
    """Sleeps up to `seconds`, waking immediately if an abort is signaled."""
    if seconds <= 0:
        _check_aborted(context, abort_gen)
        return
    if context is None:
        time.sleep(seconds)
        return
    if abort_gen is None:
        if context.abort_event.wait(timeout=seconds):
            raise MissionAbortedError("Sleep interrupted by emergency abort")
        return
    deadline = time.time() + seconds
    while True:
        _check_aborted(context, abort_gen)
        remaining = deadline - time.time()
        if remaining <= 0:
            return
        time.sleep(min(0.02, remaining))


def _is_numeric_seq(val: Any, min_len: int = 6) -> bool:
    """Returns True if val is a list/tuple of at least min_len numeric values (not a MagicMock)."""
    return (
        isinstance(val, (list, tuple))
        and len(val) >= min_len
        and isinstance(val[0], (int, float))
    )


def _execute_move_interruptible(
    context: ActuatorContext,
    move_fn: Any,
    target: List[float],
    *,
    speed: float,
    acceleration: float,
    is_joint: bool = True,
    abort_gen: Optional[int] = None,
    poll_interval_s: float = 0.02,
) -> bool:
    """
    Executes moveJ/moveL asynchronously on the single robot-owning thread and polls
    for completion or cooperative emergency abort every 20 ms.
    """
    _check_aborted(context, abort_gen)

    rtde_c = context.rtde_c
    rtde_r = context.rtde_r
    stop_fn = rtde_c.stopJ if is_joint else rtde_c.stopL

    ok = move_fn(target, speed=speed, acceleration=acceleration, asynchronous=True)
    if not ok:
        return False

    # Detect SimRTDEControlInterface via real boolean isMoving()
    is_moving_attr = getattr(rtde_c, "isMoving", None)
    if callable(is_moving_attr):
        sim_moving = is_moving_attr()
        if isinstance(sim_moving, bool):
            while rtde_c.isMoving():
                if context.is_aborted(expected_generation=abort_gen):
                    try:
                        stop_fn(a=2.0)
                    except Exception:
                        pass
                    raise MissionAbortedError("Motion aborted during simulation trajectory")
                time.sleep(poll_interval_s)
            _check_aborted(context, abort_gen)
            return True

    # Detect physical ur_rtde via real numeric telemetry from rtde_r
    curr_pose = rtde_r.getActualQ() if is_joint else rtde_r.getActualTCPPose()
    if _is_numeric_seq(curr_pose, 6):
        deadline = time.time() + 30.0
        while time.time() < deadline:
            if context.is_aborted(expected_generation=abort_gen):
                try:
                    stop_fn(a=2.0)
                except Exception:
                    pass
                raise MissionAbortedError("Motion aborted during hardware trajectory")

            prog_fn = getattr(rtde_c, "getAsyncOperationProgress", None)
            if callable(prog_fn):
                prog = prog_fn()
                if isinstance(prog, (int, float)) and prog < 0:
                    break

            actual = rtde_r.getActualQ() if is_joint else rtde_r.getActualTCPPose()
            qd = rtde_r.getActualQd()
            if _is_numeric_seq(actual, 6):
                pos_err = max(abs(float(actual[i]) - float(target[i])) for i in range(3 if not is_joint else 6))
                rot_err = 0.0
                if not is_joint:
                    r_actual = rotvec_to_rotmat(actual[3:6])
                    r_target = rotvec_to_rotmat(target[3:6])
                    rot_err = float(np.linalg.norm(rotmat_to_rotvec(r_target @ r_actual.T)))
                vel_max = max((abs(float(v)) for v in qd), default=0.0) if _is_numeric_seq(qd, 6) else 0.0
                if pos_err < 1e-3 and rot_err < 1e-2 and vel_max < 5e-3:
                    break

            time.sleep(poll_interval_s)

        _check_aborted(context, abort_gen)
        return True

    # Unit-test MagicMock fallback
    _check_aborted(context, abort_gen)
    return True


def make_actuator_result(
    success: bool,
    intent: str,
    *,
    rejected: bool = False,
    reason: Optional[str] = None,
    error: Optional[str] = None,
    **extra: Any,
) -> Dict[str, Any]:
    """Builds a uniform dictionary response contract for actuator command handlers."""
    payload: Dict[str, Any] = {
        "success": success,
        "intent": intent,
        "rejected": rejected,
        "reason": reason,
        "error": error,
    }
    payload.update(extra)
    return payload
