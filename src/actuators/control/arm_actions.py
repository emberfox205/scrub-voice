#!/usr/bin/env python3
"""
Standalone Actuator Motion Actions (Park, Camera Jog/Reset, Emergency Halt/Clear).

Each action executes via the interruptible motion primitives in `src.actuators.control.motion_primitives`
and returns a uniform `MissionResult` contract.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, List, Optional, Tuple

from src.actuators.context import ActuatorContext
from src.actuators.control.motion_primitives import (
    CAMERA_MOVE_ACCEL_M_S2,
    CAMERA_MOVE_SPEED_M_S,
    CAMERA_TILT_ACCEL_M_S2,
    CAMERA_TILT_SPEED_M_S,
    DEFAULT_JOINT_ACCEL_RAD_S2,
    DEFAULT_JOINT_SPEED_RAD_S,
    EMERGENCY_CLEAR_ACCEL_RAD_S2,
    EMERGENCY_CLEAR_SPEED_RAD_S,
    MissionAbortedError,
    MissionResult,
    _execute_move_interruptible,
)

logger = logging.getLogger("actuators.control.arm_actions")

__all__ = [
    "park_arm",
    "reset_camera",
    "move_camera",
    "tilt_camera",
    "halt_emergency",
    "clear_emergency",
]


def _run_action(
    *,
    action_name: str,
    target: str,
    fn: Callable[[], Tuple[bool, str, str]],
) -> MissionResult:
    """
    Executes a standalone actuator action with uniform timing, abort handling,
    and exception containment. `fn()` returns `(success, phase, message)`.
    """
    start_time = time.time()
    try:
        success, phase, message = fn()
        return MissionResult(
            success=success,
            target=target,
            phase=phase,
            message=message,
            elapsed_time_s=time.time() - start_time,
        )
    except MissionAbortedError as e:
        logger.warning("%s aborted: %s", action_name, e)
        return MissionResult(
            success=False,
            target=target,
            phase="aborted",
            message=str(e),
            elapsed_time_s=time.time() - start_time,
        )
    except Exception as e:
        logger.error("%s failed: %s", action_name, e, exc_info=True)
        return MissionResult(
            success=False,
            target=target,
            phase=action_name,
            message=str(e),
            elapsed_time_s=time.time() - start_time,
        )


def park_arm(context: ActuatorContext, speed: float = DEFAULT_JOINT_SPEED_RAD_S) -> MissionResult:
    """Moves arm in joint space to calibrated home pose and closes gripper fingers."""
    def _do() -> Tuple[bool, str, str]:
        home_joints = context.waypoints["home_pose"]["joints_rad"]
        _execute_move_interruptible(
            context,
            context.rtde_c.moveJ,
            home_joints,
            speed=float(speed),
            acceleration=DEFAULT_JOINT_ACCEL_RAD_S2,
            is_joint=True,
        )
        context.gripper.safe_close()
        return True, "completed", "Arm parked at home pose; gripper safely closed."

    return _run_action(action_name="park_arm", target="arm", fn=_do)


def reset_camera(context: ActuatorContext, speed: float = DEFAULT_JOINT_SPEED_RAD_S) -> MissionResult:
    """Moves arm in joint space to the calibrated overhead camera_start_pose."""
    def _do() -> Tuple[bool, str, str]:
        cam_pose = context.waypoints.get("camera_start_pose")
        if not isinstance(cam_pose, dict) or "joints_rad" not in cam_pose:
            return (
                False,
                "reset_camera",
                "Missing or malformed 'camera_start_pose' in waypoints.json",
            )

        _execute_move_interruptible(
            context,
            context.rtde_c.moveJ,
            cam_pose["joints_rad"],
            speed=float(speed),
            acceleration=DEFAULT_JOINT_ACCEL_RAD_S2,
            is_joint=True,
        )
        context.gripper.safe_close()
        return True, "completed", "Camera reset to overhead camera_start_pose; gripper safely closed."

    return _run_action(action_name="reset_camera", target="camera", fn=_do)


def move_camera(context: ActuatorContext, target_tcp: List[float]) -> MissionResult:
    """Executes an interruptible linear camera jog (moveL) at fixed collaborative speed."""
    def _do() -> Tuple[bool, str, str]:
        ok = _execute_move_interruptible(
            context,
            context.rtde_c.moveL,
            target_tcp,
            speed=CAMERA_MOVE_SPEED_M_S,
            acceleration=CAMERA_MOVE_ACCEL_M_S2,
            is_joint=False,
        )
        if not ok:
            return False, "move_camera", "moveL returned False during camera jog."
        return True, "completed", "Camera linear jog completed."

    return _run_action(action_name="move_camera", target="camera", fn=_do)


def tilt_camera(
    context: ActuatorContext,
    target_tcp: List[float],
    speed: float = CAMERA_TILT_SPEED_M_S,
    acceleration: float = CAMERA_TILT_ACCEL_M_S2,
) -> MissionResult:
    """Executes an interruptible camera pitch/yaw tilt (moveL) pivoted at the camera optical center."""
    def _do() -> Tuple[bool, str, str]:
        ok = _execute_move_interruptible(
            context,
            context.rtde_c.moveL,
            target_tcp,
            speed=float(speed),
            acceleration=float(acceleration),
            is_joint=False,
        )
        if not ok:
            return False, "tilt_camera", "moveL returned False during camera tilt."
        return True, "completed", "Camera angular tilt completed."

    return _run_action(action_name="tilt_camera", target="camera", fn=_do)


def halt_emergency(context: ActuatorContext) -> MissionResult:
    """Stops active robot motion immediately and locks current joint position in place."""
    def _do() -> Tuple[bool, str, str]:
        with context._motion_lock:
            try:
                context.rtde_c.stopJ(a=2.0)
            except Exception:
                context.rtde_c.stopL(a=2.0)
        return True, "halted", "Emergency halt executed; robot locked in EMERGENCY state."

    return _run_action(action_name="halt_emergency", target="arm", fn=_do)


def clear_emergency(
    context: ActuatorContext,
    speed: float = EMERGENCY_CLEAR_SPEED_RAD_S,
    abort_gen: Optional[int] = None,
) -> MissionResult:
    """
    Moves arm to emergency_clear_pose (falling back to home_pose) while keeping
    RobotState.EMERGENCY engaged. Preserves gripper state so held tools are not dropped.
    """
    def _do() -> Tuple[bool, str, str]:
        with context._motion_lock:
            safe_pose = context.get_safe_clear_pose()
            ok = _execute_move_interruptible(
                context,
                context.rtde_c.moveJ,
                safe_pose["joints_rad"],
                speed=float(speed),
                acceleration=EMERGENCY_CLEAR_ACCEL_RAD_S2,
                is_joint=True,
                abort_gen=abort_gen,
            )
        if not ok:
            return False, "clear_emergency", "Safe-pose moveJ failed."
        return (
            True,
            "cleared",
            "Arm moved to safe pose; robot remains locked in EMERGENCY state.",
        )

    return _run_action(action_name="clear_emergency", target="arm", fn=_do)
