#!/usr/bin/env python3
"""
Camera & Light Manipulation Intent Handlers for Scrub-Voice Actuators.

Manages RobotState and OperationalMode transitions for CAMERA_LIGHT commands
and delegates motion execution to src.actuators.control.arm_actions.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.actuators.context import ActuatorContext, OperationalMode, RobotState
from src.actuators.kinematics import (
    CAMERA_DIRECTION_VECTORS,
    CAMERA_TILT_AXES,
    check_tilt_cone,
    compute_camera_tilt,
    compute_camera_translation,
    load_camera_extrinsics,
    load_camera_rotation,
    validate_linear_move,
)
from src.actuators.control.arm_actions import move_camera, reset_camera, tilt_camera
from src.actuators.control.motion_primitives import MissionResult, make_actuator_result

logger = logging.getLogger("actuators.handlers.camera")

DEFAULT_MOVE_DISTANCE_CM = 5.0
MIN_MOVE_DISTANCE_CM = 1.0
MAX_MOVE_DISTANCE_CM = 25.0

DEFAULT_TILT_ANGLE_DEG = 15.0
MIN_TILT_ANGLE_DEG = 1.0
MAX_TILT_ANGLE_DEG = 45.0


def handle_reset_camera(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Moves the arm to the calibrated overhead camera_start_pose and transitions
    the runtime mode to OperationalMode.CAMERA_LIGHT on success.
    """
    slots = command.get("slots", {})
    if isinstance(slots, dict) and len(slots) > 0:
        logger.warning("Rejected reset_camera: unexpected slots %s", list(slots.keys()))
        return make_actuator_result(
            False,
            "reset_camera",
            rejected=True,
            reason="reset_camera takes no slots; expected empty slots object.",
        )

    logger.info("Starting reset_camera execution (transit to camera_start_pose)...")
    context.clear_abort()
    context.transition_to(RobotState.BUSY, task_name="reset_camera")

    cam_kwargs: Dict[str, Any] = {}
    if "speed" in command:
        cam_kwargs["speed"] = float(command["speed"])

    try:
        with context._motion_lock:
            res = reset_camera(context, **cam_kwargs)

        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("reset_camera aborted by emergency state; preserving EMERGENCY lock.")
            return make_actuator_result(
                False,
                "reset_camera",
                error=res.message,
                phase=res.phase,
                elapsed_time_s=res.elapsed_time_s,
            )

        if res.success:
            context.mode = OperationalMode.CAMERA_LIGHT
            context.transition_to(RobotState.IDLE)
            logger.info("Successfully reset camera to camera_start_pose; mode=CAMERA_LIGHT, state=IDLE")
            return make_actuator_result(
                True,
                "reset_camera",
                phase=res.phase,
                message=res.message,
                elapsed_time_s=res.elapsed_time_s,
            )

        context.transition_to(RobotState.FAULT, task_name="reset_camera", error=res.message)
        return make_actuator_result(
            False,
            "reset_camera",
            error=res.message,
            phase=res.phase,
            elapsed_time_s=res.elapsed_time_s,
        )
    except Exception as e:
        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("reset_camera interrupted during EMERGENCY: %s", e)
            return make_actuator_result(False, "reset_camera", error=str(e), phase="aborted")
        context.transition_to(RobotState.FAULT, task_name="reset_camera", error=str(e))
        logger.error("Unexpected exception during reset_camera: %s", e, exc_info=True)
        return make_actuator_result(False, "reset_camera", error=str(e))


def _parse_bounded_float_slot(
    slots: Dict[str, Any],
    key: str,
    *,
    default: float,
    min_val: float,
    max_val: float,
) -> Tuple[Optional[float], Optional[str]]:
    """Extracts and validates a finite numeric slot within [min_val, max_val]."""
    raw = slots.get(key, default)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, f"Invalid {key}: {raw!r}"
    if not math.isfinite(val) or not (min_val <= val <= max_val):
        return None, f"{key}={val} out of range [{min_val}, {max_val}]"
    return val, None


def _execute_camera_jog(
    context: ActuatorContext,
    *,
    intent: str,
    direction: str,
    label: str,
    extra_fields: Dict[str, Any],
    plan_and_validate: Callable[[List[float], List[float]], Tuple[List[float], Optional[str]]],
    execute_fn: Callable[[ActuatorContext, List[float]], MissionResult],
) -> Dict[str, Any]:
    """
    Shared thread-safe lifecycle for CAMERA_LIGHT incremental jogs (move_camera, tilt_camera):
    plans target TCP, validates safety while IDLE, executes interruptible moveL, and updates state.
    """
    try:
        with context._motion_lock:
            current_tcp = context.rtde_r.getActualTCPPose()
            current_q = context.rtde_r.getActualQ()
            target_tcp, rejection = plan_and_validate(current_tcp, current_q)

            if rejection is not None:
                logger.warning("Rejected %s (%s): %s", intent, label, rejection)
                return make_actuator_result(
                    False,
                    intent,
                    rejected=True,
                    reason=rejection,
                    direction=direction,
                    **extra_fields,
                )

            logger.info("Starting %s: %s...", intent, label)
            context.clear_abort()
            context.transition_to(RobotState.BUSY, task_name=f"{intent}_{direction.lower()}")
            res = execute_fn(context, target_tcp)

        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("%s aborted by emergency state; preserving EMERGENCY lock.", intent)
            return make_actuator_result(
                False,
                intent,
                error=res.message,
                direction=direction,
                phase=res.phase,
                elapsed_time_s=res.elapsed_time_s,
                **extra_fields,
            )

        if res.success:
            context.transition_to(RobotState.IDLE)
            return make_actuator_result(
                True,
                intent,
                direction=direction,
                phase=res.phase,
                message=res.message,
                elapsed_time_s=res.elapsed_time_s,
                **extra_fields,
            )

        context.transition_to(RobotState.FAULT, task_name=intent, error=res.message)
        return make_actuator_result(
            False,
            intent,
            error=res.message,
            direction=direction,
            phase=res.phase,
            elapsed_time_s=res.elapsed_time_s,
            **extra_fields,
        )
    except Exception as e:
        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("%s interrupted during EMERGENCY: %s", intent, e)
            return make_actuator_result(False, intent, error=str(e), phase="aborted")
        context.transition_to(RobotState.FAULT, task_name=intent, error=str(e))
        logger.error("Unexpected exception during %s: %s", intent, e, exc_info=True)
        return make_actuator_result(False, intent, error=str(e))


def handle_move_camera(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validates direction/distance slots and linear path safety (3D bounds, IK,
    joint limits, and Jacobian singularity) while IDLE, then executes a fixed-speed moveL jog.
    """
    slots = command.get("slots", {})
    raw_dir = slots.get("direction")
    if not raw_dir:
        return make_actuator_result(
            False, "move_camera", rejected=True, reason="Missing required slot: direction",
        )

    direction = str(raw_dir).strip().upper()
    if direction not in CAMERA_DIRECTION_VECTORS:
        return make_actuator_result(
            False,
            "move_camera",
            rejected=True,
            reason=f"Invalid direction '{direction}'. Allowed: {sorted(CAMERA_DIRECTION_VECTORS)}",
        )

    distance_cm, dist_err = _parse_bounded_float_slot(
        slots,
        "distance_cm",
        default=DEFAULT_MOVE_DISTANCE_CM,
        min_val=MIN_MOVE_DISTANCE_CM,
        max_val=MAX_MOVE_DISTANCE_CM,
    )
    if dist_err is not None or distance_cm is None:
        return make_actuator_result(False, "move_camera", rejected=True, reason=dist_err)

    def _plan(current_tcp: List[float], current_q: List[float]) -> Tuple[List[float], Optional[str]]:
        r_tcp_cam = load_camera_rotation()
        target_tcp = compute_camera_translation(
            current_tcp, direction, distance_cm / 100.0, r_tcp_cam,
        )
        rejection = validate_linear_move(
            current_tcp, target_tcp, current_q, context.rtde_c.getInverseKinematics,
        )
        return target_tcp, rejection

    return _execute_camera_jog(
        context,
        intent="move_camera",
        direction=direction,
        label=f"{direction} {distance_cm:.1f}cm",
        extra_fields={"distance_cm": distance_cm},
        plan_and_validate=_plan,
        execute_fn=move_camera,
    )


def handle_tilt_camera(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validates direction/angle slots, cumulative tilt cone, and SLERP Cartesian path safety
    while IDLE, then pivots the camera around its optical center via moveL.
    """
    slots = command.get("slots", {})
    raw_dir = slots.get("direction")
    if not raw_dir:
        return make_actuator_result(
            False, "tilt_camera", rejected=True, reason="Missing required slot: direction",
        )

    direction = str(raw_dir).strip().upper()
    if direction not in CAMERA_TILT_AXES:
        return make_actuator_result(
            False,
            "tilt_camera",
            rejected=True,
            reason=f"Invalid direction '{direction}'. Allowed: {sorted(CAMERA_TILT_AXES)}",
        )

    angle_deg, angle_err = _parse_bounded_float_slot(
        slots,
        "angle_deg",
        default=DEFAULT_TILT_ANGLE_DEG,
        min_val=MIN_TILT_ANGLE_DEG,
        max_val=MAX_TILT_ANGLE_DEG,
    )
    if angle_err is not None or angle_deg is None:
        return make_actuator_result(False, "tilt_camera", rejected=True, reason=angle_err)

    def _plan(current_tcp: List[float], current_q: List[float]) -> Tuple[List[float], Optional[str]]:
        t_tcp_cam = load_camera_extrinsics()
        target_tcp = compute_camera_tilt(
            current_tcp, direction, math.radians(angle_deg), t_tcp_cam,
        )
        ref_wp = context.waypoints.get("camera_start_pose")
        if isinstance(ref_wp, dict) and "tcp_pose" in ref_wp:
            cone_err = check_tilt_cone(target_tcp, ref_wp["tcp_pose"], t_tcp_cam[:3, :3])
            if cone_err is not None:
                return target_tcp, cone_err

        rejection = validate_linear_move(
            current_tcp, target_tcp, current_q, context.rtde_c.getInverseKinematics,
        )
        return target_tcp, rejection

    return _execute_camera_jog(
        context,
        intent="tilt_camera",
        direction=direction,
        label=f"{direction} {angle_deg:.1f}deg",
        extra_fields={"angle_deg": angle_deg},
        plan_and_validate=_plan,
        execute_fn=tilt_camera,
    )
