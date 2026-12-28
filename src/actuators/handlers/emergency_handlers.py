#!/usr/bin/env python3
"""
Emergency Intent Pre-Processors for Scrub-Voice Actuators.

Handles halt_emergency (immediate stop & lock in place) and clear_emergency
(evacuate arm to safe pose while remaining locked in RobotState.EMERGENCY).
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from src.actuators.context import ActuatorContext, RobotState
from src.actuators.control.arm_actions import clear_emergency, halt_emergency
from src.actuators.control.motion_primitives import make_actuator_result

logger = logging.getLogger("actuators.handlers.emergency")


def handle_halt_emergency(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Signals immediate abort, stops robot motion in place, and locks state in EMERGENCY.
    """
    context.trigger_abort()
    context.transition_to(RobotState.EMERGENCY, error="Emergency halt engaged")

    res = halt_emergency(context)
    context.transition_to(RobotState.EMERGENCY, error="Emergency halt engaged")

    if res.success:
        logger.critical("EMERGENCY HALT executed: robot stopped and locked in EMERGENCY state.")
        return make_actuator_result(
            True,
            "halt_emergency",
            phase=res.phase,
            message=res.message,
            elapsed_time_s=res.elapsed_time_s,
        )

    logger.error("EMERGENCY HALT encountered error (state kept EMERGENCY): %s", res.message)
    return make_actuator_result(
        False,
        "halt_emergency",
        error=res.message,
        phase=res.phase,
        elapsed_time_s=res.elapsed_time_s,
    )


def handle_clear_emergency(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Signals abort of any active mission, evacuates the arm to the safe pose
    (emergency_clear_pose or home_pose fallback), and keeps RobotState.EMERGENCY.
    """
    gen = context.trigger_abort()
    context.transition_to(RobotState.EMERGENCY, error="Emergency area clear engaged")

    clear_kwargs: Dict[str, Any] = {"abort_gen": gen}
    if "speed" in command:
        clear_kwargs["speed"] = float(command["speed"])

    res = clear_emergency(context, **clear_kwargs)
    # Always remain locked in EMERGENCY; park_arm is required to return to IDLE
    context.transition_to(RobotState.EMERGENCY, error="Emergency area clear engaged")

    if res.success:
        logger.warning("EMERGENCY CLEAR executed: arm moved to safe pose; robot remains in EMERGENCY state.")
        return make_actuator_result(
            True,
            "clear_emergency",
            phase=res.phase,
            message=res.message,
            elapsed_time_s=res.elapsed_time_s,
        )

    logger.error("EMERGENCY CLEAR failed or aborted (state kept EMERGENCY): %s", res.message)
    return make_actuator_result(
        False,
        "clear_emergency",
        error=res.message,
        phase=res.phase,
        elapsed_time_s=res.elapsed_time_s,
    )
