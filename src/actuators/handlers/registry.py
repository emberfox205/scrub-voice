#!/usr/bin/env python3
"""
Modular Intent Handler Registry for Scrub-Voice Actuators.

Explicitly maps supported ZeroMQ bus intents to actuator pre-processors
without import-side-effect decorators, enforcing state machine safety gating.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict

from src.actuators.context import ActuatorContext, RobotState
from src.actuators.handlers.camera_handlers import (
    handle_move_camera,
    handle_reset_camera,
    handle_tilt_camera,
)
from src.actuators.handlers.emergency_handlers import handle_clear_emergency, handle_halt_emergency
from src.actuators.handlers.tool_handlers import handle_park_arm, handle_pick_tool
from src.actuators.control.motion_primitives import make_actuator_result

logger = logging.getLogger("actuators.handlers")

HandlerFunc = Callable[[ActuatorContext, Dict[str, Any]], Dict[str, Any]]

ACTUATOR_HANDLERS: Dict[str, HandlerFunc] = {
    "pick_tool": handle_pick_tool,
    "park_arm": handle_park_arm,
    "reset_camera": handle_reset_camera,
    "move_camera": handle_move_camera,
    "tilt_camera": handle_tilt_camera,
    "halt_emergency": handle_halt_emergency,
    "clear_emergency": handle_clear_emergency,
}


def handle_actuator_command(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Applies an incoming NLU command to the robot via registered actuator handlers.
    Enforces status validation, safety gating (IDLE/BUSY/FAULT/EMERGENCY), and error containment.
    """
    if not isinstance(command, dict):
        logger.warning("Rejected non-dict command payload: %s", type(command))
        return make_actuator_result(
            False,
            "unknown",
            rejected=True,
            reason="Malformed command payload",
        )

    intent = str(command.get("intent", "unknown"))
    status = command.get("status", "EXECUTE")
    cmd_id = command.get("command_id", "cmd_unknown")

    if status != "EXECUTE":
        logger.info("Ignoring non-EXECUTE command [%s]: intent=%s, status=%s", cmd_id, intent, status)
        return make_actuator_result(
            False,
            intent,
            rejected=True,
            reason=f"Status '{status}' is not EXECUTE",
        )

    if intent not in ACTUATOR_HANDLERS:
        logger.warning("No actuator handler registered for intent '%s'", intent)
        return make_actuator_result(
            False,
            intent,
            rejected=True,
            reason=f"Unregistered intent '{intent}'",
        )

    can_run, reason = context.can_execute(intent)
    if not can_run:
        logger.warning("Safety gate rejected [%s] intent '%s': %s", cmd_id, intent, reason)
        return make_actuator_result(False, intent, rejected=True, reason=reason)

    handler = ACTUATOR_HANDLERS[intent]
    try:
        logger.info("Dispatching [%s] intent '%s' to actuator handler...", cmd_id, intent)
        return handler(context, command)
    except Exception as e:
        logger.error("Exception in actuator handler for intent '%s': %s", intent, e, exc_info=True)
        context.transition_to(RobotState.FAULT, task_name=intent, error=str(e))
        return make_actuator_result(False, intent, error=str(e))
