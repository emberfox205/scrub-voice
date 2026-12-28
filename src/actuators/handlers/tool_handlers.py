#!/usr/bin/env python3
"""
Tool Handling Intent Pre-Processors for Scrub-Voice Actuators.

Validates canonical tool slots, manages RobotState transitions (BUSY -> IDLE/FAULT),
and delegates motion sequences to src.actuators.control.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from src.actuators.context import ActuatorContext, OperationalMode, RobotState
from src.actuators.control.arm_actions import park_arm
from src.actuators.control.motion_primitives import make_actuator_result
from src.actuators.control.tool_retrieval import ToolRetrievalPipeline

logger = logging.getLogger("actuators.handlers.tool")

VALID_TOOLS = frozenset({"scalpel", "scissors", "forceps", "tweezers"})


def handle_pick_tool(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validates canonical tool_identifier slot, transitions to BUSY, delegates to
    ToolRetrievalPipeline.execute(), and updates context state to IDLE or FAULT.
    """
    slots = command.get("slots", {})
    raw_tool = slots.get("tool_identifier")
    if not raw_tool:
        logger.warning("Rejected pick_tool: missing 'tool_identifier' slot")
        return make_actuator_result(
            False,
            "pick_tool",
            rejected=True,
            reason="Missing required slot: tool_identifier",
        )

    tool = str(raw_tool).strip().lower()
    if tool not in VALID_TOOLS:
        logger.warning("Rejected pick_tool: non-canonical tool '%s'", tool)
        return make_actuator_result(
            False,
            "pick_tool",
            rejected=True,
            reason=f"Unknown tool '{tool}'. Valid tools: {sorted(VALID_TOOLS)}",
        )

    logger.info("Starting pick_tool execution for '%s'...", tool)
    context.clear_abort()
    context.transition_to(RobotState.BUSY, task_name=f"pick_{tool}")

    exec_kwargs: Dict[str, Any] = {}
    for key in ("source", "sim_auto_pull"):
        if key in command:
            exec_kwargs[key] = command[key]
    for key in ("handover_timeout", "speed"):
        if key in command:
            exec_kwargs[key] = float(command[key])

    try:
        with context._motion_lock:
            mission_res = ToolRetrievalPipeline.execute(
                target=tool,
                context=context,
                **exec_kwargs,
            )

        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("pick_tool for '%s' aborted by emergency state; preserving EMERGENCY lock.", tool)
            return make_actuator_result(
                False,
                "pick_tool",
                error=mission_res.message,
                tool=tool,
                phase=mission_res.phase,
                elapsed_time_s=mission_res.elapsed_time_s,
            )

        if mission_res.success:
            context.held_tool = tool
            context.transition_to(RobotState.IDLE)
            logger.info("Successfully executed pick_tool for '%s' (%.2fs)", tool, mission_res.elapsed_time_s)
            return make_actuator_result(
                True,
                "pick_tool",
                tool=tool,
                phase=mission_res.phase,
                message=mission_res.message,
                elapsed_time_s=mission_res.elapsed_time_s,
            )

        context.transition_to(RobotState.FAULT, task_name=f"pick_{tool}", error=mission_res.message)
        logger.error("pick_tool failed for '%s' in phase '%s': %s", tool, mission_res.phase, mission_res.message)
        return make_actuator_result(
            False,
            "pick_tool",
            error=mission_res.message,
            tool=tool,
            phase=mission_res.phase,
            elapsed_time_s=mission_res.elapsed_time_s,
        )

    except Exception as e:
        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("pick_tool for '%s' interrupted during EMERGENCY: %s", tool, e)
            return make_actuator_result(False, "pick_tool", error=str(e), tool=tool, phase="aborted")
        context.transition_to(RobotState.FAULT, task_name=f"pick_{tool}", error=str(e))
        logger.error("Unexpected exception during pick_tool for '%s': %s", tool, e, exc_info=True)
        return make_actuator_result(False, "pick_tool", error=str(e), tool=tool)


def handle_park_arm(context: ActuatorContext, command: Dict[str, Any]) -> Dict[str, Any]:
    """
    Delegates arm parking to pipeline.park_arm().
    Allows recovery from FAULT or EMERGENCY state back to IDLE and clears held_tool.
    """
    logger.info("Starting park_arm execution (recovery/home transit)...")
    context.clear_abort()
    context.transition_to(RobotState.BUSY, task_name="park_arm")

    park_kwargs: Dict[str, Any] = {}
    if "speed" in command:
        park_kwargs["speed"] = float(command["speed"])

    try:
        with context._motion_lock:
            res = park_arm(context, **park_kwargs)

        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("park_arm aborted by emergency state; preserving EMERGENCY lock.")
            return make_actuator_result(
                False,
                "park_arm",
                error=res.message,
                phase=res.phase,
                elapsed_time_s=res.elapsed_time_s,
            )

        if res.success:
            context.held_tool = None
            context.mode = OperationalMode.TOOL_HANDLING
            context.transition_to(RobotState.IDLE)
            logger.info("Successfully parked arm at home pose; state restored to IDLE")
            return make_actuator_result(
                True,
                "park_arm",
                phase=res.phase,
                message=res.message,
                elapsed_time_s=res.elapsed_time_s,
            )

        context.transition_to(RobotState.FAULT, task_name="park_arm", error=res.message)
        return make_actuator_result(
            False,
            "park_arm",
            error=res.message,
            phase=res.phase,
            elapsed_time_s=res.elapsed_time_s,
        )
    except Exception as e:
        if context.state == RobotState.EMERGENCY or context.is_aborted():
            logger.warning("park_arm interrupted during EMERGENCY: %s", e)
            return make_actuator_result(False, "park_arm", error=str(e), phase="aborted")
        context.transition_to(RobotState.FAULT, task_name="park_arm", error=str(e))
        logger.error("Unexpected exception during park_arm: %s", e, exc_info=True)
        return make_actuator_result(False, "park_arm", error=str(e))
