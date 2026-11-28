"""
Tool Handling Intent Pre-Processors for Scrub-Voice Monitor.
Validates tool_identifier slots and delegates held_tool tracking to MonitorState.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from src.monitor.state import MonitorState

logger = logging.getLogger("monitor.handlers.tool")


def handle_pick_tool(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Updates held surgical tool identifier. Robot telemetry remains decoupled from command dispatch."""
    slots = command.get("slots", {})
    tool_id = slots.get("tool_identifier")
    if tool_id is not None:
        if state.set_held_tool(str(tool_id)):
            logger.info("Held tool updated to: %s (actuator telemetry decoupled)", state.held_tool)
        else:
            logger.warning("Rejected invalid tool_identifier: %r", tool_id)
    return state


def handle_park_arm(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Clears held tool and disengages software emergency interlock on return to IDLE."""
    state.set_held_tool(None)
    state.set_emergency(False)
    logger.info("Arm parked; held tool and emergency interlock cleared.")
    return state
