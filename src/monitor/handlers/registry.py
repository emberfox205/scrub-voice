"""
Modular Intent Handler Registry for Scrub-Voice Monitor.
Explicitly maps canonical NLU intents to pre-processor functions without import side effects.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict

from src.monitor.handlers.emergency_handlers import handle_clear_emergency, handle_halt_emergency
from src.monitor.handlers.event_handlers import handle_log_event
from src.monitor.handlers.scan_handlers import (
    handle_close_scan,
    handle_navigate_slice,
    handle_open_scan,
    handle_zoom_display,
)
from src.monitor.handlers.tool_handlers import handle_park_arm, handle_pick_tool
from src.monitor.state import MonitorState

logger = logging.getLogger("monitor.handlers")

HandlerFunc = Callable[[MonitorState, Dict[str, Any]], MonitorState]

HANDLERS: Dict[str, HandlerFunc] = {
    "open_scan": handle_open_scan,
    "close_scan": handle_close_scan,
    "zoom_display": handle_zoom_display,
    "navigate_slice": handle_navigate_slice,
    "log_event": handle_log_event,
    "halt_emergency": handle_halt_emergency,
    "clear_emergency": handle_clear_emergency,
    "pick_tool": handle_pick_tool,
    "park_arm": handle_park_arm,
}


def handle_command(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """
    Applies an incoming NLU command to the given state using registered handlers.
    Updates metadata (last_command, last_updated) and handles unhandled intents safely.
    Uses state's internal lock if available to ensure thread-safe mutation.
    """
    if not isinstance(command, dict):
        logger.warning("Rejected non-dict command payload: %s", type(command))
        return state

    lock = getattr(state, "_lock", None)
    if lock is not None:
        with lock:
            return _apply_command(state, command)
    return _apply_command(state, command)


def _apply_command(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    intent = command.get("intent", "unknown")
    status = command.get("status", "EXECUTE")

    if status == "EXECUTE" and intent in HANDLERS:
        handler = HANDLERS[intent]
        try:
            state = handler(state, command)
        except Exception as e:
            logger.error("Error executing handler for intent '%s': %s", intent, e, exc_info=True)
    elif status != "EXECUTE":
        logger.info("Ignoring non-EXECUTE status command: intent=%s, status=%s", intent, status)
    else:
        logger.debug("No custom handler registered for intent '%s'", intent)

    state.last_command = command
    state.last_updated = time.time()
    return state
