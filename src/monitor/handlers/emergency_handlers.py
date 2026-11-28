"""
Emergency Intent Pre-Processors for Scrub-Voice Monitor.
Delegates halt_emergency and clear_emergency state transitions to MonitorState.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from src.monitor.state import MonitorState

logger = logging.getLogger("monitor.handlers.emergency")


def handle_halt_emergency(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Activates surgical emergency halt interlock flag (actuator telemetry remains decoupled)."""
    state.set_emergency(True)
    logger.critical("EMERGENCY INTERLOCK ACTIVATED: Emergency halt engaged!")
    return state


def handle_clear_emergency(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Keeps surgical emergency interlock engaged while arm evacuates to safe pose."""
    state.set_emergency(True)
    logger.warning("EMERGENCY CLEAR: Evacuating to safe pose; emergency interlock remains engaged.")
    return state
