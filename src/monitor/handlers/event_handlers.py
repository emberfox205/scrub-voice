"""
Event and EMR Audit Logging Intent Pre-Processor for Scrub-Voice Monitor.
Validates log_event slots and delegates persistence to MonitorState.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

from src.monitor.state import MonitorState

logger = logging.getLogger("monitor.handlers.event")


def handle_log_event(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Validates event_name/comment slots and records a surgical milestone on MonitorState."""
    slots = command.get("slots", {})
    raw_event = slots.get("event_name")
    if raw_event is None or not str(raw_event).strip():
        logger.warning("Rejected log_event with missing/empty event_name: %r", raw_event)
        return state

    raw_comment = slots.get("comment")
    comment = str(raw_comment).strip() if raw_comment is not None else ""
    cmd_id = str(command.get("command_id", "cmd_manual"))
    timestamp = float(command.get("timestamp", time.time()))

    if state.record_milestone(str(raw_event), comment=comment, command_id=cmd_id, timestamp=timestamp):
        logger.info("Recorded surgical milestone [%s]: %s (notes: %s)", cmd_id, str(raw_event).strip(), comment)
    return state
