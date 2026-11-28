"""
Scan and Viewport Intent Pre-Processors for Scrub-Voice Monitor.
Validates command slots for open_scan, close_scan, zoom_display, and navigate_slice
and delegates state mutations to MonitorState domain methods.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from src.monitor.state import DEFAULT_ZOOM_FACTOR, MonitorState

logger = logging.getLogger("monitor.handlers.scan")


def handle_open_scan(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Validates scan_type slot and opens diagnostic imaging scan."""
    slots = command.get("slots", {})
    raw_scan_type = slots.get("scan_type")
    if raw_scan_type is None:
        logger.warning("open_scan missing scan_type in slots")
        return state

    if state.open_scan(str(raw_scan_type)):
        logger.info("Opened scan modality: %s (total_slices=%d)", state.active_scan, state.total_slices)
    else:
        logger.warning("Rejected invalid scan_type: %r", raw_scan_type)
    return state


def handle_close_scan(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Closes the active scan if scan_type matches or is omitted."""
    slots = command.get("slots", {})
    target_scan = slots.get("scan_type")
    if state.close_scan(target_scan):
        logger.info("Closed active scan viewport.")
    else:
        logger.info(
            "Ignored close_scan for '%s' because active scan is '%s'",
            target_scan,
            state.active_scan,
        )
    return state


def handle_zoom_display(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Parses direction/factor slots and delegates viewport zoom to MonitorState."""
    slots = command.get("slots", {})
    direction = str(slots.get("direction", "IN")).upper()

    try:
        factor = float(slots.get("factor", DEFAULT_ZOOM_FACTOR))
        if factor <= 0:
            factor = DEFAULT_ZOOM_FACTOR
    except (ValueError, TypeError):
        factor = DEFAULT_ZOOM_FACTOR

    new_zoom = state.zoom(direction=direction, factor=factor)
    logger.info("Updated zoom_factor: %.2fx (direction=%s, factor=%.2f)", new_zoom, direction, factor)
    return state


def handle_navigate_slice(state: MonitorState, command: Dict[str, Any]) -> MonitorState:
    """Parses direct slice_index or relative direction/step_count and delegates to MonitorState."""
    slots = command.get("slots", {})

    if slots.get("slice_index") is not None:
        try:
            target_slice = int(slots["slice_index"])
            new_slice = state.navigate_slice(slice_index=target_slice)
            if new_slice != target_slice:
                logger.warning("Direct slice_index %d clamped to %d", target_slice, new_slice)
            else:
                logger.info("Direct slice navigation to index: %d", new_slice)
        except (ValueError, TypeError):
            logger.warning("Invalid slice_index in slots: %r", slots["slice_index"])
    elif slots.get("direction") is not None:
        direction = str(slots["direction"]).upper()
        try:
            step = max(1, int(slots.get("step_count", 1)))
        except (ValueError, TypeError):
            step = 1
        new_slice = state.navigate_slice(direction=direction, step_count=step)
        logger.info("Relative slice navigation: direction=%s, step=%d -> new_slice=%d", direction, step, new_slice)
    else:
        logger.warning("navigate_slice missing both slice_index and direction in slots: %s", slots)

    return state
