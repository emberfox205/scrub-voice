#!/usr/bin/env python3
"""
Actuator Intent Handlers Package.
Exports the explicit handler mapping and dispatch entrypoint.
"""

from src.actuators.handlers.registry import ACTUATOR_HANDLERS, handle_actuator_command

__all__ = ["ACTUATOR_HANDLERS", "handle_actuator_command"]
