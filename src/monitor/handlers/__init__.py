"""
Monitor Intent Handlers Package.
Exports the explicit intent handler mapping and dispatch entrypoint.
"""

from src.monitor.handlers.registry import HANDLERS, handle_command

__all__ = ["HANDLERS", "handle_command"]
