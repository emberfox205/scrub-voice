#!/usr/bin/env python3
"""
ZeroMQ Actuator Service Daemon for Scrub-Voice.

Subscribes to Orchestrator's PUB command bus on the 'TOOL_HANDLING' topic,
maintains the persistent ActuatorContext HAL interfaces, and executes
validated surgical tool retrieval and parking missions via the actuator handler registry.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    import orjson
except ImportError:
    import json
    class _OrjsonCompat:
        @staticmethod
        def dumps(obj, *args, **kwargs):
            return json.dumps(obj).encode("utf-8")
        @staticmethod
        def loads(obj, *args, **kwargs):
            return json.loads(obj)
    orjson = _OrjsonCompat()

import zmq

from src.actuators.context import ActuatorContext, OperationalMode, RobotState
from src.actuators.handlers import handle_actuator_command

logger = logging.getLogger("actuators.service")

DEFAULT_BUS_ADDR = os.getenv("SCRUB_BUS_ADDR", "ipc:///tmp/scrub_bus.ipc")


class ActuatorService:
    """
    Subscribes to Orchestrator command bus for TOOL_HANDLING and EMERGENCY topics,
    manages the persistent ActuatorContext, and dispatches incoming commands
    via a dedicated single-owner motion executor so emergency commands abort immediately.
    """

    def __init__(
        self,
        bus_addr: str = DEFAULT_BUS_ADDR,
        context: Optional[ActuatorContext] = None,
        robot_ip: Optional[str] = None,
        gripper_ip: Optional[str] = None,
        sim: bool = False,
        headless: Optional[bool] = None,
        waypoints_path: Optional[Path] = None,
        topic: Optional[str] = None,
        topics: Optional[Iterable[str]] = None,
    ) -> None:
        self.bus_addr = bus_addr
        if topics is not None:
            self.topics: Tuple[str, ...] = tuple(topics)
        elif topic is not None:
            self.topics = (topic,)
        else:
            self.topics = ("TOOL_HANDLING", "CAMERA_LIGHT", "EMERGENCY")
        self.topic = self.topics[0] if self.topics else "TOOL_HANDLING"

        self._owns_context = context is None
        self.context = context or ActuatorContext(
            robot_ip=robot_ip,
            gripper_ip=gripper_ip,
            sim=sim,
            headless=headless,
            waypoints_path=waypoints_path,
        )

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._executor: Optional[ThreadPoolExecutor] = None
        self._recent_cmd_ids: deque = deque(maxlen=100)
        self._zmq_context: Optional[zmq.Context] = None
        self._callbacks: List[Callable[[Dict[str, Any], Any], None]] = []
        self._callbacks_lock = threading.Lock()

    def add_result_listener(self, cb: Callable[[Dict[str, Any], Any], None]) -> None:
        """Adds a callback to receive (command, result) notifications upon completion."""
        with self._callbacks_lock:
            self._callbacks.append(cb)

    def remove_result_listener(self, cb: Callable[[Dict[str, Any], Any], None]) -> None:
        """Removes a previously added callback."""
        with self._callbacks_lock:
            if cb in self._callbacks:
                self._callbacks.remove(cb)

    def _notify_listeners(self, payload: Dict[str, Any], result: Any) -> None:
        with self._callbacks_lock:
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb(payload, result)
            except Exception as e:
                logger.error("Error in ActuatorService result listener: %s", e)

    def _execute_worker(self, payload: Dict[str, Any]) -> None:
        """Runs a single actuator command on the single robot-owning worker thread."""
        try:
            result = handle_actuator_command(self.context, payload)
        except Exception as err:
            logger.error("Unhandled error in ActuatorService worker: %s", err, exc_info=True)
            result = {
                "success": False,
                "intent": payload.get("intent", "unknown"),
                "rejected": False,
                "reason": None,
                "error": str(err),
            }
        self._notify_listeners(payload, result)

    def _sub_worker(self) -> None:
        """Non-blocking ZeroMQ listener loop dispatching commands to the motion worker."""
        assert self._zmq_context is not None
        sub_sock = self._zmq_context.socket(zmq.SUB)
        sub_sock.rcvhwm = 200
        sub_sock.rcvtimeo = 250  # Allows periodic check of self._running
        sub_sock.connect(self.bus_addr)
        for t in self.topics:
            sub_sock.subscribe(t)

        logger.info("ActuatorService subscriber connected to %s (topics: %s)", self.bus_addr, self.topics)

        while self._running:
            try:
                parts = sub_sock.recv_multipart()
                if len(parts) < 2:
                    continue
                recv_topic = parts[0].decode("utf-8", errors="replace")
                payload = orjson.loads(parts[1])

                cmd_id = payload.get("command_id")
                if cmd_id and cmd_id in self._recent_cmd_ids:
                    logger.debug("Skipping duplicate command %s on topic %s", cmd_id, recv_topic)
                    continue
                if cmd_id:
                    self._recent_cmd_ids.append(cmd_id)

                intent = payload.get("intent")
                status = payload.get("status", "EXECUTE")
                logger.info(
                    "ActuatorService received command [%s] on topic %s: %s",
                    cmd_id, recv_topic, intent
                )

                # Preempt in-flight motion immediately in memory (<1 ms) without touching rtde_c here
                if status == "EXECUTE" and intent in ("halt_emergency", "clear_emergency"):
                    self.context.trigger_abort()
                    self.context.transition_to(
                        RobotState.EMERGENCY,
                        error=f"Emergency command '{intent}' received",
                    )

                if self._executor is not None:
                    self._executor.submit(self._execute_worker, payload)
                else:
                    self._execute_worker(payload)

            except zmq.Again:
                continue
            except Exception as err:
                if self._running:
                    logger.error("Error processing ZMQ message in ActuatorService: %s", err, exc_info=True)

        sub_sock.close(linger=0)
        logger.info("ActuatorService subscriber loop terminated.")

    def start(self) -> None:
        """Starts the background subscriber thread and single-owner motion worker."""
        if self._running:
            logger.warning("ActuatorService is already running.")
            return

        self._running = True
        self._zmq_context = zmq.Context()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ActuatorMotion")
        self._thread = threading.Thread(target=self._sub_worker, name="ActuatorServiceSub", daemon=True)
        self._thread.start()
        logger.info("ActuatorService started successfully.")

    def stop(self) -> None:
        """Stops the subscriber thread, aborts active motion, and shuts down executor."""
        if not self._running:
            return

        logger.info("Stopping ActuatorService...")
        self._running = False
        self.context.trigger_abort()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

        if self._zmq_context and not self._zmq_context.closed:
            self._zmq_context.term()
            self._zmq_context = None

        if self._owns_context:
            self.context.close()

        logger.info("ActuatorService stopped.")

    def is_alive(self) -> bool:
        """Checks if the subscriber thread is running."""
        return bool(self._running and self._thread and self._thread.is_alive())
