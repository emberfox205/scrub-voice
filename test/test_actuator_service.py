#!/usr/bin/env python3
"""
Integration Tests for Actuator Service ZeroMQ Subscriber Daemon.

Verifies ZeroMQ bus connectivity, topic filtering (TOOL_HANDLING),
command deduplication, and dispatching to actuator handlers.
"""

from __future__ import annotations

import os
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import orjson
import zmq

from src.actuators.context import ActuatorContext
from src.actuators.service import ActuatorService

REPO_ROOT = Path(__file__).resolve().parents[1]
WAYPOINTS_PATH = REPO_ROOT / "src" / "actuators" / "waypoints.json"
TEST_BUS_ADDR = "ipc:///tmp/test_actuator_bus.ipc"


class TestActuatorService(unittest.TestCase):
    def setUp(self):
        # Clean previous socket if existing
        for p in Path("/tmp").glob("test_actuator_bus*.ipc"):
            p.unlink(missing_ok=True)

        self.zmq_context = zmq.Context()
        self.pub_sock = self.zmq_context.socket(zmq.PUB)
        self.pub_sock.bind(TEST_BUS_ADDR)

        # Mock HAL context
        self.mock_rtde_c = MagicMock()
        self.mock_rtde_r = MagicMock()
        self.mock_gripper = MagicMock()
        self.context = ActuatorContext(
            waypoints_path=WAYPOINTS_PATH,
            rtde_c=self.mock_rtde_c,
            rtde_r=self.mock_rtde_r,
            gripper=self.mock_gripper,
        )

        self.service = ActuatorService(
            bus_addr=TEST_BUS_ADDR,
            context=self.context,
            topic="TOOL_HANDLING",
        )
        self.service.start()
        # Allow subscription to connect and stabilize
        time.sleep(0.3)

    def tearDown(self):
        self.service.stop()
        self.pub_sock.close(linger=0)
        self.zmq_context.term()
        for p in Path("/tmp").glob("test_actuator_bus*.ipc"):
            p.unlink(missing_ok=True)

    def test_service_lifecycle_and_thread(self):
        """Service starts worker thread and reports alive status."""
        self.assertTrue(self.service.is_alive())

    def test_message_ingestion_and_dispatch(self):
        """Publishes a TOOL_HANDLING command and verifies delivery to result listener."""
        received_events = []

        def listener(cmd, result):
            received_events.append((cmd, result))

        self.service.add_result_listener(listener)

        payload = {
            "command_id": "cmd_service_test_001",
            "timestamp": time.time(),
            "intent": "park_arm",
            "category": "TOOL_HANDLING",
            "status": "EXECUTE",
            "slots": {},
        }
        self.pub_sock.send_multipart([b"TOOL_HANDLING", orjson.dumps(payload)])

        # Wait for dispatch
        for _ in range(30):
            if received_events:
                break
            time.sleep(0.05)

        self.assertEqual(len(received_events), 1)
        cmd, res = received_events[0]
        self.assertEqual(cmd["command_id"], "cmd_service_test_001")
        self.assertTrue(res.get("success", False))
        self.assertEqual(res.get("intent"), "park_arm")

    def test_command_deduplication(self):
        """Duplicate deliveries with identical command_id are processed only once."""
        received_events = []

        def listener(cmd, result):
            received_events.append((cmd, result))

        self.service.add_result_listener(listener)

        payload = {
            "command_id": "cmd_duplicate_001",
            "timestamp": time.time(),
            "intent": "park_arm",
            "category": "TOOL_HANDLING",
            "status": "EXECUTE",
            "slots": {},
        }
        # Send twice in rapid succession
        self.pub_sock.send_multipart([b"TOOL_HANDLING", orjson.dumps(payload)])
        time.sleep(0.05)
        self.pub_sock.send_multipart([b"TOOL_HANDLING", orjson.dumps(payload)])

        time.sleep(0.3)
        self.assertEqual(len(received_events), 1)

    def test_topic_filtering_ignores_unsubscribed_topics(self):
        """Messages published on other topics (e.g. MONITOR_DISPLAY) are ignored."""
        received_events = []

        def listener(cmd, result):
            received_events.append((cmd, result))

        self.service.add_result_listener(listener)

        payload = {
            "command_id": "cmd_monitor_001",
            "timestamp": time.time(),
            "intent": "open_scan",
            "category": "MONITOR_DISPLAY",
            "status": "EXECUTE",
            "slots": {"scan_type": "ct"},
        }
        self.pub_sock.send_multipart([b"MONITOR_DISPLAY", orjson.dumps(payload)])

        time.sleep(0.3)
        self.assertEqual(len(received_events), 0)


class TestActuatorServiceEmergencyPreemption(unittest.TestCase):
    """Verifies real-time ZMQ emergency preemption against MuJoCo simulation shims."""

    def setUp(self):
        for p in Path("/tmp").glob("test_actuator_emg_bus*.ipc"):
            p.unlink(missing_ok=True)
        self.bus_addr = "ipc:///tmp/test_actuator_emg_bus.ipc"
        self.zmq_context = zmq.Context()
        self.pub_sock = self.zmq_context.socket(zmq.PUB)
        self.pub_sock.bind(self.bus_addr)

        from src.actuators.context import RobotState
        from src.actuators.hal import reset_shared_sim
        reset_shared_sim()
        self.RobotState = RobotState
        self.context = ActuatorContext(waypoints_path=WAYPOINTS_PATH, sim=True, headless=True)
        self.service = ActuatorService(bus_addr=self.bus_addr, context=self.context)
        self.service.start()
        time.sleep(0.3)

    def tearDown(self):
        self.service.stop()
        self.pub_sock.close(linger=0)
        self.zmq_context.term()
        from src.actuators.hal import reset_shared_sim
        reset_shared_sim()
        for p in Path("/tmp").glob("test_actuator_emg_bus*.ipc"):
            p.unlink(missing_ok=True)

    def test_halt_and_clear_emergency_abort_inflight_pick_tool(self):
        """halt_emergency aborts a running pick_tool move; clear_emergency moves to home_pose staying EMERGENCY."""
        results = []
        self.service.add_result_listener(lambda cmd, res: results.append((cmd, res)))

        # Move arm away from home first via tray_pose so pick_tool transit_home has real travel time
        self.context.rtde_c.moveJ(self.context.waypoints["tray_pose"]["joints_rad"], speed=1.5, acceleration=1.5)

        # Start slow pick_tool on TOOL_HANDLING
        pick_cmd = {
            "command_id": "cmd_pick_slow_001",
            "timestamp": time.time(),
            "intent": "pick_tool",
            "category": "TOOL_HANDLING",
            "status": "EXECUTE",
            "slots": {"tool_identifier": "scalpel"},
            "speed": 0.1,
        }
        with patch("src.actuators.pipeline.acquire_and_estimate_grasp") as mock_vision:
            self.pub_sock.send_multipart([b"TOOL_HANDLING", orjson.dumps(pick_cmd)])

            # Wait until pick_tool actually enters BUSY and begins moving
            for _ in range(40):
                if self.context.state == self.RobotState.BUSY and self.context.rtde_c.isMoving():
                    break
                time.sleep(0.02)
            self.assertEqual(self.context.state, self.RobotState.BUSY)

            # Fire halt_emergency on EMERGENCY topic mid-motion
            halt_cmd = {
                "command_id": "cmd_halt_preempt_001",
                "timestamp": time.time(),
                "intent": "halt_emergency",
                "category": "EMERGENCY",
                "status": "EXECUTE",
                "slots": {},
            }
            t_halt = time.perf_counter()
            self.pub_sock.send_multipart([b"EMERGENCY", orjson.dumps(halt_cmd)])

            for _ in range(60):
                if len(results) >= 2:
                    break
                time.sleep(0.02)
            halt_elapsed = time.perf_counter() - t_halt

            self.assertGreaterEqual(len(results), 2)
            self.assertLess(halt_elapsed, 1.0)
            self.assertEqual(self.context.state, self.RobotState.EMERGENCY)
            # Vision phase must never have been reached after abort
            mock_vision.assert_not_called()

        # Now send clear_emergency -> moves to home_pose while remaining in EMERGENCY
        clear_cmd = {
            "command_id": "cmd_clear_after_halt_001",
            "timestamp": time.time(),
            "intent": "clear_emergency",
            "category": "EMERGENCY",
            "status": "EXECUTE",
            "slots": {},
            "speed": 1.0,
        }
        self.pub_sock.send_multipart([b"EMERGENCY", orjson.dumps(clear_cmd)])
        for _ in range(100):
            if any(c.get("command_id") == "cmd_clear_after_halt_001" for c, _ in results):
                break
            time.sleep(0.05)

        clear_res = [r for c, r in results if c.get("command_id") == "cmd_clear_after_halt_001"]
        self.assertEqual(len(clear_res), 1)
        self.assertTrue(clear_res[0]["success"])
        self.assertEqual(self.context.state, self.RobotState.EMERGENCY)

        # Verify arm arrived near home_pose
        actual_q = self.context.rtde_r.getActualQ()
        home_q = self.context.waypoints["home_pose"]["joints_rad"]
        self.assertLess(max(abs(a - b) for a, b in zip(actual_q, home_q)), 0.05)

        # Finally park_arm unlocks back to IDLE
        park_cmd = {
            "command_id": "cmd_park_unlock_001",
            "timestamp": time.time(),
            "intent": "park_arm",
            "category": "TOOL_HANDLING",
            "status": "EXECUTE",
            "slots": {},
            "speed": 1.0,
        }
        self.pub_sock.send_multipart([b"TOOL_HANDLING", orjson.dumps(park_cmd)])
        for _ in range(100):
            if any(c.get("command_id") == "cmd_park_unlock_001" for c, _ in results):
                break
            time.sleep(0.05)

        park_res = [r for c, r in results if c.get("command_id") == "cmd_park_unlock_001"]
        self.assertEqual(len(park_res), 1)
        self.assertTrue(park_res[0]["success"])
        self.assertEqual(self.context.state, self.RobotState.IDLE)


if __name__ == "__main__":
    unittest.main()
