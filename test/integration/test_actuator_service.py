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

from src.actuators.context import ActuatorContext, OperationalMode
from src.actuators.service import ActuatorService

REPO_ROOT = Path(__file__).resolve().parents[2]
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
        with patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp") as mock_vision:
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

        # Verify arm arrived near calibrated safe clear pose (emergency_clear_pose or home_pose fallback)
        actual_q = self.context.rtde_r.getActualQ()
        safe_q = self.context.get_safe_clear_pose()["joints_rad"]
        self.assertLess(max(abs(a - b) for a, b in zip(actual_q, safe_q)), 0.05)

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

    def _send_and_wait(self, results: list, cmd_id: str, topic: bytes, payload: dict, timeout_steps: int = 200):
        self.pub_sock.send_multipart([topic, orjson.dumps(payload)])
        for _ in range(timeout_steps):
            matched = [r for c, r in results if c.get("command_id") == cmd_id]
            if matched:
                return matched[0]
            time.sleep(0.05)
        self.fail(f"Timed out waiting for {cmd_id}")

    def test_camera_reset_move_and_floor_rejection_in_mujoco(self):
        """End-to-end MuJoCo + ZMQ: reset_camera -> move_camera LEFT 10cm -> Z_min rejection -> park_arm."""
        results = []
        self.service.add_result_listener(lambda cmd, res: results.append((cmd, res)))

        def _send_and_wait(cmd_id: str, topic: bytes, payload: dict, timeout_steps: int = 200):
            return self._send_and_wait(results, cmd_id, topic, payload, timeout_steps)

        # 1. reset_camera enters CAMERA_LIGHT at camera_start_pose
        r_reset = _send_and_wait(
            "cmd_e2e_cam_reset",
            b"CAMERA_LIGHT",
            {
                "command_id": "cmd_e2e_cam_reset",
                "timestamp": time.time(),
                "intent": "reset_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {},
                "speed": 1.0,
            },
        )
        self.assertTrue(r_reset["success"])
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)
        tcp_before = self.context.rtde_r.getActualTCPPose()

        # 2. move_camera LEFT 10 cm moves ~0.10m in Cartesian space
        r_move = _send_and_wait(
            "cmd_e2e_cam_left",
            b"CAMERA_LIGHT",
            {
                "command_id": "cmd_e2e_cam_left",
                "timestamp": time.time(),
                "intent": "move_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "LEFT", "distance_cm": 10.0},
            },
        )
        self.assertTrue(r_move["success"])
        tcp_after = self.context.rtde_r.getActualTCPPose()
        dist_moved = sum((a - b) ** 2 for a, b in zip(tcp_after[:3], tcp_before[:3])) ** 0.5
        self.assertAlmostEqual(dist_moved, 0.10, delta=0.015)

        # 3. Repeated FORWARD 25cm eventually hits Z_min=0.08m and rejects cleanly in IDLE
        rejected_floor = None
        for idx in range(4):
            cid = f"cmd_e2e_cam_fwd_{idx}"
            r_fwd = _send_and_wait(
                cid,
                b"CAMERA_LIGHT",
                {
                    "command_id": cid,
                    "timestamp": time.time(),
                    "intent": "move_camera",
                    "category": "CAMERA_LIGHT",
                    "status": "EXECUTE",
                    "slots": {"direction": "FORWARD", "distance_cm": 25.0},
                },
            )
            if r_fwd.get("rejected"):
                rejected_floor = r_fwd
                break
        self.assertIsNotNone(rejected_floor, "Expected Z_min boundary rejection on repeated FORWARD 25cm")
        self.assertEqual(self.context.state, self.RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)

        # 4. park_arm returns to TOOL_HANDLING
        r_park = _send_and_wait(
            "cmd_e2e_cam_park",
            b"TOOL_HANDLING",
            {
                "command_id": "cmd_e2e_cam_park",
                "timestamp": time.time(),
                "intent": "park_arm",
                "category": "TOOL_HANDLING",
                "status": "EXECUTE",
                "slots": {},
                "speed": 1.0,
            },
        )
        self.assertTrue(r_park["success"])
        self.assertEqual(self.context.mode, OperationalMode.TOOL_HANDLING)

    def test_camera_tilt_pivot_and_cone_rejection_in_mujoco(self):
        """End-to-end MuJoCo + ZMQ: reset_camera -> tilt_camera DOWN 20deg -> cone rejection -> park_arm."""
        import math
        import numpy as np
        from src.actuators.kinematics import load_camera_extrinsics, rotvec_to_rotmat

        results = []
        self.service.add_result_listener(lambda cmd, res: results.append((cmd, res)))

        def _send_and_wait(cmd_id: str, topic: bytes, payload: dict, timeout_steps: int = 200):
            return self._send_and_wait(results, cmd_id, topic, payload, timeout_steps)

        # 1. reset_camera enters CAMERA_LIGHT
        r_reset = _send_and_wait(
            "cmd_e2e_tilt_reset",
            b"CAMERA_LIGHT",
            {
                "command_id": "cmd_e2e_tilt_reset",
                "timestamp": time.time(),
                "intent": "reset_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {},
                "speed": 1.0,
            },
        )
        self.assertTrue(r_reset["success"])
        tcp_before = self.context.rtde_r.getActualTCPPose()

        t_tcp_cam = load_camera_extrinsics()
        t0 = np.eye(4)
        t0[:3, :3] = rotvec_to_rotmat(tcp_before[3:6])
        t0[:3, 3] = tcp_before[:3]
        cam0 = t0 @ t_tcp_cam

        # 2. tilt_camera DOWN 20 deg pivots around camera center and rotates optical axis ~20 deg
        r_tilt = _send_and_wait(
            "cmd_e2e_tilt_down",
            b"CAMERA_LIGHT",
            {
                "command_id": "cmd_e2e_tilt_down",
                "timestamp": time.time(),
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "DOWN", "angle_deg": 20.0},
            },
        )
        self.assertTrue(r_tilt["success"])
        tcp_after = self.context.rtde_r.getActualTCPPose()
        t1 = np.eye(4)
        t1[:3, :3] = rotvec_to_rotmat(tcp_after[3:6])
        t1[:3, 3] = tcp_after[:3]
        cam1 = t1 @ t_tcp_cam

        cam_drift_m = float(np.linalg.norm(cam1[:3, 3] - cam0[:3, 3]))
        ang_deg = math.degrees(math.acos(float(np.clip(np.dot(cam0[:3, 2], cam1[:3, 2]), -1.0, 1.0))))
        self.assertLess(cam_drift_m, 0.02, f"Camera optical center drifted by {cam_drift_m:.4f}m")
        self.assertAlmostEqual(ang_deg, 20.0, delta=3.0)

        # 3. Additional 45 deg DOWN exceeds 60 deg cumulative tilt cone and rejects cleanly in IDLE
        r_cone = _send_and_wait(
            "cmd_e2e_tilt_cone",
            b"CAMERA_LIGHT",
            {
                "command_id": "cmd_e2e_tilt_cone",
                "timestamp": time.time(),
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "DOWN", "angle_deg": 45.0},
            },
        )
        self.assertFalse(r_cone["success"])
        self.assertTrue(r_cone["rejected"])
        self.assertEqual(self.context.state, self.RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)

        # 4. park_arm returns cleanly to TOOL_HANDLING
        r_park = _send_and_wait(
            "cmd_e2e_tilt_park",
            b"TOOL_HANDLING",
            {
                "command_id": "cmd_e2e_tilt_park",
                "timestamp": time.time(),
                "intent": "park_arm",
                "category": "TOOL_HANDLING",
                "status": "EXECUTE",
                "slots": {},
                "speed": 1.0,
            },
        )
        self.assertTrue(r_park["success"])
        self.assertEqual(self.context.mode, OperationalMode.TOOL_HANDLING)


if __name__ == "__main__":
    unittest.main()
