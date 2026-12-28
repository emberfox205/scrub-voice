#!/usr/bin/env python3
"""
Unit Tests for Actuator Context and Modular Intent Handlers.

Verifies state machine safety gating (IDLE/BUSY/FAULT/EMERGENCY), fault recovery via park_arm,
operational mode switching, and handler execution with mock HAL interfaces.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.actuators.context import ActuatorContext, OperationalMode, RobotState
from src.actuators.handlers import (
    ACTUATOR_HANDLERS,
    handle_actuator_command,
)
from src.actuators.control.motion_primitives import MissionResult

REPO_ROOT = Path(__file__).resolve().parents[1]
WAYPOINTS_PATH = REPO_ROOT / "src" / "actuators" / "waypoints.json"


class TestActuatorContextAndHandlers(unittest.TestCase):
    def setUp(self):
        # Create mock HAL interfaces
        self.mock_rtde_c = MagicMock()
        self.mock_rtde_r = MagicMock()
        self.mock_gripper = MagicMock()
        self.mock_gripper.close.return_value = {"grip_detected": True, "width_mm": 5.0}

        self.context = ActuatorContext(
            waypoints_path=WAYPOINTS_PATH,
            rtde_c=self.mock_rtde_c,
            rtde_r=self.mock_rtde_r,
            gripper=self.mock_gripper,
        )

    def test_initial_context_state(self):
        """Context should initialize in IDLE state and TOOL_HANDLING mode."""
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.TOOL_HANDLING)
        self.assertIsNone(self.context.current_task)
        self.assertIsNone(self.context.held_tool)
        self.assertIsNone(self.context.last_error)

        status = self.context.get_status()
        self.assertEqual(status["state"], "IDLE")
        self.assertEqual(status["mode"], "TOOL_HANDLING")
        self.assertFalse(status["is_busy"])

    def test_busy_safety_gating(self):
        """Commands must be rejected while the robot is BUSY executing a task."""
        self.context.transition_to(RobotState.BUSY, task_name="pick_scalpel")
        self.assertTrue(self.context.get_status()["is_busy"])

        can_run, reason = self.context.can_execute("pick_tool")
        self.assertFalse(can_run)
        self.assertIn("BUSY", reason)

        # Dispatch through registry while BUSY should be safely rejected
        cmd = {
            "command_id": "cmd_test_001",
            "intent": "pick_tool",
            "category": "TOOL_HANDLING",
            "status": "EXECUTE",
            "slots": {"tool_identifier": "scalpel"},
        }
        res = handle_actuator_command(self.context, cmd)
        self.assertFalse(res.get("success", False))
        self.assertTrue(res.get("rejected", False))
        self.assertIn("BUSY", res.get("reason", ""))

    def test_mode_switching_interlock(self):
        """Mode switches are allowed when idle & empty, but rejected if an instrument is held."""
        # 1. Allowed when empty
        ok, msg = self.context.switch_mode(OperationalMode.CAMERA_LIGHT)
        self.assertTrue(ok)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)

        # In CAMERA_LIGHT mode, tool handling commands must be gated
        can_run, reason = self.context.can_execute("pick_tool")
        self.assertFalse(can_run)
        self.assertIn("CAMERA_LIGHT", reason)

        # Switch back to TOOL_HANDLING
        ok, _ = self.context.switch_mode(OperationalMode.TOOL_HANDLING)
        self.assertTrue(ok)

        # 2. Rejected when instrument held
        self.context.held_tool = "scalpel"
        ok, msg = self.context.switch_mode(OperationalMode.CAMERA_LIGHT)
        self.assertFalse(ok)
        self.assertIn("surgical tool 'scalpel' held", msg)
        self.assertEqual(self.context.mode, OperationalMode.TOOL_HANDLING)

    def test_fault_state_and_recovery_via_park_arm(self):
        """In FAULT state, pick_tool is rejected, but park_arm executes and recovers IDLE state."""
        self.context.transition_to(RobotState.FAULT, error="Grasp verification failed")
        self.assertEqual(self.context.state, RobotState.FAULT)
        self.assertEqual(self.context.last_error, "Grasp verification failed")

        # pick_tool must be rejected during FAULT
        can_run, reason = self.context.can_execute("pick_tool")
        self.assertFalse(can_run)
        self.assertIn("FAULT", reason)

        cmd_pick = {
            "command_id": "cmd_test_fault_pick",
            "intent": "pick_tool",
            "status": "EXECUTE",
            "slots": {"tool_identifier": "forceps"},
        }
        res_pick = handle_actuator_command(self.context, cmd_pick)
        self.assertFalse(res_pick["success"])
        self.assertTrue(res_pick["rejected"])
        self.assertIn("FAULT", res_pick["reason"])

        # park_arm must be allowed during FAULT for recovery
        can_park, park_reason = self.context.can_execute("park_arm")
        self.assertTrue(can_park)
        self.assertIsNone(park_reason)

        cmd_park = {
            "command_id": "cmd_test_fault_park",
            "intent": "park_arm",
            "status": "EXECUTE",
            "slots": {},
        }
        res_park = handle_actuator_command(self.context, cmd_park)
        self.assertTrue(res_park["success"])
        self.assertEqual(res_park["intent"], "park_arm")

        # Verify recovery to IDLE state
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertIsNone(self.context.last_error)
        self.assertIsNone(self.context.held_tool)
        self.mock_rtde_c.moveJ.assert_called()
        self.mock_gripper.safe_close.assert_called()

    def test_emergency_state_and_preemption_gating(self):
        """EMERGENCY locks out normal commands; emergency intents preempt both BUSY and EMERGENCY."""
        # 1. While BUSY, normal commands are blocked, but emergency commands can preempt
        self.context.transition_to(RobotState.BUSY, task_name="pick_scalpel")
        self.assertFalse(self.context.can_execute("pick_tool")[0])
        self.assertFalse(self.context.can_execute("park_arm")[0])
        self.assertTrue(self.context.can_execute("halt_emergency")[0])
        self.assertTrue(self.context.can_execute("clear_emergency")[0])

        # 2. Transition to EMERGENCY
        self.context.transition_to(RobotState.EMERGENCY, error="Emergency halt triggered")
        self.assertEqual(self.context.state, RobotState.EMERGENCY)
        self.assertIn("Emergency halt", self.context.last_error)

        # 3. Interlock: pick_tool blocked, clear_emergency/halt_emergency/park_arm allowed
        can_pick, pick_msg = self.context.can_execute("pick_tool")
        self.assertFalse(can_pick)
        self.assertIn("EMERGENCY", pick_msg)

        can_park, park_msg = self.context.can_execute("park_arm")
        self.assertTrue(can_park)
        self.assertIsNone(park_msg)

        can_clear, clear_msg = self.context.can_execute("clear_emergency")
        self.assertTrue(can_clear)
        self.assertIsNone(clear_msg)

        # 4. Mode switching is forbidden while in EMERGENCY
        ok, mode_msg = self.context.switch_mode(OperationalMode.CAMERA_LIGHT)
        self.assertFalse(ok)
        self.assertIn("EMERGENCY", mode_msg)

    def test_halt_and_clear_emergency_handlers_and_park_recovery(self):
        """halt_emergency stops in place; clear_emergency moves to safe pose staying EMERGENCY; park_arm restores IDLE."""
        self.context.held_tool = "scalpel"

        # 1. halt_emergency calls stopJ and locks state in EMERGENCY
        res_halt = handle_actuator_command(
            self.context,
            {"command_id": "cmd_halt_1", "intent": "halt_emergency", "status": "EXECUTE", "slots": {}},
        )
        self.assertTrue(res_halt["success"])
        self.assertEqual(res_halt["intent"], "halt_emergency")
        self.assertEqual(self.context.state, RobotState.EMERGENCY)
        self.assertEqual(self.context.held_tool, "scalpel")
        self.mock_rtde_c.stopJ.assert_called()

        # 2. clear_emergency falls back to home_pose when emergency_clear_pose is absent, staying EMERGENCY
        self.context.waypoints.pop("emergency_clear_pose", None)
        self.mock_rtde_c.moveJ.reset_mock()
        res_clear = handle_actuator_command(
            self.context,
            {"command_id": "cmd_clear_1", "intent": "clear_emergency", "status": "EXECUTE", "slots": {}},
        )
        self.assertTrue(res_clear["success"])
        self.assertEqual(res_clear["intent"], "clear_emergency")
        self.assertEqual(self.context.state, RobotState.EMERGENCY)
        self.assertEqual(self.context.held_tool, "scalpel")
        self.mock_rtde_c.moveJ.assert_called_once()
        called_q = self.mock_rtde_c.moveJ.call_args[0][0]
        self.assertEqual(called_q, self.context.waypoints["home_pose"]["joints_rad"])

        # 3. If emergency_clear_pose is added to waypoints, clear_emergency uses it
        custom_safe_q = [0.1, -1.5, 1.4, -1.5, -1.5, 0.2]
        self.context.waypoints["emergency_clear_pose"] = {"joints_rad": custom_safe_q}
        self.mock_rtde_c.moveJ.reset_mock()
        res_clear2 = handle_actuator_command(
            self.context,
            {"command_id": "cmd_clear_2", "intent": "clear_emergency", "status": "EXECUTE", "slots": {}},
        )
        self.assertTrue(res_clear2["success"])
        self.assertEqual(self.context.state, RobotState.EMERGENCY)
        self.assertEqual(self.mock_rtde_c.moveJ.call_args[0][0], custom_safe_q)

        # 4. park_arm recovers from EMERGENCY back to IDLE
        res_park = handle_actuator_command(
            self.context,
            {"command_id": "cmd_park_recover", "intent": "park_arm", "status": "EXECUTE", "slots": {}},
        )
        self.assertTrue(res_park["success"])
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertIsNone(self.context.held_tool)
        self.assertIsNone(self.context.last_error)

    def test_handle_command_status_validation(self):
        """Commands with status != EXECUTE must be safely rejected."""
        for status in ("AMBIGUOUS", "OUT-OF-DOMAIN", "ERROR"):
            cmd = {
                "command_id": f"cmd_test_{status}",
                "intent": "pick_tool",
                "status": status,
                "slots": {"tool_identifier": "scalpel"},
            }
            res = handle_actuator_command(self.context, cmd)
            self.assertFalse(res["success"])
            self.assertTrue(res["rejected"])
            self.assertIn(status, res["reason"])

    def test_handle_command_unregistered_intent(self):
        """Unregistered intents must be safely rejected without throwing."""
        cmd = {
            "command_id": "cmd_test_unknown",
            "intent": "unknown_action",
            "status": "EXECUTE",
            "slots": {},
        }
        res = handle_actuator_command(self.context, cmd)
        self.assertFalse(res["success"])
        self.assertTrue(res["rejected"])
        self.assertIn("Unregistered intent", res["reason"])

    def test_pick_tool_validation_slots(self):
        """pick_tool validates missing, unknown, or non-canonical tool identifiers."""
        # 1. Missing slot
        cmd_missing = {
            "command_id": "cmd_pick_missing",
            "intent": "pick_tool",
            "status": "EXECUTE",
            "slots": {},
        }
        res_missing = handle_actuator_command(self.context, cmd_missing)
        self.assertFalse(res_missing["success"])
        self.assertTrue(res_missing["rejected"])
        self.assertIn("Missing required slot", res_missing["reason"])

        # 2. Unknown or non-canonical alias tool (aliases are normalized upstream by NLU)
        for bad_tool in ("laser_pointer", "knife", "hemostat"):
            cmd_unknown = {
                "command_id": f"cmd_pick_{bad_tool}",
                "intent": "pick_tool",
                "status": "EXECUTE",
                "slots": {"tool_identifier": bad_tool},
            }
            res_unknown = handle_actuator_command(self.context, cmd_unknown)
            self.assertFalse(res_unknown["success"])
            self.assertTrue(res_unknown["rejected"])
            self.assertIn("Unknown tool", res_unknown["reason"])

    @patch("src.actuators.handlers.tool_handlers.ToolRetrievalPipeline.execute")
    def test_pick_tool_canonical_tools_execution(self, mock_pipeline):
        """Canonical tools execute cleanly, update held_tool, and restore IDLE state."""
        for tool in ("scalpel", "tweezers", "forceps"):
            mock_pipeline.reset_mock()
            mock_pipeline.return_value = MissionResult(
                success=True,
                target=tool,
                phase="completed",
                message=f"{tool} handover complete",
                grip_detected=True,
                handover_released=True,
                elapsed_time_s=1.1,
            )
            self.context.state = RobotState.IDLE
            cmd = {
                "command_id": f"cmd_pick_{tool}",
                "intent": "pick_tool",
                "status": "EXECUTE",
                "slots": {"tool_identifier": tool},
            }
            res = handle_actuator_command(self.context, cmd)
            self.assertTrue(res["success"])
            self.assertFalse(res["rejected"])
            self.assertEqual(res["tool"], tool)
            self.assertEqual(self.context.held_tool, tool)
            self.assertEqual(self.context.state, RobotState.IDLE)
            mock_pipeline.assert_called_once()

    @patch("src.actuators.handlers.tool_handlers.ToolRetrievalPipeline.execute")
    def test_pick_tool_failure_enters_fault_state(self, mock_pipeline):
        """Failed pick_tool transitions context to FAULT state with error recorded."""
        mock_pipeline.return_value = MissionResult(
            success=False,
            target="scissors",
            phase="grasp_failed",
            message="Grasp verification failed: grip not detected",
            grip_detected=False,
            handover_released=False,
            elapsed_time_s=2.5,
        )

        cmd = {
            "command_id": "cmd_pick_fail",
            "intent": "pick_tool",
            "status": "EXECUTE",
            "slots": {"tool_identifier": "scissors"},
        }
        res = handle_actuator_command(self.context, cmd)
        self.assertFalse(res["success"])
        self.assertEqual(self.context.state, RobotState.FAULT)
        self.assertIn("Grasp verification failed", self.context.last_error)

    def test_reset_camera_success_and_mode_transition(self):
        """reset_camera moves to camera_start_pose and transitions mode to CAMERA_LIGHT."""
        self.assertIn("reset_camera", ACTUATOR_HANDLERS)
        cmd = {
            "command_id": "cmd_reset_cam_001",
            "intent": "reset_camera",
            "category": "CAMERA_LIGHT",
            "status": "EXECUTE",
            "slots": {},
        }
        res = handle_actuator_command(self.context, cmd)
        self.assertTrue(res["success"])
        self.assertFalse(res["rejected"])
        self.assertEqual(res["intent"], "reset_camera")
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)

        expected_joints = self.context.waypoints["camera_start_pose"]["joints_rad"]
        self.mock_rtde_c.moveJ.assert_called()
        self.assertEqual(self.mock_rtde_c.moveJ.call_args[0][0], expected_joints)
        self.mock_gripper.safe_close.assert_called()
        self.mock_gripper.close.assert_not_called()

        # park_arm from CAMERA_LIGHT should succeed and restore TOOL_HANDLING mode
        res_park = handle_actuator_command(
            self.context,
            {"command_id": "cmd_park_from_cam", "intent": "park_arm", "status": "EXECUTE", "slots": {}},
        )
        self.assertTrue(res_park["success"])
        self.assertEqual(self.context.mode, OperationalMode.TOOL_HANDLING)

    def test_reset_camera_rejected_when_holding_tool_or_unexpected_slots(self):
        """reset_camera is rejected if a surgical tool is held or unexpected slots are passed."""
        self.context.held_tool = "scalpel"
        res_held = handle_actuator_command(
            self.context,
            {"command_id": "cmd_reset_cam_held", "intent": "reset_camera", "status": "EXECUTE", "slots": {}},
        )
        self.assertFalse(res_held["success"])
        self.assertTrue(res_held["rejected"])
        self.assertIn("scalpel", res_held["reason"])

        self.context.held_tool = None
        res_slots = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_reset_cam_slots",
                "intent": "reset_camera",
                "status": "EXECUTE",
                "slots": {"direction": "LEFT"},
            },
        )
        self.assertFalse(res_slots["success"])
        self.assertTrue(res_slots["rejected"])
        self.assertIn("no slots", res_slots["reason"])

    def test_reset_camera_aborted_preserves_emergency(self):
        """Emergency abort during reset_camera preserves RobotState.EMERGENCY."""
        def _abort_and_emg(*args, **kwargs):
            self.context.trigger_abort()
            self.context.transition_to(RobotState.EMERGENCY, error="Halt during reset_camera")

        self.mock_rtde_c.moveJ.side_effect = _abort_and_emg
        res = handle_actuator_command(
            self.context,
            {"command_id": "cmd_reset_cam_abort", "intent": "reset_camera", "status": "EXECUTE", "slots": {}},
        )
        self.assertFalse(res["success"])
        self.assertEqual(self.context.state, RobotState.EMERGENCY)

    def test_move_camera_gating_execution_and_boundary_rejection(self):
        """move_camera requires CAMERA_LIGHT, uses fixed 0.05 m/s moveL, and keeps IDLE on rejection."""
        self.assertIn("move_camera", ACTUATOR_HANDLERS)

        # 1. Rejected in TOOL_HANDLING mode
        res_mode = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_move_cam_wrong_mode",
                "intent": "move_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "LEFT", "distance_cm": 10.0},
            },
        )
        self.assertFalse(res_mode["success"])
        self.assertTrue(res_mode["rejected"])

        # Switch to CAMERA_LIGHT and configure realistic camera_start_pose telemetry on mocks
        self.context.switch_mode(OperationalMode.CAMERA_LIGHT)
        cam_q = self.context.waypoints["camera_start_pose"]["joints_rad"]
        cam_tcp = self.context.waypoints["camera_start_pose"]["tcp_pose"]
        self.mock_rtde_r.getActualQ.return_value = cam_q
        self.mock_rtde_r.getActualTCPPose.return_value = cam_tcp
        self.mock_rtde_c.getInverseKinematics.side_effect = lambda pose, qnear=None: list(qnear)
        self.mock_rtde_c.moveL.return_value = True

        # 2. Valid non-default move_camera (12.5 cm) executes moveL at fixed speed=0.05
        res_ok = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_move_cam_ok",
                "intent": "move_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "LEFT", "distance_cm": 12.5},
            },
        )
        self.assertTrue(res_ok["success"])
        self.assertEqual(res_ok["direction"], "LEFT")
        self.assertEqual(res_ok["distance_cm"], 12.5)
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)
        self.mock_rtde_c.moveL.assert_called_once()
        from src.actuators.control.motion_primitives import CAMERA_MOVE_SPEED_M_S
        self.assertEqual(self.mock_rtde_c.moveL.call_args.kwargs["speed"], CAMERA_MOVE_SPEED_M_S)

        # 3. Boundary violation (near floor Z=0.09, FORWARD plunges below Z_min=0.08) rejects cleanly in IDLE
        self.mock_rtde_c.moveL.reset_mock()
        low_tcp = [cam_tcp[0], cam_tcp[1], 0.09, cam_tcp[3], cam_tcp[4], cam_tcp[5]]
        self.mock_rtde_r.getActualTCPPose.return_value = low_tcp
        res_rej = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_move_cam_floor",
                "intent": "move_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "FORWARD", "distance_cm": 10.0},
            },
        )
        self.assertFalse(res_rej["success"])
        self.assertTrue(res_rej["rejected"])
        self.assertIn("safety floor", res_rej["reason"])
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)
        self.mock_rtde_c.moveL.assert_not_called()

    def test_tilt_camera_gating_execution_and_rejections(self):
        """tilt_camera requires CAMERA_LIGHT, validates slots/cone, uses moveL, and stays IDLE on rejection."""
        self.assertIn("tilt_camera", ACTUATOR_HANDLERS)

        # 1. Rejected in TOOL_HANDLING mode
        res_mode = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_tilt_wrong_mode",
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "DOWN", "angle_deg": 15.0},
            },
        )
        self.assertFalse(res_mode["success"])
        self.assertTrue(res_mode["rejected"])

        # Switch to CAMERA_LIGHT with realistic camera_start_pose telemetry
        self.context.switch_mode(OperationalMode.CAMERA_LIGHT)
        cam_q = self.context.waypoints["camera_start_pose"]["joints_rad"]
        cam_tcp = self.context.waypoints["camera_start_pose"]["tcp_pose"]
        self.mock_rtde_r.getActualQ.return_value = cam_q
        self.mock_rtde_r.getActualTCPPose.return_value = cam_tcp
        self.mock_rtde_c.getInverseKinematics.side_effect = lambda pose, qnear=None: list(qnear)
        self.mock_rtde_c.moveL.return_value = True

        # 2. Invalid direction / out-of-range angle rejects without moving
        res_bad_dir = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_tilt_bad_dir",
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "FORWARD", "angle_deg": 15.0},
            },
        )
        self.assertTrue(res_bad_dir["rejected"])
        res_bad_ang = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_tilt_bad_ang",
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "UP", "angle_deg": 60.0},
            },
        )
        self.assertTrue(res_bad_ang["rejected"])
        self.mock_rtde_c.moveL.assert_not_called()

        # 3. Default angle_deg (15.0) executes moveL at speed=0.15 and returns to IDLE
        res_ok = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_tilt_default",
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "DOWN"},
            },
        )
        self.assertTrue(res_ok["success"])
        self.assertEqual(res_ok["direction"], "DOWN")
        self.assertEqual(res_ok["angle_deg"], 15.0)
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.assertEqual(self.context.mode, OperationalMode.CAMERA_LIGHT)
        self.mock_rtde_c.moveL.assert_called_once()
        from src.actuators.control.motion_primitives import CAMERA_TILT_SPEED_M_S
        self.assertEqual(self.mock_rtde_c.moveL.call_args.kwargs["speed"], CAMERA_TILT_SPEED_M_S)

        # 4. Cumulative tilt cone violation (> 60 deg from camera_start_pose) rejects cleanly in IDLE
        import math
        from src.actuators.kinematics import compute_camera_tilt, load_camera_extrinsics

        t_tcp_cam = load_camera_extrinsics()
        already_tilted = compute_camera_tilt(cam_tcp, "DOWN", math.radians(45.0), t_tcp_cam)
        self.mock_rtde_r.getActualTCPPose.return_value = already_tilted
        self.mock_rtde_c.moveL.reset_mock()

        res_cone = handle_actuator_command(
            self.context,
            {
                "command_id": "cmd_tilt_cone",
                "intent": "tilt_camera",
                "category": "CAMERA_LIGHT",
                "status": "EXECUTE",
                "slots": {"direction": "DOWN", "angle_deg": 30.0},
            },
        )
        self.assertFalse(res_cone["success"])
        self.assertTrue(res_cone["rejected"])
        self.assertIn("tilt cone", res_cone["reason"].lower())
        self.assertEqual(self.context.state, RobotState.IDLE)
        self.mock_rtde_c.moveL.assert_not_called()


if __name__ == "__main__":
    unittest.main()
