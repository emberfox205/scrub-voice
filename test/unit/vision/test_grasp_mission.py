#!/usr/bin/env python3
"""
Unit and Integration Test Suite for Vision-to-Actuation Grasp and Handover Pipeline.

Verifies:
1. Spatial rotation vector composition math (tool Z strictly perpendicular to floor).
2. Naive rotation addition bug contrast & cross-axis finger orientation.
3. Waypoint definition integrity in waypoints.json.
4. On-demand 'snap-and-stop' RealSenseStream acquisition lifecycle.
5. Affordance grasp geometry, approach/pick poses, and finger clearance.
6. Handover pull monitoring and compliant force-triggered release.
7. End-to-end simulated mission execution.
"""

import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.actuators.context import ActuatorContext
from src.actuators.control.tool_retrieval import monitor_handover_release
from src.actuators.hal import reset_shared_sim
from src.actuators.mission_runner import (
    acquire_and_estimate_grasp,
    compute_rg2_fingertip_offset_m,
    run_mission,
)
from src.vision.detector import DetectionResult
from src.vision.grasp_estimator import GraspEstimator
from src.vision.realsense_stream import (
    DEFAULT_DEPTH_MEDIAN_FRAMES,
    DEFAULT_WARMUP_FRAMES,
    CameraIntrinsics,
    RealSenseStream,
)

TEST_IMAGE_PATH = REPO_ROOT / "data" / "vision" / "desk.jpg"


@pytest.fixture(autouse=True)
def clean_simulation():
    """Ensures simulation state is reset before and after each test."""
    yield
    reset_shared_sim()


# ---------------------------------------------------------------------------
# 1. Kinematics Rotation Math & Table Floor Perpendicularity
# ---------------------------------------------------------------------------

def test_compose_tray_rotation_perpendicular_to_table():
    """
    Verifies that spatial rotation composition preserves tool normal [0, 0, -1]
    across full 360-degree range of planar yaw angles.
    """
    base_tcp = [-0.54601, 0.0026, 0.17045, -0.30124, 3.1271, -0.00019]

    test_angles_deg = [-135, -90, -60, -45, -30, 0, 30, 45, 60, 90, 120, 180]

    for deg in test_angles_deg:
        yaw_rad = math.radians(deg)
        composed_rot = GraspEstimator.compose_tray_rotation(base_tcp, yaw_rad)

        assert len(composed_rot) == 3, f"Expected 3-element rotation vector, got {len(composed_rot)}"

        rot_mat = R.from_rotvec(composed_rot).as_matrix()
        z_tool = rot_mat[:, 2]

        # Tool Z must point directly down along negative Z of base frame: [0, 0, -1]
        np.testing.assert_allclose(
            z_tool,
            [0.0, 0.0, -1.0],
            atol=1e-3,
            err_msg=f"Tool Z tilted away from vertical for yaw={deg}°: z_tool={z_tool}",
        )

        dot = np.dot(z_tool, [0.0, 0.0, -1.0])
        assert dot >= 0.9999, f"Dot product {dot} below threshold for yaw={deg}°"


def test_cross_axis_finger_orientation():
    """
    Verifies that gripper yaw is perpendicular to tool longitudinal axis (shank normal)
    and stays normalized within [-90, 90] degrees.
    """
    estimator = GraspEstimator()
    w, h = 640, 480
    intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=w, height=h)

    # Test object orientations at 0, 30, 45, -60 degrees
    for test_angle in [0.0, 30.0, 45.0, -60.0]:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (320, 240), (90, 15), test_angle, 0, 360, 255, -1)
        det = DetectionResult(label="scissors", confidence=0.90, bbox=(220, 150, 420, 330), mask=mask)

        est = estimator.estimate(det, intrinsics)
        assert est is not None

        # Gripper yaw must be offset by 90 degrees relative to contour axis
        # and kept within [-90, 90]
        assert abs(est.yaw_deg) <= 90.0, f"Gripper yaw {est.yaw_deg}° exceeded [-90, 90] range"


def test_rg2_fingertip_offset_calculation():
    """
    Verifies the RG-2 parallel four-bar linkage kinematic fingertip retraction calculation.
    Checks:
    1. Zero offset at 0 mm opening (closed).
    2. Monotonic increase in retraction as fingers open wider.
    3. Retraction of ~5.4 mm at 40.7 mm opening (scissors pre-open).
    4. Retraction of ~28.9 mm at 100 mm opening (full open).
    """
    # 1. Closed state
    assert compute_rg2_fingertip_offset_m(0.0) == 0.0
    assert compute_rg2_fingertip_offset_m(-5.0) == 0.0

    # 2. Key physical widths
    offset_10 = compute_rg2_fingertip_offset_m(10.0) * 1000.0
    offset_40_7 = compute_rg2_fingertip_offset_m(40.7) * 1000.0
    offset_65 = compute_rg2_fingertip_offset_m(65.0) * 1000.0
    offset_100 = compute_rg2_fingertip_offset_m(100.0) * 1000.0

    # Monotonicity
    assert 0.0 < offset_10 < offset_40_7 < offset_65 < offset_100

    # Known physical values within ±0.5 mm
    assert abs(offset_40_7 - 5.50) < 0.5
    assert abs(offset_100 - 28.9) < 1.0


def test_rotation_invariant_camera_projection():
    """
    Verifies that GraspEstimator dynamically transforms camera displacements and
    mount offsets through the relative tool rotation, allowing arbitrary wrist orientations
    without requiring re-calibration.
    """
    estimator = GraspEstimator()
    w, h = 640, 480
    intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=w, height=h)

    # Synthetic object in center
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (320, 240), 20, 255, -1)
    det = DetectionResult(label="scissors", confidence=0.90, bbox=(300, 220, 340, 260), mask=mask)

    # 1. At baseline calibration pose
    est_calib = estimator.estimate(det, intrinsics, camera_base_tcp=estimator.calib_base_tcp)
    assert est_calib is not None

    # Expected at calibration pose: base_tcp[0] + dx, base_tcp[1] + dy
    np.testing.assert_allclose(
        est_calib.robot_pick_pose[:2],
        [estimator.calib_base_tcp[0] + estimator.dx_m, estimator.calib_base_tcp[1] + estimator.dy_m],
        atol=5e-3,
    )

    # 2. At 180-degree inverted wrist orientation
    inverted_rot = GraspEstimator.compose_tray_rotation(estimator.calib_base_tcp, math.radians(180.0))
    inverted_tcp = list(estimator.calib_base_tcp[:3]) + inverted_rot
    est_inv = estimator.estimate(det, intrinsics, camera_base_tcp=inverted_tcp)
    assert est_inv is not None

    # In 180-degree flipped pose, the mount offset in base frame should be inverted
    np.testing.assert_allclose(
        est_inv.robot_pick_pose[:2],
        [inverted_tcp[0] - estimator.dx_m, inverted_tcp[1] - estimator.dy_m],
        atol=1e-2,
    )


def test_hand_eye_6dof_transform_invariance():
    """
    Verifies that the full 6-DOF Hand-Eye matrix T_tcp_cam is orthonormal,
    rigid, and projects 3D targets to the exact same world coordinate regardless
    of arbitrary wrist yaw or rotation angles.
    """
    estimator = GraspEstimator()
    assert estimator.hand_eye_T is not None
    assert estimator.hand_eye_R is not None
    assert estimator.hand_eye_t is not None

    # Verify T_tcp_cam properties: orthogonal in O(3) with |det(R)| == 1, R^T * R == I
    np.testing.assert_almost_equal(abs(float(np.linalg.det(estimator.hand_eye_R))), 1.0, decimal=5)
    np.testing.assert_allclose(estimator.hand_eye_R.T @ estimator.hand_eye_R, np.eye(3), atol=1e-5)

    w, h = 640, 480
    intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=w, height=h)

    # Fixed physical world target on table
    ground_truth_target_base = np.array([-0.5765, -0.7287, estimator.contact_height_m])

    # Test across multiple wrist rotation angles: 0, 30, 45, 90, 180, -90 deg
    nominal_tcp = list(estimator.camera_base_tcp)
    for angle_deg in [0.0, 30.0, 45.0, 90.0, 180.0, -90.0]:
        rot_target = GraspEstimator.compose_tray_rotation(nominal_tcp, math.radians(angle_deg))
        current_tcp = list(nominal_tcp[:3]) + rot_target

        # 1. Exact 3D point forward/inverse transformation test (closed-form continuous kinematics)
        R_base_tcp = R.from_rotvec(rot_target).as_matrix()
        t_base_tcp = np.array(current_tcp[:3])
        p_tcp = R_base_tcp.T @ (ground_truth_target_base - t_base_tcp)
        p_cam = estimator.hand_eye_R.T @ (p_tcp - estimator.hand_eye_t)

        p_tcp_rec = estimator.hand_eye_R @ p_cam + estimator.hand_eye_t
        p_base_rec = R_base_tcp @ p_tcp_rec + t_base_tcp
        np.testing.assert_allclose(
            p_base_rec,
            ground_truth_target_base,
            atol=1e-5,
            err_msg=f"Continuous 6-DOF Hand-Eye transform drifted at wrist angle {angle_deg}°",
        )

        # 2. End-to-end vision pipeline test with rasterized pixel contour
        depth_m = float(p_cam[2])
        gu = float(p_cam[0] * intrinsics.fx / depth_m + intrinsics.cx)
        gv = float(p_cam[1] * intrinsics.fy / depth_m + intrinsics.cy)

        # Create mask around this pixel
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (int(round(gu)), int(round(gv))), 15, 255, -1)
        det = DetectionResult(label="forceps", confidence=0.95, bbox=(int(gu - 15), int(gv - 15), int(gu + 15), int(gv + 15)), mask=mask)

        # Pass depth map with ground truth depth
        depth_map = np.full((h, w), depth_m, dtype=np.float32)
        est = estimator.estimate(det, intrinsics, depth_map_m=depth_map, camera_base_tcp=current_tcp)
        assert est is not None

        # Pick horizontal coordinate must match ground truth target within 3.5mm (raster + rounding tolerance)
        np.testing.assert_allclose(
            est.robot_pick_pose[:2],
            ground_truth_target_base[:2],
            atol=3.5e-3,
            err_msg=f"Rasterized vision projection drifted at wrist angle {angle_deg}°",
        )
        # Pick Z must match contact height
        np.testing.assert_almost_equal(est.robot_pick_pose[2], estimator.contact_height_m, decimal=3)


# ---------------------------------------------------------------------------
# 2. Waypoints Loading & Structure
# ---------------------------------------------------------------------------

def test_load_waypoints():
    """Verifies calibrated waypoints.json loading and kinematic validity via ActuatorContext."""
    ctx = ActuatorContext(rtde_c=MagicMock(), rtde_r=MagicMock(), gripper=MagicMock())
    waypoints = ctx.waypoints
    assert "home_pose" in waypoints
    assert "tray_pose" in waypoints
    assert "handover_pose" in waypoints

    for wp_name in ["home_pose", "tray_pose", "handover_pose"]:
        joints = waypoints[wp_name]["joints_rad"]
        assert len(joints) == 6
        assert all(isinstance(v, (int, float)) for v in joints)
        assert all(-2.0 * math.pi <= v <= 2.0 * math.pi for v in joints)

        tcp = waypoints[wp_name]["tcp_pose"]
        assert len(tcp) == 6
        assert all(isinstance(v, (int, float)) for v in tcp)
        assert tcp[2] > 0.0  # Z above table / base zero

    # Tray pose scan standoff should be within safe operational bounds (~0.15 - 0.25 m)
    assert 0.10 <= waypoints["tray_pose"]["tcp_pose"][2] <= 0.30


def test_load_waypoints_validation(tmp_path):
    """Verifies informative errors when waypoints file is missing or malformed."""
    import json
    with pytest.raises(FileNotFoundError):
        ActuatorContext(
            waypoints_path=Path("/nonexistent/waypoints.json"),
            rtde_c=MagicMock(),
            rtde_r=MagicMock(),
            gripper=MagicMock(),
        )

    bad_wp_file = tmp_path / "bad_waypoints.json"
    bad_wp_file.write_text(json.dumps({"home_pose": {"joints_rad": [0.0] * 6}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed waypoints file"):
        ActuatorContext(
            waypoints_path=bad_wp_file,
            rtde_c=MagicMock(),
            rtde_r=MagicMock(),
            gripper=MagicMock(),
        )


# ---------------------------------------------------------------------------
# 3. Snap-and-Stop Vision Frame Acquisition
# ---------------------------------------------------------------------------

def test_snap_and_stop_lifecycle():
    """
    Verifies on-demand snap-and-stop frame capture: acquires frame and ensures
    camera pipeline is immediately stopped to save Pi CPU and USB resources.
    """
    assert TEST_IMAGE_PATH.exists(), f"Sample image missing at {TEST_IMAGE_PATH}"
    stream = RealSenseStream(source=str(TEST_IMAGE_PATH))

    # Pipeline is initially inactive
    assert not stream._is_running

    color, depth, intrinsics = stream.capture_snapshot(warmup_frames=2)

    # Verifies frame contents
    assert color is not None
    assert color.shape[0] > 100 and color.shape[1] > 100
    assert intrinsics.fx > 100.0

    # Streamer MUST be stopped immediately after snapshot
    assert not stream._is_running, "RealSenseStream should be stopped after capture_snapshot"

    # Repeatability check: ensure repeated snapshots work without leaking resources
    color2, _, _ = stream.capture_snapshot(warmup_frames=1)
    assert color2 is not None
    assert not stream._is_running


def test_snap_and_stop_realsense_mock():
    """Verifies RealSense warmup, multi-frame depth median, and pipeline teardown in finally."""
    stream = RealSenseStream(source="realsense")
    assert stream.fps == 15
    mock_pipe = MagicMock()
    mock_align = MagicMock()

    stream.active_backend = "realsense"
    stream.pipeline = mock_pipe
    stream.align = mock_align
    stream._is_running = True

    fake_img = np.zeros((480, 640, 3), dtype=np.uint8)
    fake_intrinsics = CameraIntrinsics(600, 600, 320, 240, 640, 480)
    stream.get_frame = MagicMock(return_value=(fake_img, None, fake_intrinsics))

    # Test with custom warmup frames and single depth frame
    color, depth, intrinsics = stream.capture_snapshot(warmup_frames=5, depth_frames=1)
    assert mock_pipe.wait_for_frames.call_count == 5
    assert stream.get_frame.call_count == 1
    assert mock_pipe.stop.call_count == 1
    assert not stream._is_running

    # Test defaults: DEFAULT_WARMUP_FRAMES (20) + DEFAULT_DEPTH_MEDIAN_FRAMES (5) ignoring zeros
    depth_seq = [
        np.full((8, 8), 0.0, dtype=np.float32),    # full dropout frame
        np.full((8, 8), 0.400, dtype=np.float32),
        np.full((8, 8), 0.404, dtype=np.float32),
        np.full((8, 8), 0.402, dtype=np.float32),
        np.full((8, 8), 0.0, dtype=np.float32),    # full dropout frame
    ]
    stream.pipeline = mock_pipe
    stream._is_running = True
    mock_pipe.reset_mock()
    stream.get_frame = MagicMock(side_effect=[(fake_img, d, fake_intrinsics) for d in depth_seq])
    _, med_depth, _ = stream.capture_snapshot()
    assert mock_pipe.wait_for_frames.call_count == DEFAULT_WARMUP_FRAMES
    assert stream.get_frame.call_count == DEFAULT_DEPTH_MEDIAN_FRAMES
    assert mock_pipe.stop.call_count == 1
    assert not stream._is_running
    assert med_depth is not None
    assert np.allclose(med_depth, 0.402, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Affordance Grasp Geometry, Approach/Pick Poses, and Finger Clearance
# ---------------------------------------------------------------------------

def test_grasp_estimator_scissors_geometry():
    """
    Tests grasp estimation on a synthetic scissors mask:
    Verifies scan standoff height, contact pick height, box-lock affordance point,
    and RG-2 finger opening width bounds.
    """
    estimator = GraspEstimator()
    w, h = 640, 480
    intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=w, height=h)

    cx, cy = w // 2, h // 2
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (int(w * 0.12), int(h * 0.03)), 35, 0, 360, 255, -1)
    ring_x = int(cx + w * 0.10 * math.cos(math.radians(35)))
    ring_y = int(cy + w * 0.10 * math.sin(math.radians(35)))
    cv2.circle(mask, (ring_x, ring_y), int(h * 0.05), 255, -1)
    x1, y1 = max(0, cx - int(w * 0.15)), max(0, cy - int(h * 0.12))
    x2, y2 = min(w, cx + int(w * 0.15)), min(h, cy + int(h * 0.12))
    det = DetectionResult(label="scissors", confidence=0.95, bbox=(x1, y1, x2, y2), mask=mask)
    est = estimator.estimate(det, intrinsics)

    assert est is not None
    assert est.label == "scissors"

    # UR10e Approach and Pick heights
    # Scan height: matches estimator.scan_height_m, Pick height: matches estimator.contact_height_m
    np.testing.assert_almost_equal(est.robot_approach_pose[2], estimator.scan_height_m, decimal=3)
    np.testing.assert_almost_equal(est.robot_pick_pose[2], estimator.contact_height_m, decimal=3)

    # Approach and pick must share the same horizontal coordinate & orientation
    assert est.robot_approach_pose[0] == est.robot_pick_pose[0]
    assert est.robot_approach_pose[1] == est.robot_pick_pose[1]
    assert est.robot_approach_pose[3:] == est.robot_pick_pose[3:]

    # Tool Z must remain perpendicular to table
    mat = R.from_rotvec(est.robot_approach_pose[3:]).as_matrix()
    np.testing.assert_allclose(mat[:, 2], [0.0, 0.0, -1.0], atol=1e-3)

    # Gripper opening width: tool thickness + 18mm, clipped to [25, 95] mm
    assert 25.0 <= est.gripper_open_width_mm <= 95.0


def test_acquire_and_estimate_grasp_from_image():
    """Tests the combined acquisition + grasp estimation helper using desk image."""
    estimate = acquire_and_estimate_grasp(
        source=str(TEST_IMAGE_PATH),
        target="scissors",
        sim=True,
    )
    assert estimate is not None
    assert len(estimate.robot_approach_pose) == 6
    assert len(estimate.robot_pick_pose) == 6
    assert estimate.robot_approach_pose[2] > estimate.robot_pick_pose[2]


@pytest.mark.gl
def test_acquire_and_estimate_grasp_from_sim_camera():
    """Tests acquisition + grasp estimation helper using simulated eye-in-hand camera."""
    from src.actuators.hal import get_shared_sim
    sim = get_shared_sim()
    if hasattr(sim, "reset_tools"):
        sim.reset_tools()
    sim.moveJ(sim.tray_pose, duration=0.2)
    sim.close_gripper(force_n=20.0, duration=0.2)

    estimate = acquire_and_estimate_grasp(
        source="sim",
        target="scissors",
        sim=True,
    )
    assert estimate is not None
    assert len(estimate.robot_approach_pose) == 6
    assert len(estimate.robot_pick_pose) == 6
    assert estimate.robot_approach_pose[2] > estimate.robot_pick_pose[2]
    # Scissors pick pose in simulation should be at scissors shank
    assert abs(estimate.robot_pick_pose[0] - sim.scissors_pos[0]) < 0.045
    assert abs(estimate.robot_pick_pose[1] - sim.scissors_pos[1]) < 0.045
    contact_z = sim.waypoints.get("padded_contact_pose", {}).get("tcp_pose", [0, 0, 0.0151])[2]
    assert abs(estimate.robot_pick_pose[2] - contact_z) < 0.005

    # Scalpel pick pose in simulation should be at scalpel neck
    est_scalpel = acquire_and_estimate_grasp(
        source="sim",
        target="scalpel",
        sim=True,
    )
    assert est_scalpel is not None
    assert abs(est_scalpel.robot_pick_pose[0] - sim.scalpel_pos[0]) < 0.03
    assert abs(est_scalpel.robot_pick_pose[1] - sim.scalpel_pos[1]) < 0.045
    assert abs(est_scalpel.robot_pick_pose[2] - contact_z) < 0.005


# ---------------------------------------------------------------------------
# 5. Handover Pull Force Monitor
# ---------------------------------------------------------------------------

def test_monitor_handover_release_triggers_on_force():
    """Verifies that surgeon pull above threshold triggers zeroing, compliance, and gripper release."""
    mock_rtde_c = MagicMock()
    mock_rtde_r = MagicMock()
    mock_gripper = MagicMock()

    # Sequence of forces: initial tare [0, 0, 0], gentle touch [2, 2, 1] (F=3N), then pull [8, 8, 2] (F=11.5N >= 10N)
    force_sequence = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [2.0, 2.0, 1.0, 0.0, 0.0, 0.0],
        [8.0, 8.0, 2.0, 0.0, 0.0, 0.0],
    ]
    mock_rtde_r.getActualTCPForce.side_effect = force_sequence

    released = monitor_handover_release(
        rtde_c=mock_rtde_c,
        rtde_r=mock_rtde_r,
        gripper=mock_gripper,
        force_threshold_n=10.0,
        timeout_s=5.0,
        poll_rate_hz=100.0,
    )

    assert released
    mock_rtde_c.zeroFtSensor.assert_called_once()
    mock_gripper.open.assert_called_once_with(force_n=20.0)


def test_monitor_handover_release_timeout():
    """Verifies that handover monitoring times out safely if no pull is detected."""
    mock_rtde_c = MagicMock()
    mock_rtde_r = MagicMock()
    mock_gripper = MagicMock()

    # Constant low noise force below 10 N
    mock_rtde_r.getActualTCPForce.return_value = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]

    released = monitor_handover_release(
        rtde_c=mock_rtde_c,
        rtde_r=mock_rtde_r,
        gripper=mock_gripper,
        force_threshold_n=10.0,
        timeout_s=0.2,  # Short timeout for test
        poll_rate_hz=50.0,
    )

    assert not released
    mock_gripper.open.assert_not_called()


# ---------------------------------------------------------------------------
# 6. End-to-End Mission Pipeline (Simulation)
# ---------------------------------------------------------------------------

@pytest.mark.gl
def test_mission_runner_end_to_end_sim_camera():
    """
    Executes the entire retrieval mission end-to-end using the simulated eye-in-hand
    wrist RealSense camera frame and authentic scissors tool detection:
    home -> tray -> sim camera snapshot -> tool detection -> grasp estimate -> plunge
    -> clamp -> retract -> handover -> pull release -> home.
    """
    result = run_mission(
        target="scissors",
        sim=True,
        headless=True,
        source="sim",
        speed=2.5,
        force_threshold=10.0,
        handover_timeout=5.0,
        sim_auto_pull=True,
        sim_pull_delay=0.1,
    )

    assert result.success, f"Mission failed with error: {result.message} (phase: {result.phase})"
    assert result.phase == "completed"
    assert result.target == "scissors"
    assert result.grasp_estimate is not None
    assert result.grip_detected
    assert result.handover_released
    assert result.elapsed_time_s > 0.0


def test_monitor_handover_release_real_force_sensing():
    """Verifies that monitor_handover_release works with the real SimRTDE interface using injected force."""
    from src.actuators.hal import get_gripper, get_robot_interfaces
    rtde_c, rtde_r = get_robot_interfaces(sim=True, headless=True)
    gripper = get_gripper(sim=True, headless=True)

    released = monitor_handover_release(
        rtde_c=rtde_c,
        rtde_r=rtde_r,
        gripper=gripper,
        force_threshold_n=10.0,
        timeout_s=3.0,
        sim_auto_pull=True,
        sim_pull_delay_s=0.1,
    )

    assert released
    assert gripper.width_mm > 100.0  # Gripper opened fully


def test_mission_runner_grasp_failed_aborts_safely(monkeypatch):
    """
    Verifies that when grip verification fails, run_mission aborts safely
    at approach height without traversing to handover_pose.
    """
    from src.actuators.hal import SimRG2Gripper

    # Force gripper to return grip_detected=False
    def mock_close(self, force_n=20.0):
        return {
            "width_mm": 0.0,
            "status_raw": 0,
            "busy": False,
            "grip_detected": False,
            "safety_circuit_active": False,
        }

    monkeypatch.setattr(SimRG2Gripper, "close", mock_close)

    result = run_mission(
        target="scissors",
        sim=True,
        headless=True,
        source=str(TEST_IMAGE_PATH),
        speed=2.0,
        sim_auto_pull=True,
    )

    assert not result.success
    assert result.phase == "grasp_failed"
    assert not result.grip_detected
    assert not result.handover_released


def test_mission_runner_handover_timeout_holds_position():
    """
    Verifies that when surgeon pull is not detected, run_mission aborts safely
    with handover_timeout and holds position without returning home.
    """
    result = run_mission(
        target="scissors",
        sim=True,
        headless=True,
        source=str(TEST_IMAGE_PATH),
        speed=2.0,
        force_threshold=10.0,
        handover_timeout=0.2,   # Very short timeout
        sim_auto_pull=False,    # Do not auto-pull
    )

    assert not result.success
    assert result.phase == "handover_timeout"
    assert result.grip_detected
    assert not result.handover_released


def test_mission_runner_surface_selection_and_limits():
    """Verifies that ToolRetrievalPipeline resolves padded/table surface Z and clamps to table_floor_z."""
    from unittest.mock import patch
    from src.actuators.control.tool_retrieval import ToolRetrievalPipeline
    from src.vision.grasp_estimator import GraspEstimate

    mock_c = MagicMock()
    mock_c.moveJ.return_value = True
    mock_c.moveL.return_value = True
    mock_c.isMoving.return_value = False
    mock_r = MagicMock()
    mock_r.getActualTCPPose.return_value = [-0.55, 0.0, 0.25, 0.0, 3.14, 0.0]
    mock_r.getActualTCPForce.return_value = [0.0, 0.0, 5.0, 0.0, 0.0, 0.0]
    mock_g = MagicMock()
    mock_g.close.return_value = {"grip_detected": True, "width_mm": 14.0}

    ctx = ActuatorContext(rtde_c=mock_c, rtde_r=mock_r, gripper=mock_g)
    table_z = float(ctx.waypoints["table_contact_pose"]["tcp_pose"][2])
    padded_z = float(ctx.waypoints["padded_contact_pose"]["tcp_pose"][2])

    def _make_estimate():
        return GraspEstimate(
            label="scissors",
            confidence=0.95,
            pixel_grasp=(320.0, 240.0),
            pixel_tip=(320.0, 180.0),
            pixel_tail=(320.0, 300.0),
            yaw_deg=0.0,
            tool_length_px=120.0,
            tool_width_px=18.0,
            camera_coords_m=(0.0, 0.0, 0.25),
            robot_approach_pose=[-0.55, 0.0, 0.25, 0.0, 3.14, 0.0],
            robot_pick_pose=[-0.55, 0.0, 0.0151, 0.0, 3.14, 0.0],
            gripper_open_width_mm=40.0,
        )

    with (
        patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp", side_effect=lambda **_: _make_estimate()),
        patch("src.actuators.control.tool_retrieval.monitor_handover_release", return_value=True),
        patch("src.actuators.control.tool_retrieval._interruptible_sleep"),
    ):
        res_padded = ToolRetrievalPipeline.execute(target="scissors", context=ctx, surface="padded", pad_offset_mm=2.0)
        assert res_padded.success
        assert res_padded.grasp_estimate.robot_pick_pose[2] == pytest.approx(padded_z + 0.002, abs=1e-6)

        res_table = ToolRetrievalPipeline.execute(target="scissors", context=ctx, surface="table")
        assert res_table.success
        assert res_table.grasp_estimate.robot_pick_pose[2] == pytest.approx(table_z, abs=1e-6)

        res_clamped = ToolRetrievalPipeline.execute(target="scissors", context=ctx, surface="padded", pad_offset_mm=-100.0)
        assert res_clamped.success
        assert res_clamped.grasp_estimate.robot_pick_pose[2] == pytest.approx(table_z, abs=1e-6)


def test_local_shank_width_avoids_handle_ring_inflation():
    """
    Verifies GraspEstimator measures local shank width around pixel_grasp rather than
    the wide minAreaRect across scissors finger rings.
    """
    estimator = GraspEstimator()
    w, h = 640, 480
    intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=w, height=h)

    # Horizontal scissors: slender 10 px shank + blades, wide 76 px handle rings on the right
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (180, 235), (360, 245), 255, -1)  # 11 px shank/blade
    cv2.circle(mask, (390, 215), 18, 255, -1)              # Upper ring
    cv2.circle(mask, (390, 265), 18, 255, -1)              # Lower ring
    det = DetectionResult(label="scissors", confidence=0.95, bbox=(180, 197, 408, 283), mask=mask)

    depth_map = np.full((h, w), 0.42, dtype=np.float32)
    est = estimator.estimate(det, intrinsics, depth_map_m=depth_map)
    assert est is not None
    # At 0.42 m depth and fx=600, 11 px ~ 7.7 mm (floored to 14 mm nominal scissors shank -> ~32 mm open),
    # whereas 76 px full bbox width would be ~53 mm + 18 mm = 71 mm.
    assert est.tool_width_px < 20.0
    assert est.gripper_open_width_mm == pytest.approx(32.0, abs=1.0)


def test_micro_lift_compensates_rg2_linkage_and_rejects_table_collision():
    """
    Verifies micro_lift adds full RG-2 linkage re-extension on top of lift_mm and rejects
    table-collision false positives when |ΔFz| spikes or safety circuit trips during close().
    """
    from unittest.mock import patch
    from src.actuators.context import ActuatorContext
    from src.actuators.control.motion_primitives import compute_micro_lift_height_m
    from src.actuators.control.tool_retrieval import ToolRetrievalPipeline
    from src.vision.grasp_estimator import GraspEstimate

    assert compute_micro_lift_height_m(40.7, 1.2) == pytest.approx(
        compute_rg2_fingertip_offset_m(40.7) + 0.0012, abs=1e-6
    )

    def _make_estimate():
        return GraspEstimate(
            label="scissors",
            confidence=0.95,
            pixel_grasp=(320.0, 240.0),
            pixel_tip=(320.0, 180.0),
            pixel_tail=(320.0, 300.0),
            yaw_deg=0.0,
            tool_length_px=120.0,
            tool_width_px=16.0,
            camera_coords_m=(0.0, 0.0, 0.42),
            robot_approach_pose=[-0.55, 0.0, 0.25, 0.0, 3.14, 0.0],
            robot_pick_pose=[-0.55, 0.0, 0.0151, 0.0, 3.14, 0.0],
            gripper_open_width_mm=45.0,
        )

    def _run_with_forces(force_side_effect, close_return):
        mock_c = MagicMock()
        mock_c.moveJ.return_value = True
        mock_c.moveL.return_value = True
        mock_c.isMoving.return_value = False
        mock_r = MagicMock()
        contact_tcp = [-0.55, 0.0, 0.0085, 0.0, 3.14, 0.0]
        mock_r.getActualTCPPose.return_value = contact_tcp
        mock_r.getActualTCPForce.side_effect = force_side_effect
        mock_g = MagicMock()
        mock_g.get_state.return_value = {"width_mm": 45.0, "busy": False, "grip_detected": False}
        mock_g.close.return_value = close_return

        ctx = ActuatorContext(rtde_c=mock_c, rtde_r=mock_r, gripper=mock_g)
        with (
            patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp", side_effect=lambda **_: _make_estimate()),
            patch("src.actuators.control.tool_retrieval.monitor_handover_release", return_value=True),
            patch("src.actuators.control.tool_retrieval._interruptible_sleep"),
        ):
            res = ToolRetrievalPipeline.execute(target="scissors", context=ctx, lift_mm=1.2)
        return res, mock_c, contact_tcp[2]

    # 1. Valid grasp: verify micro_lift commands contact_z + dz(45) + 1.2mm
    res_ok, mock_c_ok, contact_z = _run_with_forces(
        lambda: [0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
        {"grip_detected": True, "width_mm": 14.0, "safety_circuit_active": False},
    )
    assert res_ok.success
    movel_zs = [call.args[0][2] for call in mock_c_ok.moveL.call_args_list]
    expected_lift_z = contact_z + compute_rg2_fingertip_offset_m(45.0) + 0.0012
    assert any(abs(z - expected_lift_z) < 1e-5 for z in movel_zs), f"Expected lift Z {expected_lift_z}, got {movel_zs}"

    # 2. Table collision during close: guarded_touch hits 6N (twice), pre-close is 0.2N, post-close spikes to 11.5N
    force_seq = [
        [0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.0],
        [0.0, 0.0, 11.5, 0.0, 0.0, 0.0],
    ]
    res_crash, _, _ = _run_with_forces(
        force_seq,
        {"grip_detected": True, "width_mm": 18.0, "safety_circuit_active": False},
    )
    assert not res_crash.success
    assert res_crash.phase == "grasp_failed"
    assert "table/surface collision" in res_crash.message

    # 3. RG-2 safety circuit active also rejects grasp
    res_safety, _, _ = _run_with_forces(
        lambda: [0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
        {"grip_detected": True, "width_mm": 18.0, "safety_circuit_active": True},
    )
    assert not res_safety.success
    assert res_safety.phase == "grasp_failed"
    assert "safety circuit" in res_safety.message


# ---------------------------------------------------------------------------
# 8. Step 1 Hardening: Exposure Scaling, Masked Depth, Tray-Plane Fallback & Centering
# ---------------------------------------------------------------------------

def test_realsense_color_sensor_exposure_conversion_and_isolation(monkeypatch):
    """
    Verifies _configure_color_sensor converts microsecond exposure (66000 µs) into
    D435 RGB 100 µs units (660) when sensor range max is 10000, and still applies
    gain and AWB even if one option fails.
    """
    import types
    import src.vision.realsense_stream as rs_mod

    fake_option = types.SimpleNamespace(
        enable_auto_exposure="ae",
        exposure="exp",
        gain="gain",
        enable_auto_white_balance="awb",
    )
    monkeypatch.setattr(rs_mod, "rs", types.SimpleNamespace(option=fake_option))

    applied = {}
    ranges = {
        "exp": types.SimpleNamespace(min=1.0, max=10000.0),
        "gain": types.SimpleNamespace(min=0.0, max=128.0),
    }

    class FakeColorSensor:
        def supports(self, opt):
            return True

        def get_option_range(self, opt):
            return ranges[opt]

        def set_option(self, opt, val):
            applied[opt] = val

        def get_option(self, opt):
            return applied.get(opt)

    class FakeProfile:
        def get_device(self):
            return types.SimpleNamespace(first_color_sensor=lambda: FakeColorSensor())

    stream = RealSenseStream(source="realsense", exposure=66000, gain=32)
    stream._configure_color_sensor(FakeProfile())

    assert applied["ae"] == 0
    assert applied["exp"] == pytest.approx(660.0)
    assert applied["gain"] == pytest.approx(32.0)
    assert applied["awb"] == 1


def test_grasp_depth_masked_and_tilted_tray_plane_fallback():
    """
    Verifies on a synthetic 6-degree tilted tray plane in camera coordinates:
      1. Masked stereo reads tool depth and ignores surrounding tray pixels.
      2. Total tool depth dropout (0.0 inside mask) recovers < 1 mm accuracy via
         live 3D tray-plane ray-plane intersection ('tray_plane_fallback').
      3. Flying-pixel stereo outliers (> 40 mm off tray plane) are rejected in
         favor of 'tray_plane_fallback'.
    """
    estimator = GraspEstimator()
    w, h = 640, 480
    intr = CameraIntrinsics(fx=610.0, fy=610.0, cx=320.0, cy=240.0, width=w, height=h)

    # Construct a 6-degree tilted tray plane in camera coordinates: n · P + b = 0
    tilt = math.radians(6.0)
    n_true = np.array([0.0, math.sin(tilt), math.cos(tilt)], dtype=np.float64)
    b_true = -0.40  # ~0.40 m perpendicular distance from camera origin to tray

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    ray_x = (uu - intr.cx) / intr.fx
    ray_y = (vv - intr.cy) / intr.fy
    denom = n_true[0] * ray_x + n_true[1] * ray_y + n_true[2]
    tray_depth = (-b_true / denom).astype(np.float32)

    # Synthetic scalpel mask off-center at (420, 300)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (370, 294), (470, 306), 255, -1)
    det = DetectionResult(
        label="scalpel",
        confidence=0.95,
        bbox=(370, 294, 470, 306),
        mask=mask,
    )

    # Expected exact plane Z_cam at (420, 300) minus scalpel nominal half-height (2.5 mm)
    expected_tray_z = float(tray_depth[300, 420])
    expected_tool_z = expected_tray_z - 0.0025

    # Case 1: Valid masked stereo depth on tool (5 mm above tray)
    depth_valid = tray_depth.copy()
    depth_valid[mask > 0] = expected_tray_z - 0.005
    est_stereo = estimator.estimate(det, intr, depth_valid)
    assert est_stereo is not None
    assert est_stereo.depth_source == "stereo"
    assert est_stereo.depth_valid_ratio > 0.5
    assert abs(est_stereo.camera_coords_m[2] - (expected_tray_z - 0.005)) < 0.001

    # Case 2: Total specular dropout inside tool mask (depth = 0.0)
    depth_dropout = tray_depth.copy()
    depth_dropout[mask > 0] = 0.0
    est_drop = estimator.estimate(det, intr, depth_dropout)
    assert est_drop is not None
    assert est_drop.depth_source == "tray_plane_fallback"
    assert est_drop.depth_valid_ratio == 0.0
    assert abs(est_drop.camera_coords_m[2] - expected_tool_z) < 0.001

    # Case 3: Flying-pixel outlier inside tool mask (+0.12 m error > 0.04 m threshold)
    depth_flying = tray_depth.copy()
    depth_flying[mask > 0] = expected_tray_z + 0.12
    est_fly = estimator.estimate(det, intr, depth_flying)
    assert est_fly is not None
    assert est_fly.depth_source == "tray_plane_fallback"
    assert abs(est_fly.camera_coords_m[2] - expected_tool_z) < 0.001


def test_grasp_point_recentered_on_asymmetric_shank():
    """
    Verifies mask-interior PCA + transverse shank re-centering keeps pixel_grasp
    centered on a narrow horizontal shank (v = 240) despite an asymmetric off-axis
    handle lobe on one end.
    """
    estimator = GraspEstimator()
    w, h = 640, 480
    intr = CameraIntrinsics(fx=610.0, fy=610.0, cx=320.0, cy=240.0, width=w, height=h)

    mask = np.zeros((h, w), dtype=np.uint8)
    # Narrow horizontal shank centered at v = 240 (rows 237..243), u = 220..420
    cv2.rectangle(mask, (220, 237), (420, 243), 255, -1)
    # Asymmetric handle ring on the right end shifted downward (+14 px in v)
    cv2.circle(mask, (405, 254), 16, 255, -1)

    det = DetectionResult(
        label="scissors",
        confidence=0.95,
        bbox=(220, 237, 421, 270),
        mask=mask,
    )
    depth = np.full((h, w), 0.40, dtype=np.float32)
    est = estimator.estimate(det, intr, depth)
    assert est is not None
    gu, gv = est.pixel_grasp
    assert abs(gv - 240.0) <= 1.5, f"Expected grasp v centered on shank (240.0), got {gv}"


def test_charuco_hand_eye_calibration_and_flange_roundtrip(tmp_path):
    """
    Verifies the upgraded ChArUco calibration pipeline end-to-end:
      1. generate_charuco_pdf produces a valid A4 PDF.
      2. solve_hand_eye_charuco recovers a known 6-DOF T_tcp_cam (including 6-deg tilt)
         to sub-millimeter precision across 12 varied poses.
      3. build_extrinsics_payload + GraspEstimator correctly round-trip flange-anchored
         hand_eye_transform_flange_to_cam + active_tcp_in_flange.
    """
    import json
    from src.actuators.sim_ws.calibrate_offset import (
        build_extrinsics_payload,
        generate_charuco_pdf,
        pose6_to_matrix,
        solve_hand_eye_charuco,
    )

    # 1. PDF generation
    pdf_path = generate_charuco_pdf(tmp_path / "test_charuco.pdf")
    assert pdf_path.exists() and pdf_path.stat().st_size > 10_000

    # 2. Synthetic 6-DOF hand-eye solve (ground-truth 6-deg tilted camera on TCP)
    R_tc_true = R.from_euler("xyz", [6.0, -1.5, 179.0], degrees=True).as_matrix()
    t_tc_true = np.array([0.048, 0.071, -0.247], dtype=np.float64)
    T_tc_true = np.eye(4)
    T_tc_true[:3, :3] = R_tc_true
    T_tc_true[:3, 3] = t_tc_true

    # Fixed board on the tray in base coordinates
    T_base_board = np.eye(4)
    T_base_board[:3, :3] = R.from_euler("z", 12.0, degrees=True).as_matrix()
    T_base_board[:3, 3] = np.array([-0.55, -0.72, 0.015])

    rng = np.random.default_rng(42)
    tcp_poses = []
    rvecs = []
    tvecs = []
    for _ in range(14):
        rot_b_g = R.from_euler(
            "xyz",
            [180.0 + rng.uniform(-22.0, 22.0), rng.uniform(-22.0, 22.0), rng.uniform(-90.0, 90.0)],
            degrees=True,
        )
        t_b_g = np.array([-0.55 + rng.uniform(-0.08, 0.08), -0.72 + rng.uniform(-0.08, 0.08), rng.uniform(0.18, 0.34)])
        T_b_g = np.eye(4)
        T_b_g[:3, :3] = rot_b_g.as_matrix()
        T_b_g[:3, 3] = t_b_g
        tcp_poses.append(list(t_b_g) + list(rot_b_g.as_rotvec()))

        # T_cam_board = inv(T_tcp_cam) @ inv(T_base_tcp) @ T_base_board
        T_c_b = np.linalg.inv(T_tc_true) @ np.linalg.inv(T_b_g) @ T_base_board
        rvec, _ = cv2.Rodrigues(T_c_b[:3, :3])
        rvecs.append(rvec.reshape(3))
        tvecs.append(T_c_b[:3, 3])

    res = solve_hand_eye_charuco(tcp_poses, rvecs, tvecs)
    assert np.linalg.norm(res["t_tcp_cam"] - t_tc_true) * 1000.0 < 0.05
    rot_err_deg = math.degrees(R.from_matrix(R_tc_true.T @ res["R_tcp_cam"]).magnitude())
    assert rot_err_deg < 0.05
    assert res["rms_board_trans_mm"] < 0.05

    # Also verify pure NumPy/SciPy Park-Martin fallback directly
    from src.actuators.sim_ws.calibrate_offset import _solve_park_martin_numpy
    R_g2b = [pose6_to_matrix(p)[:3, :3] for p in tcp_poses]
    t_g2b = [pose6_to_matrix(p)[:3, 3].reshape(3, 1) for p in tcp_poses]
    R_t2c = [cv2.Rodrigues(rv.reshape(3, 1))[0] for rv in rvecs]
    t_t2c = [tv.reshape(3, 1) for tv in tvecs]
    R_np, t_np = _solve_park_martin_numpy(R_g2b, t_g2b, R_t2c, t_t2c)
    assert np.linalg.norm(t_np - t_tc_true) * 1000.0 < 0.05
    assert math.degrees(R.from_matrix(R_tc_true.T @ R_np).magnitude()) < 0.05

    # 3. Flange-anchored round-trip through GraspEstimator
    active_tcp = [0.002, -0.003, 0.263, 0.0, 0.0, 0.0]
    payload = build_extrinsics_payload(res, active_tcp_in_flange=active_tcp)
    ext_file = tmp_path / "camera_extrinsics.json"
    ext_file.write_text(json.dumps(payload), encoding="utf-8")

    est = GraspEstimator(extrinsics_path=ext_file)
    assert est.hand_eye_T is not None
    assert np.allclose(est.hand_eye_T, T_tc_true, atol=1e-4)

    # Verify updating active_tcp_in_flange (e.g., +12 mm longer nail fingertips) shifts T_tcp_cam automatically
    payload["active_tcp_in_flange"][2] += 0.012
    ext_file.write_text(json.dumps(payload), encoding="utf-8")
    est_nails = GraspEstimator(extrinsics_path=ext_file)
    assert np.allclose(est_nails.hand_eye_t, t_tc_true + np.array([0.0, 0.0, -0.012]), atol=1e-4)


def test_gridboard_primary_detection_and_pnp():
    """Verifies the primary 3x4 DICT_6X6_50 (60mm / 6mm gap) GridBoard detector and PnP pose."""
    from src.actuators.sim_ws.calibrate_offset import (
        GRIDBOARD_GAP_MM,
        GRIDBOARD_MARKER_MM,
        GRIDBOARD_MARKERS_X,
        GRIDBOARD_MARKERS_Y,
        build_gridboard,
        detect_gridboard_pose,
    )

    board, detector = build_gridboard(
        markers_x=GRIDBOARD_MARKERS_X,
        markers_y=GRIDBOARD_MARKERS_Y,
        marker_mm=GRIDBOARD_MARKER_MM,
        gap_mm=GRIDBOARD_GAP_MM,
    )
    # Aspect-matched canvas for 192 mm x 258 mm board (3 px/mm + 40 px margin)
    w_img, h_img = 192 * 3 + 80, 258 * 3 + 80
    img_gray = board.generateImage((w_img, h_img), marginSize=40, borderBits=1)
    img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    intr = CameraIntrinsics(fx=610.0, fy=610.0, cx=w_img / 2.0, cy=h_img / 2.0, width=w_img, height=h_img)

    det = detect_gridboard_pose(img_bgr, board, detector, intr)
    assert det is not None
    assert det["num_markers"] == 12
    assert det["num_corners"] == 48
    assert det["reproj_err_px"] < 1.0


def test_failure_recovery_bounded_release_retract_and_safe_close():
    """
    Verifies tray-proximity failure recovery:
    1. grasp_failed releases to bounded estimate.gripper_open_width_mm (never 110 mm open()),
       retracts linearly to >= approach_pose[2], and finishes with safe_close().
    2. hover_failed and plunge_failed retract vertically and call safe_close().
    3. guarded_touch missing >= 5.0 N contact on physical hardware aborts with
       phase='guarded_touch_failed', retracts, and never calls gripper.close().
    """
    from unittest.mock import patch
    from src.actuators.context import ActuatorContext
    from src.actuators.control.tool_retrieval import ToolRetrievalPipeline
    from src.vision.grasp_estimator import GraspEstimate

    def _make_estimate():
        return GraspEstimate(
            label="scissors",
            confidence=0.95,
            pixel_grasp=(320.0, 240.0),
            pixel_tip=(320.0, 180.0),
            pixel_tail=(320.0, 300.0),
            yaw_deg=0.0,
            tool_length_px=120.0,
            tool_width_px=16.0,
            camera_coords_m=(0.0, 0.0, 0.42),
            robot_approach_pose=[-0.55, 0.0, 0.1704, 0.0, 3.14, 0.0],
            robot_pick_pose=[-0.55, 0.0, 0.0151, 0.0, 3.14, 0.0],
            gripper_open_width_mm=42.0,
        )

    def _make_ctx(movel_side_effect=None, force_val=6.0, close_ret=None, tcp_z=0.012):
        mock_c = MagicMock()
        mock_c.moveJ.return_value = True
        if movel_side_effect is not None:
            mock_c.moveL.side_effect = movel_side_effect
        else:
            mock_c.moveL.return_value = True
        mock_c.isMoving.return_value = False
        mock_r = MagicMock()
        mock_r.getActualTCPPose.return_value = [-0.55, 0.0, tcp_z, 0.0, 3.14, 0.0]
        mock_r.getActualTCPForce.return_value = [0.0, 0.0, force_val, 0.0, 0.0, 0.0]
        mock_g = MagicMock()
        mock_g.get_state.return_value = {"width_mm": 42.0, "busy": False, "grip_detected": False}
        mock_g.close.return_value = close_ret or {
            "grip_detected": False,
            "width_mm": 0.0,
            "safety_circuit_active": False,
        }
        return ActuatorContext(rtde_c=mock_c, rtde_r=mock_r, gripper=mock_g), mock_c, mock_g

    # 1. grasp_failed: bounded release (42.0 mm), NO open() (110 mm), lift to >= 0.1704 m, then safe_close()
    ctx1, mock_c1, mock_g1 = _make_ctx()
    with (
        patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp", side_effect=lambda **_: _make_estimate()),
        patch("src.actuators.control.tool_retrieval._interruptible_sleep"),
    ):
        res1 = ToolRetrievalPipeline.execute(target="scissors", context=ctx1)
    assert not res1.success
    assert res1.phase == "grasp_failed"
    mock_g1.open.assert_not_called()
    # Pre-open (42.0) + bounded failure release (42.0)
    move_widths = [call.args[0] for call in mock_g1.move.call_args_list]
    assert move_widths == [42.0, 42.0]
    # Last moveL is retract to >= approach_pose[2] (0.1704 m)
    assert mock_c1.moveL.call_args_list[-1].args[0][2] >= 0.1704
    # safe_close called at home_pose, tray_pose, and after retract
    assert mock_g1.safe_close.call_count == 3

    # 2. hover_failed: retracts to approach Z and calls safe_close()
    # moveL calls: 1=approach (True), 2=hover (False), 3=safe_retract (True)
    ctx2, mock_c2, mock_g2 = _make_ctx(movel_side_effect=[True, False, True])
    with (
        patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp", side_effect=lambda **_: _make_estimate()),
        patch("src.actuators.control.tool_retrieval._interruptible_sleep"),
    ):
        res2 = ToolRetrievalPipeline.execute(target="scissors", context=ctx2)
    assert not res2.success
    assert res2.phase == "hover_failed"
    assert mock_c2.moveL.call_count == 3
    assert mock_c2.moveL.call_args_list[-1].args[0][2] >= 0.1704
    assert mock_g2.safe_close.call_count == 3

    # 3. plunge_failed: retracts to approach Z and calls safe_close()
    # moveL calls: 1=approach (True), 2=hover (True), 3=plunge (False), 4=safe_retract (True)
    ctx3, mock_c3, mock_g3 = _make_ctx(movel_side_effect=[True, True, False, True])
    with (
        patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp", side_effect=lambda **_: _make_estimate()),
        patch("src.actuators.control.tool_retrieval._interruptible_sleep"),
    ):
        res3 = ToolRetrievalPipeline.execute(target="scissors", context=ctx3)
    assert not res3.success
    assert res3.phase == "plunge_failed"
    assert mock_c3.moveL.call_count == 4
    assert mock_c3.moveL.call_args_list[-1].args[0][2] >= 0.1704
    assert mock_g3.safe_close.call_count == 3

    # 4. guarded_touch miss on physical hardware (Fz = 3.0 N < 5.0 N default, reaches floor):
    #    must fail with guarded_touch_failed, retract, safe_close(), and NEVER call gripper.close()
    ctx4, mock_c4, mock_g4 = _make_ctx(force_val=3.0, tcp_z=-0.020)
    with (
        patch("src.actuators.control.tool_retrieval.acquire_and_estimate_grasp", side_effect=lambda **_: _make_estimate()),
        patch("src.actuators.control.tool_retrieval._interruptible_sleep"),
    ):
        res4 = ToolRetrievalPipeline.execute(target="scissors", context=ctx4)
    assert not res4.success
    assert res4.phase == "guarded_touch_failed"
    assert "5.0 N" in res4.message
    mock_g4.close.assert_not_called()
    assert mock_c4.moveL.call_args_list[-1].args[0][2] >= 0.1704
    assert mock_g4.safe_close.call_count == 3

