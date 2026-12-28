#!/usr/bin/env python3
"""
Unit Tests for Pure UR10e Kinematics, Camera-Frame Transforms, and Workspace/Singularity Guard.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from src.actuators.kinematics import (
    MAX_CAMERA_TILT_CONE_RAD,
    MAX_SHOULDER_REACH_M,
    MIN_BASE_XY_RADIUS_M,
    MIN_TCP_Z_M,
    SINGULARITY_CRITICAL_COND,
    check_joint_limits,
    check_tilt_cone,
    check_workspace_bounds,
    compute_camera_tilt,
    compute_camera_translation,
    jacobian_condition_number,
    load_camera_extrinsics,
    load_camera_rotation,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
    ur10e_rg2_fk,
    validate_linear_move,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WAYPOINTS_PATH = REPO_ROOT / "src" / "actuators" / "waypoints.json"


class TestActuatorKinematics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(WAYPOINTS_PATH, "r", encoding="utf-8") as f:
            cls.waypoints = json.load(f)
        cls.t_tcp_cam = load_camera_extrinsics()
        cls.r_tcp_cam = load_camera_rotation()

    def test_camera_translation_preserves_orientation_and_distance(self):
        """Pure camera translation shifts by exact distance_m and keeps TCP orientation unchanged."""
        q_cam = self.waypoints["camera_start_pose"]["joints_rad"]
        p, r_mat = ur10e_rg2_fk(q_cam)
        current_tcp = p.tolist() + rotmat_to_rotvec(r_mat).tolist()

        for direction in ("LEFT", "RIGHT", "UP", "DOWN", "FORWARD", "BACKWARD"):
            target = compute_camera_translation(current_tcp, direction, 0.10, self.r_tcp_cam)
            delta = np.array(target[:3]) - np.array(current_tcp[:3])
            self.assertAlmostEqual(float(np.linalg.norm(delta)), 0.10, places=5)
            np.testing.assert_allclose(target[3:6], current_tcp[3:6], atol=1e-7)

        # At camera_start_pose (looking down), FORWARD decreases Z and BACKWARD increases Z
        fwd = compute_camera_translation(current_tcp, "FORWARD", 0.10, self.r_tcp_cam)
        bwd = compute_camera_translation(current_tcp, "BACKWARD", 0.10, self.r_tcp_cam)
        self.assertLess(fwd[2], current_tcp[2] - 0.08)
        self.assertGreater(bwd[2], current_tcp[2] + 0.08)

        # Opposite directions cancel out cleanly
        left = compute_camera_translation(current_tcp, "LEFT", 0.05, self.r_tcp_cam)
        back_right = compute_camera_translation(left, "RIGHT", 0.05, self.r_tcp_cam)
        np.testing.assert_allclose(back_right, current_tcp, atol=1e-7)

    def test_workspace_bounds_accepts_safe_and_rejects_violations(self):
        """Holistic 3D envelope checks Z_min, base cylinder, and outer shoulder reach."""
        self.assertIsNone(check_workspace_bounds([-0.40, -0.35, 0.50]))

        err_z = check_workspace_bounds([-0.40, -0.35, MIN_TCP_Z_M - 0.01])
        self.assertIsNotNone(err_z)
        self.assertIn("safety floor", err_z)

        err_xy = check_workspace_bounds([0.05, 0.05, 0.50])
        self.assertIsNotNone(err_xy)
        self.assertIn("exclusion zone", err_xy)

        err_reach = check_workspace_bounds([MAX_SHOULDER_REACH_M + 0.10, 0.0, 0.20])
        self.assertIsNotNone(err_reach)
        self.assertIn("reach limit", err_reach)

    def test_jacobian_condition_number_healthy_vs_singular(self):
        """Healthy waypoints have low cond(J); wrist-locked or elbow-extended poses exceed critical."""
        q_cam = self.waypoints["camera_start_pose"]["joints_rad"]
        self.assertLess(jacobian_condition_number(q_cam), 15.0)

        # Wrist singularity: joint 5 (wrist_2_joint, index 4) == 0.0
        q_wrist_sing = list(q_cam)
        q_wrist_sing[4] = 0.0
        self.assertGreaterEqual(jacobian_condition_number(q_wrist_sing), SINGULARITY_CRITICAL_COND)

        # Elbow-lock singularity: joint 3 (elbow_joint, index 2) == 0.0
        q_elbow_sing = list(q_cam)
        q_elbow_sing[2] = 0.0
        self.assertGreaterEqual(jacobian_condition_number(q_elbow_sing), SINGULARITY_CRITICAL_COND)

    def test_validate_linear_move_rejects_ik_failure_jump_and_singularity(self):
        """validate_linear_move rejects unreachable IK, >45 deg joint jumps, and singular configs."""
        q_cam = self.waypoints["camera_start_pose"]["joints_rad"]
        p, r_mat = ur10e_rg2_fk(q_cam)
        current_tcp = p.tolist() + rotmat_to_rotvec(r_mat).tolist()
        target_tcp = compute_camera_translation(current_tcp, "LEFT", 0.10, self.r_tcp_cam)

        # 1. Valid IK returning smooth nearby config passes
        self.assertIsNone(validate_linear_move(current_tcp, target_tcp, q_cam, lambda pose, qnear: qnear))

        # 2. Unreachable IK returns rejection
        err_ik = validate_linear_move(current_tcp, target_tcp, q_cam, lambda pose, qnear: [])
        self.assertIsNotNone(err_ik)
        self.assertIn("unreachable", err_ik)

        # 3. Large joint flip (> 45 deg) returns rejection
        def _jump_ik(pose, qnear):
            q_bad = list(qnear)
            q_bad[0] += math.radians(60.0)
            return q_bad

        err_jump = validate_linear_move(current_tcp, target_tcp, q_cam, _jump_ik)
        self.assertIsNotNone(err_jump)
        self.assertIn("joint jump", err_jump)

        # 4. Near-singular IK solution returns rejection
        def _singular_ik(pose, qnear):
            q_s = list(qnear)
            q_s[4] = 0.0  # wrist lock
            return q_s

        q_near_wrist = list(q_cam)
        q_near_wrist[4] = 0.2  # within 45 deg of 0.0 so jump check passes and singularity catches it
        err_sing = validate_linear_move(current_tcp, target_tcp, q_near_wrist, _singular_ik)
        self.assertIsNotNone(err_sing)
        self.assertIn("singularity", err_sing.lower())

    def test_camera_tilt_pivots_at_camera_center_and_deflects_optical_axis(self):
        """compute_camera_tilt keeps camera optical center fixed and rotates +Z by exact angle."""
        q_cam = self.waypoints["camera_start_pose"]["joints_rad"]
        p, r_mat = ur10e_rg2_fk(q_cam)
        current_tcp = p.tolist() + rotmat_to_rotvec(r_mat).tolist()

        t_base_tcp0 = np.eye(4)
        t_base_tcp0[:3, :3] = rotvec_to_rotmat(current_tcp[3:6])
        t_base_tcp0[:3, 3] = current_tcp[:3]
        t_base_cam0 = t_base_tcp0 @ self.t_tcp_cam
        cam_origin0 = t_base_cam0[:3, 3]
        z_cam0 = t_base_cam0[:3, 2]

        angle_rad = math.radians(20.0)
        for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
            target_tcp = compute_camera_tilt(current_tcp, direction, angle_rad, self.t_tcp_cam)
            t_base_tcp1 = np.eye(4)
            t_base_tcp1[:3, :3] = rotvec_to_rotmat(target_tcp[3:6])
            t_base_tcp1[:3, 3] = target_tcp[:3]
            t_base_cam1 = t_base_tcp1 @ self.t_tcp_cam

            # Camera optical center stays invariant
            np.testing.assert_allclose(t_base_cam1[:3, 3], cam_origin0, atol=1e-6)

            # Optical axis (+Z) deflects by exact angle_rad
            z_cam1 = t_base_cam1[:3, 2]
            measured_ang = math.acos(float(np.clip(np.dot(z_cam0, z_cam1), -1.0, 1.0)))
            self.assertAlmostEqual(measured_ang, angle_rad, places=5)

        # Opposite tilts cancel back to the original TCP pose
        tilted_left = compute_camera_tilt(current_tcp, "LEFT", math.radians(15.0), self.t_tcp_cam)
        back_right = compute_camera_tilt(tilted_left, "RIGHT", math.radians(15.0), self.t_tcp_cam)
        np.testing.assert_allclose(back_right[:3], current_tcp[:3], atol=1e-6)
        r_diff = rotvec_to_rotmat(back_right[3:6]) @ rotvec_to_rotmat(current_tcp[3:6]).T
        self.assertLess(float(np.linalg.norm(rotmat_to_rotvec(r_diff))), 1e-6)

    def test_tilt_cone_joint_limits_and_slerp_validation(self):
        """check_tilt_cone, check_joint_limits, and SLERP validate_linear_move enforce bounds cleanly."""
        q_cam = self.waypoints["camera_start_pose"]["joints_rad"]
        p, r_mat = ur10e_rg2_fk(q_cam)
        current_tcp = p.tolist() + rotmat_to_rotvec(r_mat).tolist()

        # Healthy joint config passes; elbow/wrist_3 out of bounds rejected
        self.assertIsNone(check_joint_limits(q_cam))
        q_bad_elbow = list(q_cam)
        q_bad_elbow[2] = 3.10
        self.assertIn("elbow", check_joint_limits(q_bad_elbow))
        q_bad_w3 = list(q_cam)
        q_bad_w3[5] = math.pi + 0.1
        self.assertIn("wrist_3", check_joint_limits(q_bad_w3))

        # Tilt cone: 45 deg passes (< 60 deg), chained 45 + 30 = 75 deg rejects
        t1 = compute_camera_tilt(current_tcp, "DOWN", math.radians(45.0), self.t_tcp_cam)
        self.assertIsNone(check_tilt_cone(t1, current_tcp, self.r_tcp_cam, MAX_CAMERA_TILT_CONE_RAD))
        t2 = compute_camera_tilt(t1, "DOWN", math.radians(30.0), self.t_tcp_cam)
        cone_err = check_tilt_cone(t2, current_tcp, self.r_tcp_cam, MAX_CAMERA_TILT_CONE_RAD)
        self.assertIsNotNone(cone_err)
        self.assertIn("tilt cone", cone_err.lower())

        # validate_linear_move SLERPs orientation (5 intermediate poses have strictly increasing angle)
        seen_angles = []

        def _recording_ik(pose, qnear):
            r_step = rotvec_to_rotmat(pose[3:6])
            ang = float(np.linalg.norm(rotmat_to_rotvec(r_step @ r_mat.T)))
            seen_angles.append(ang)
            return list(qnear)

        self.assertIsNone(validate_linear_move(current_tcp, t1, q_cam, _recording_ik, steps=5))
        self.assertEqual(len(seen_angles), 5)
        self.assertTrue(all(seen_angles[i] < seen_angles[i + 1] for i in range(4)))
        self.assertAlmostEqual(seen_angles[-1], math.radians(45.0), places=4)


if __name__ == "__main__":
    unittest.main()
