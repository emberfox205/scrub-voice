#!/usr/bin/env python3
"""
MuJoCo Simulation Controller for Universal Robots UR-10e and OnRobot RG-2 Gripper.

Provides high-fidelity physics simulation with authentic CAD models,
wall-clock synchronized trajectory execution (no teleportation),
Cartesian linear interpolation (moveL), spatial transformations (poseTrans),
millimeter-based RG-2 gripper control with contact sensing,
and live state monitoring via a dedicated single-threaded simulation loop.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from src.actuators.kinematics import (
    _analytical_hand_link_pose,
    _quat_to_mat,
    pose_trans,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
    ur10e_rg2_fk as _analytical_ur10e_rg2_fk,
    ur10e_rg2_jacobian as _numerical_ur10e_rg2_jacobian,
)
from src.actuators.sim_ws.mujoco_fallback import (
    _FallbackMjContact,
    _FallbackMjData,
    _FallbackMjJoint,
    _FallbackMjModel,
    _FallbackMujocoModule,
)
from src.actuators.sim_ws.mujoco_camera import render_pinhole_perspective_frame
from src.vision.realsense_stream import CameraIntrinsics

# Check if native MuJoCo C-bindings are installed
try:
    import mujoco
    import mujoco.viewer

    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False
    mujoco = None

# Default paths dynamically resolved relative to this module
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent.parent.parent
DEFAULT_SCENE_XML = CURRENT_DIR.parent / "mujoco" / "models" / "scene.xml"
WAYPOINTS_FILE = CURRENT_DIR.parent / "waypoints.json"

__all__ = [
    "HAS_MUJOCO",
    "DEFAULT_SCENE_XML",
    "WAYPOINTS_FILE",
    "pose_trans",
    "rotmat_to_rotvec",
    "rotvec_to_rotmat",
    "_FallbackMjModel",
    "_FallbackMujocoModule",
    "MujocoSimController",
]


@dataclass
class _JointTrajectory:
    start_q: List[float]
    target_q: List[float]
    start_time: float
    duration: float
    done_event: threading.Event


@dataclass
class _WaypointTrajectory:
    times: List[float]
    q_points: List[np.ndarray]
    start_time: float
    duration: float
    done_event: threading.Event


_ActiveTrajectory = Union[_JointTrajectory, _WaypointTrajectory]


class MujocoSimController:
    """
    Simulation controller interfacing with MuJoCo for UR-10e arm and RG-2 gripper.
    Runs a single dedicated physics and viewer thread to guarantee thread safety
    and prevent concurrent mjData stack collisions.
    """

    ARM_JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]

    ARM_ACTUATOR_NAMES = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow",
        "wrist_1",
        "wrist_2",
        "wrist_3",
    ]

    FINGER_GEOM_NAMES = [
        "hand_col",
        "l_moment_col",
        "l_finger_knuckle_col",
        "l_finger_col",
        "l_truss_col",
        "r_moment_col",
        "r_finger_knuckle_col",
        "r_finger_col",
        "r_truss_col",
    ]
    LEFT_PAD_GEOM_NAMES = ("l_finger_col", "l_finger_knuckle_col")
    RIGHT_PAD_GEOM_NAMES = ("r_finger_col", "r_finger_knuckle_col")

    OBJECT_GEOM_NAMES = [
        "scalpel_handle",
        "scalpel_blade",
        "scissors_shank",
        "scissors_blade_col",
        "scissors_handle_col",
        "scissors_blade_left",
        "scissors_blade_right",
        "scissors_handle_left",
        "scissors_handle_right",
    ]

    def __init__(
        self,
        scene_xml: Optional[Path | str] = None,
        headless: Optional[bool] = None,
    ):
        self.xml_path = Path(scene_xml) if scene_xml else DEFAULT_SCENE_XML

        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        in_test = "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules
        self.headless = (True if in_test else (not has_display)) if headless is None else headless

        self.viewer = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._init_backend()
        self._parse_scene_body_positions()
        self._cache_model_ids()
        self._init_waypoints()

        # Trajectory & actuator targets
        self._traj_lock = threading.Lock()
        self._physics_lock = threading.Lock()
        self._active_traj: Optional[_ActiveTrajectory] = None
        self._target_gripper: float = 0.65  # Default open ~100mm
        self._ctrl_gripper: float = 0.65    # Smoothly ramped actuator setpoint

        # Mock contact injection for testing
        self._simulated_contact_override = False
        self._simulated_tcp_force: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        # Initialize to Home Pose and open gripper
        self.set_joint_positions(self.home_pose)
        self.data.ctrl[self.gripper_actuator_id] = self._target_gripper
        self._mj.mj_forward(self.model, self.data)

        if self.headless:
            self.start()

    def _init_backend(self) -> None:
        """Loads native MuJoCo model/data or falls back to headless kinematic mocks."""
        if HAS_MUJOCO:
            if not self.xml_path.exists():
                raise FileNotFoundError(f"MuJoCo scene XML not found at {self.xml_path}")
            self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
            self.data = mujoco.MjData(self.model)
            self._ik_data = mujoco.MjData(self.model)
            self._mj = mujoco
        else:
            self._mj = _FallbackMujocoModule
            self.model = _FallbackMjModel()
            self.data = _FallbackMjData(self.model)
            self._ik_data = _FallbackMjData(self.model)

    def _parse_scene_body_positions(self) -> None:
        """Syncs trolley, scissors, and scalpel initial positions from scene.xml."""
        self.trolley_pos = [-0.5765, -0.7287, 0.0]
        self.scissors_pos = [-0.630, -0.7287, 0.028]
        self.scalpel_pos = [-0.520, -0.7287, 0.028]

        if self.xml_path.exists():
            try:
                tree = ET.parse(str(self.xml_path))
                for body in tree.findall(".//body"):
                    name = body.get("name")
                    pos_str = body.get("pos")
                    if not pos_str:
                        continue
                    coords = [float(v) for v in pos_str.split()]
                    if len(coords) != 3:
                        continue
                    if name == "instrument_trolley":
                        self.trolley_pos = coords
                    elif name == "scissors":
                        self.scissors_pos = coords
                    elif name == "scalpel":
                        self.scalpel_pos = coords
            except Exception:
                pass

        if hasattr(self.model, "__dict__"):
            self.model.scissors_pos = self.scissors_pos
            self.model.scalpel_pos = self.scalpel_pos

    def _cache_model_ids(self) -> None:
        """Caches joint, actuator, site, and contact geom IDs from the loaded model."""
        self.arm_qpos_indices = [
            self.model.joint(name).qposadr[0] for name in self.ARM_JOINT_NAMES
        ]
        self.arm_dof_indices = [
            self.model.joint(name).dofadr[0]
            if hasattr(self.model.joint(name), "dofadr")
            else self.model.joint(name).qposadr[0]
            for name in self.ARM_JOINT_NAMES
        ]
        self.arm_actuator_ids = [
            self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_ACTUATOR, name)
            for name in self.ARM_ACTUATOR_NAMES
        ]
        self.gripper_actuator_id = self._mj.mj_name2id(
            self.model, self._mj.mjtObj.mjOBJ_ACTUATOR, "rg2_actuator"
        )
        self.gripper_joint_idx = self.model.joint("gripper_joint").qposadr[0]
        self.gripper_dof_idx = (
            self.model.joint("gripper_joint").dofadr[0]
            if hasattr(self.model.joint("gripper_joint"), "dofadr")
            else self.gripper_joint_idx
        )
        self.tcp_site_id = self._mj.mj_name2id(
            self.model, self._mj.mjtObj.mjOBJ_SITE, "rg2_tcp"
        )

        def _geom_id_set(names) -> set[int]:
            return {
                gid
                for name in names
                if (gid := self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_GEOM, name)) >= 0
            }

        self.finger_geom_ids = _geom_id_set(self.FINGER_GEOM_NAMES)
        self.left_pad_geom_ids = _geom_id_set(self.LEFT_PAD_GEOM_NAMES)
        self.right_pad_geom_ids = _geom_id_set(self.RIGHT_PAD_GEOM_NAMES)
        self.object_geom_ids = _geom_id_set(self.OBJECT_GEOM_NAMES)
        self._geom_names = {
            "hand_col": 0, "l_moment_col": 1, "l_finger_col": 2, "l_truss_col": 3,
            "r_moment_col": 4, "r_finger_col": 5, "r_truss_col": 6,
            "scalpel_handle": 10, "scalpel_blade": 11, "floor": 12,
            "scissors_shank": 20, "scissors_blade_col": 21, "scissors_handle_col": 22,
            "scissors_blade_left": 23, "scissors_blade_right": 24,
            "scissors_handle_left": 25, "scissors_handle_right": 26,
            "scissors_vis": 27, "scissors_blades_vis": 28, "scissors_handles_vis": 29,
        }

    def _init_waypoints(self) -> None:
        """Loads waypoints.json and resolves home_pose and tray_pose defaults."""
        self.waypoints = self._load_waypoints()
        default_home = [-0.0388, -1.5986, 1.5708, -1.571, -1.5708, 0.0]
        default_tray = [-0.3361, -1.7783, 2.1912, -1.9841, -1.5741, -2.0954]

        home_wp = self.waypoints.get("home_pose", {})
        self.home_pose = (
            home_wp["joints_rad"]
            if isinstance(home_wp, dict) and "joints_rad" in home_wp
            else default_home
        )
        tray_wp = self.waypoints.get("tray_pose", {})
        self.tray_pose = (
            tray_wp["joints_rad"]
            if isinstance(tray_wp, dict) and "joints_rad" in tray_wp
            else default_tray
        )

    @contextmanager
    def _locked_physics(self):
        """Acquires viewer.lock() (if active) followed by _physics_lock in consistent order."""
        with ExitStack() as stack:
            if self.viewer is not None:
                stack.enter_context(self.viewer.lock())
            stack.enter_context(self._physics_lock)
            yield

    def _is_native_mujoco(self) -> bool:
        return HAS_MUJOCO and not isinstance(self.model, _FallbackMjModel)

    def _load_waypoints(self) -> Dict[str, Any]:
        """Loads repository waypoints from waypoints.json."""
        if WAYPOINTS_FILE.exists():
            try:
                with open(WAYPOINTS_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def start_viewer(self):
        """Launches the passive interactive 3D viewer window and starts the loop."""
        in_test = "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules
        if in_test:
            self.headless = True
            self.start()
            return

        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if not has_display:
            if not self.headless:
                print("[MuJoCo] Headless mode: No graphical display detected. Falling back to headless simulation.")
                self.headless = True
        elif not self.headless and self.viewer is None:
            try:
                if HAS_MUJOCO and hasattr(mujoco, "viewer"):
                    self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                    print("[MuJoCo] Interactive 3D viewer launched successfully.")
                else:
                    self.headless = True
            except Exception as e:
                print(f"[MuJoCo] Notice: Could not launch GUI viewer ({e}). Falling back to headless.")
                self.headless = True
        self.start()

    def start(self):
        """Starts the dedicated simulation loop thread."""
        if not self._running:
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def close_viewer(self):
        """Closes the simulation thread and viewer."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None

    def is_running(self) -> bool:
        """Returns whether the simulation is actively running."""
        if self.viewer is not None and not self.viewer.is_running():
            self._running = False
        return self._running

    def is_moving(self) -> bool:
        """Returns True if an active trajectory is currently executing."""
        with self._traj_lock:
            return self._active_traj is not None

    # -----------------------------------------------------------------------
    # Dedicated Simulation Thread & Per-Tick Helpers
    # -----------------------------------------------------------------------

    def _update_trajectory_and_gripper_ctrl(self, frame_dt: float) -> None:
        """Samples active arm trajectory and ramps gripper actuator setpoint."""
        with self._traj_lock:
            traj = self._active_traj
            if traj is not None:
                elapsed = time.time() - traj.start_time
                if isinstance(traj, _JointTrajectory):
                    if elapsed >= traj.duration:
                        for i, act_id in enumerate(self.arm_actuator_ids):
                            self.data.ctrl[act_id] = traj.target_q[i]
                        traj.done_event.set()
                        self._active_traj = None
                    else:
                        tau = min(1.0, elapsed / traj.duration)
                        s = 0.5 * (1.0 - math.cos(math.pi * tau))
                        for i, act_id in enumerate(self.arm_actuator_ids):
                            self.data.ctrl[act_id] = traj.start_q[i] + s * (traj.target_q[i] - traj.start_q[i])
                else:
                    if elapsed >= traj.duration:
                        final_q = traj.q_points[-1]
                        for i, act_id in enumerate(self.arm_actuator_ids):
                            self.data.ctrl[act_id] = float(final_q[i])
                        traj.done_event.set()
                        self._active_traj = None
                    else:
                        idx = max(0, min(len(traj.times) - 2, int(np.searchsorted(traj.times, elapsed) - 1)))
                        t0, t1 = traj.times[idx], traj.times[idx + 1]
                        alpha = max(0.0, min(1.0, (elapsed - t0) / max(1e-6, t1 - t0)))
                        q_interp = traj.q_points[idx] + alpha * (traj.q_points[idx + 1] - traj.q_points[idx])
                        for i, act_id in enumerate(self.arm_actuator_ids):
                            self.data.ctrl[act_id] = float(q_interp[i])

            max_grip_step = 1.15 * frame_dt
            grip_delta = self._target_gripper - self._ctrl_gripper
            if abs(grip_delta) <= max_grip_step:
                self._ctrl_gripper = self._target_gripper
            else:
                self._ctrl_gripper += math.copysign(max_grip_step, grip_delta)
            self.data.ctrl[self.gripper_actuator_id] = self._ctrl_gripper

    def _step_physics(self, steps_per_frame: int) -> None:
        """Applies gravity feedforward and advances MuJoCo physics by one frame."""
        if self._is_native_mujoco():
            self.data.qfrc_applied[self.arm_dof_indices] = self.data.qfrc_bias[self.arm_dof_indices]

        with self._locked_physics():
            for _ in range(steps_per_frame):
                self._mj.mj_step(self.model, self.data)

        if self.viewer is not None:
            self.viewer.sync()

    def _update_simulated_tcp_force(self) -> None:
        """Updates simulated wrist F/T vector from net external finger contact forces."""
        if not (HAS_MUJOCO and hasattr(self.data, "ncon") and hasattr(self.data, "contact")):
            return

        net_force = np.zeros(3, dtype=np.float64)
        c_force = np.zeros(6, dtype=np.float64)
        with self._physics_lock:
            for c_i in range(min(int(self.data.ncon), len(self.data.contact))):
                try:
                    con = self.data.contact[c_i]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 in self.finger_geom_ids) != (g2 in self.finger_geom_ids):
                        self._mj.mj_contactForce(self.model, self.data, c_i, c_force)
                        f_world = np.asarray(con.frame, dtype=np.float64).reshape(3, 3).T @ c_force[:3]
                        net_force += -f_world if g1 in self.finger_geom_ids else f_world
                except Exception:
                    break

        ext_norm = float(np.linalg.norm(net_force))
        if ext_norm > 0.01 and (ext_norm >= 5.0 or abs(self._simulated_tcp_force[2]) < 5.0):
            self._simulated_tcp_force = [
                float(net_force[0]),
                float(net_force[1]),
                float(net_force[2]),
                0.0,
                0.0,
                0.0,
            ]
        elif not self._simulated_contact_override and abs(self._simulated_tcp_force[2]) < 5.0:
            self._simulated_tcp_force = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def _run_loop(self):
        """Dedicated simulation thread: steps physics and syncs viewer at ~60 FPS."""
        frame_dt = 0.016
        steps_per_frame = max(1, int(round(frame_dt / self.model.opt.timestep)))

        while self._running:
            if self.viewer is not None and not self.viewer.is_running():
                self._running = False
                break

            t_start = time.time()
            self._update_trajectory_and_gripper_ctrl(frame_dt)
            self._step_physics(steps_per_frame)
            self._update_simulated_tcp_force()

            sleep_time = frame_dt - (time.time() - t_start)
            if sleep_time > 0.001:
                time.sleep(sleep_time)

    # -----------------------------------------------------------------------
    # Joint State, Reset, and Kinematics
    # -----------------------------------------------------------------------

    def set_joint_positions(self, q: List[float]):
        """Sets arm joint positions directly and updates controls."""
        if len(q) != len(self.arm_qpos_indices):
            raise ValueError(
                f"Joint positions must have {len(self.arm_qpos_indices)} elements, got {len(q)}"
            )

        with self._locked_physics():
            for i, idx in enumerate(self.arm_qpos_indices):
                self.data.qpos[idx] = float(q[i])
                self.data.ctrl[self.arm_actuator_ids[i]] = float(q[i])
            self._mj.mj_forward(self.model, self.data)

    def reset_tools(self):
        """Resets simulated surgical tools in the tray to their initial resting poses and zeroes velocity."""
        if not (hasattr(self, "model") and hasattr(self, "data") and HAS_MUJOCO):
            return

        with self._locked_physics():
            for joint_name, pos in (("scissors_joint", self.scissors_pos), ("scalpel_joint", self.scalpel_pos)):
                jnt = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_JOINT, joint_name)
                if jnt >= 0:
                    q_adr = self.model.jnt_qposadr[jnt]
                    self.data.qpos[q_adr : q_adr + 3] = pos
                    self.data.qpos[q_adr + 3 : q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
                    dof_adr = self.model.jnt_dofadr[jnt]
                    self.data.qvel[dof_adr : dof_adr + 6] = 0.0
            self._mj.mj_forward(self.model, self.data)

    def set_gripper_angle(self, angle_rad: float):
        """Sets RG-2 gripper control target in radians (-0.45 closed to 0.70 open)."""
        angle_clamped = max(-0.45, min(0.70, float(angle_rad)))
        with self._traj_lock:
            self._target_gripper = angle_clamped

    def get_actual_q(self) -> List[float]:
        """Returns current arm joint angles in radians."""
        with self._locked_physics():
            return [float(self.data.qpos[idx]) for idx in self.arm_qpos_indices]

    def get_actual_q_deg(self) -> List[float]:
        """Returns current arm joint angles in degrees."""
        return [round(math.degrees(q), 2) for q in self.get_actual_q()]

    def get_actual_tcp_pose(self) -> List[float]:
        """
        Computes forward kinematics of the RG-2 TCP site.
        Returns: [X, Y, Z, Rx, Ry, Rz] in meters and axis-angle radians.
        """
        with self._locked_physics():
            pos = self.data.site_xpos[self.tcp_site_id].copy()
            mat = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()

        rot_vec = rotmat_to_rotvec(mat)
        return [float(pos[0]), float(pos[1]), float(pos[2])] + [float(v) for v in rot_vec]

    def _compute_fk(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Computes forward kinematics of the TCP site for arm joint angles q using dedicated ik_data."""
        if self._is_native_mujoco():
            for i, idx in enumerate(self.arm_qpos_indices):
                self._ik_data.qpos[idx] = float(q[i])
            self._mj.mj_fwdPosition(self.model, self._ik_data)
            pos = self._ik_data.site_xpos[self.tcp_site_id].copy()
            mat = self._ik_data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
            return pos, mat
        return _analytical_ur10e_rg2_fk(q)

    def _compute_tcp_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Computes the 6x6 TCP site Jacobian for arm joints using dedicated ik_data."""
        if self._is_native_mujoco():
            for i, idx in enumerate(self.arm_qpos_indices):
                self._ik_data.qpos[idx] = float(q[i])
            self._mj.mj_fwdPosition(self.model, self._ik_data)
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            self._mj.mj_jacSite(self.model, self._ik_data, jacp, jacr, self.tcp_site_id)
            return np.vstack([jacp[:, self.arm_dof_indices], jacr[:, self.arm_dof_indices]])
        return _numerical_ur10e_rg2_jacobian(q)

    def _dls_ik_step(
        self,
        q: np.ndarray,
        p_des: np.ndarray,
        r_des: np.ndarray,
        *,
        max_step_norm: float,
        damping: float = 0.01,
    ) -> Tuple[np.ndarray, float, float]:
        """Performs one damped least-squares differential IK step and returns (new_q, pos_err, rot_err)."""
        curr_p, curr_r = self._compute_fk(q)
        err_p = p_des - curr_p
        err_r = rotmat_to_rotvec(r_des @ curr_r.T)
        pos_err = float(np.linalg.norm(err_p))
        rot_err = float(np.linalg.norm(err_r))

        jacobian = self._compute_tcp_jacobian(q)
        reg = (damping ** 2) * np.eye(6)
        dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + reg, np.concatenate([err_p, err_r]))
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm > max_step_norm:
            dq = dq * (max_step_norm / dq_norm)
        return q + dq, pos_err, rot_err

    # -----------------------------------------------------------------------
    # Arm Trajectory Execution (moveJ, moveL, poseTrans)
    # -----------------------------------------------------------------------

    def _set_active_trajectory(self, traj: _ActiveTrajectory, *, wait: bool) -> None:
        with self._traj_lock:
            if self._active_traj is not None:
                self._active_traj.done_event.set()
            self._active_traj = traj

        if wait:
            traj.done_event.wait(timeout=traj.duration + 3.0)
            time.sleep(0.1)  # Settle time

    def stop(self) -> bool:
        """Immediately halts any active trajectory and holds current position."""
        with self._traj_lock:
            if self._active_traj is not None:
                self._active_traj.done_event.set()
                self._active_traj = None
        current_q = self.get_actual_q()
        for i, act_id in enumerate(self.arm_actuator_ids):
            self.data.ctrl[act_id] = float(current_q[i])
        return True

    def get_inverse_kinematics(
        self,
        target_tcp: List[float],
        qnear: Optional[List[float]] = None,
        max_steps: int = 50,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-3,
    ) -> List[float]:
        """
        Solves numerical inverse kinematics for target_tcp [X, Y, Z, Rx, Ry, Rz].
        Returns 6-DoF joint list if converged, or empty list [] if unreachable.
        """
        if len(target_tcp) != 6:
            raise ValueError(f"target_tcp must have 6 elements, got {len(target_tcp)}")

        p_des = np.array(target_tcp[:3], dtype=float)
        r_des = rotvec_to_rotmat(np.array(target_tcp[3:6], dtype=float))
        q = np.array(qnear if qnear is not None else self.get_actual_q(), dtype=float)

        for _ in range(max_steps):
            curr_p, curr_r = self._compute_fk(q)
            if (
                np.linalg.norm(p_des - curr_p) < pos_tol
                and np.linalg.norm(rotmat_to_rotvec(r_des @ curr_r.T)) < rot_tol
            ):
                return [float(val) for val in q]
            q, _, _ = self._dls_ik_step(q, p_des, r_des, max_step_norm=0.2)

        curr_p, curr_r = self._compute_fk(q)
        if np.linalg.norm(p_des - curr_p) < 0.01 and np.linalg.norm(rotmat_to_rotvec(r_des @ curr_r.T)) < 0.05:
            return [float(val) for val in q]
        return []

    def moveJ(
        self,
        target_q: List[float],
        speed: float = 0.3,
        acceleration: float = 0.4,
        duration: Optional[float] = None,
        wait: bool = True,
    ) -> bool:
        """
        Moves the 6-DoF arm in joint space using a smooth, wall-clock synchronized S-curve.
        Calculates duration dynamically if omitted: max(0.5, max_joint_delta / speed).
        """
        del acceleration
        if len(target_q) != len(self.arm_qpos_indices):
            raise ValueError(
                f"target_q must have {len(self.arm_qpos_indices)} elements, got {len(target_q)}"
            )

        if not self._running:
            self.start()

        target_q = [float(x) for x in target_q]
        current_q = self.get_actual_q()
        max_diff = max(abs(t - c) for t, c in zip(target_q, current_q))
        if max_diff < 1e-4:
            return True

        eff_dur = (
            max(0.5, max_diff / max(0.01, float(speed)))
            if duration is None
            else max(0.05, float(duration))
        )
        self._set_active_trajectory(
            _JointTrajectory(
                start_q=current_q,
                target_q=target_q,
                start_time=time.time(),
                duration=eff_dur,
                done_event=threading.Event(),
            ),
            wait=wait,
        )
        return True

    def moveL(
        self,
        target_tcp: List[float],
        speed: float = 0.05,
        acceleration: float = 0.1,
        duration: Optional[float] = None,
        wait: bool = True,
    ) -> bool:
        """
        Moves the TCP linearly in Cartesian space using numerical Jacobian / differential IK.
        Calculates duration dynamically if omitted: max(0.5, dist / speed).
        """
        del acceleration
        if len(target_tcp) != 6:
            raise ValueError(
                f"target_tcp must have 6 elements [x, y, z, rx, ry, rz], got {len(target_tcp)}"
            )

        if not self._running:
            self.start()

        current_tcp = self.get_actual_tcp_pose()
        p0 = np.array(current_tcp[:3], dtype=float)
        p1 = np.array(target_tcp[:3], dtype=float)
        dist = float(np.linalg.norm(p1 - p0))

        r0_mat = rotvec_to_rotmat(np.array(current_tcp[3:6], dtype=float))
        r1_mat = rotvec_to_rotmat(np.array(target_tcp[3:6], dtype=float))
        rot_dist = float(np.linalg.norm(rotmat_to_rotvec(r1_mat @ r0_mat.T)))

        if dist < 1e-4 and rot_dist < 1e-4:
            return True

        if duration is None:
            eff_speed = max(0.005, float(speed))
            eff_dur = max(0.5, dist / eff_speed, rot_dist / max(0.05, eff_speed * 2.0))
        else:
            eff_dur = max(0.05, float(duration))

        slerp = Slerp([0.0, 1.0], R.from_matrix([r0_mat, r1_mat]))
        num_steps = max(20, int(eff_dur * 40))
        q = np.array(self.get_actual_q(), dtype=float)
        q_points = [q.copy()]
        t_points = [0.0]

        for k in range(1, num_steps + 1):
            tau = k / num_steps
            s = 0.5 * (1.0 - math.cos(math.pi * tau))
            p_des = p0 + s * (p1 - p0)
            r_des = slerp([s]).as_matrix()[0]

            for _ in range(12):
                curr_p, curr_r = self._compute_fk(q)
                if (
                    np.linalg.norm(p_des - curr_p) < 1e-4
                    and np.linalg.norm(rotmat_to_rotvec(r_des @ curr_r.T)) < 1e-4
                ):
                    break
                q, _, _ = self._dls_ik_step(q, p_des, r_des, max_step_norm=0.15)

            q_points.append(q.copy())
            t_points.append(tau * eff_dur)

        final_p, final_r = self._compute_fk(q)
        final_err_p = float(np.linalg.norm(p1 - final_p))
        final_err_r = float(np.linalg.norm(rotmat_to_rotvec(r1_mat @ final_r.T)))
        if final_err_p > 0.05 or final_err_r > 0.20:
            print(
                f"[WARN] moveL: Target TCP unreachable "
                f"(pos err: {final_err_p:.4f} m, rot err: {final_err_r:.4f} rad)"
            )
            return False

        self._set_active_trajectory(
            _WaypointTrajectory(
                times=t_points,
                q_points=q_points,
                start_time=time.time(),
                duration=eff_dur,
                done_event=threading.Event(),
            ),
            wait=wait,
        )
        return True

    def poseTrans(self, p_from: List[float], p_offset: List[float]) -> List[float]:
        """Exact spatial transform matching URScript / ur_rtde `poseTrans(p_from, p_offset)`."""
        return pose_trans(p_from, p_offset)

    def move_to_tray(self, duration: float = 2.5) -> bool:
        """Smoothly moves UR-10e arm to the surgical tray pose."""
        print("[Motion] Moving arm smoothly to Tray Pose...")
        return self.moveJ(self.tray_pose, duration=duration)

    def move_to_home(self, duration: float = 2.5) -> bool:
        """Smoothly returns UR-10e arm to the home standby pose."""
        print("[Motion] Returning arm smoothly to Home Pose...")
        return self.moveJ(self.home_pose, duration=duration)

    # -----------------------------------------------------------------------
    # RG-2 Gripper Control & State Sensing
    # -----------------------------------------------------------------------

    def _check_grip_detected(self) -> bool:
        """
        Checks MuJoCo contacts between both left & right finger pads and object geoms.
        Uses kinematic proximity fallback only when compiled MuJoCo bindings are absent.
        """
        if self._simulated_contact_override:
            return True

        current_q = float(self.data.qpos[self.gripper_joint_idx])
        width_mm = (current_q - (-0.45)) / 1.15 * 110.0

        if self._is_native_mujoco():
            if not (1.0 <= width_mm <= 22.0):
                return False
            left_touch = False
            right_touch = False
            with self._physics_lock:
                if hasattr(self.data, "ncon") and hasattr(self.data, "contact"):
                    for i in range(min(int(self.data.ncon), len(self.data.contact))):
                        try:
                            con = self.data.contact[i]
                            g1, g2 = int(con.geom1), int(con.geom2)
                            if (g1 in self.left_pad_geom_ids and g2 in self.object_geom_ids) or (
                                g2 in self.left_pad_geom_ids and g1 in self.object_geom_ids
                            ):
                                left_touch = True
                            if (g1 in self.right_pad_geom_ids and g2 in self.object_geom_ids) or (
                                g2 in self.right_pad_geom_ids and g1 in self.object_geom_ids
                            ):
                                right_touch = True
                            if left_touch and right_touch:
                                return True
                        except (IndexError, AttributeError):
                            break
            return False

        # Kinematic proximity fallback strictly for environments without MuJoCo physics
        tcp = self.get_actual_tcp_pose()
        dist_scissors = math.sqrt((tcp[0] - self.scissors_pos[0]) ** 2 + (tcp[1] - self.scissors_pos[1]) ** 2)
        dist_scalpel = math.sqrt((tcp[0] - self.scalpel_pos[0]) ** 2 + (tcp[1] - self.scalpel_pos[1]) ** 2)
        contact_z = self.waypoints.get("padded_contact_pose", {}).get("tcp_pose", [0, 0, 0.0151])[2]
        if abs(tcp[2] - contact_z) < 0.040:
            if dist_scissors < 0.060 and dist_scissors <= dist_scalpel and (1.0 <= width_mm <= 16.5):
                return True
            if dist_scalpel < 0.060 and dist_scalpel < dist_scissors and (1.0 <= width_mm <= 14.5):
                return True
        return False

    def get_gripper_state(self) -> dict:
        """Returns current RG-2 gripper state matching physical OnRobot RG2 register layout."""
        current_q = float(self.data.qpos[self.gripper_joint_idx])
        width_mm = max(0.0, min(110.0, (current_q - (-0.45)) / 1.15 * 110.0))
        grip_detected = self._check_grip_detected()

        vel = 0.0
        if hasattr(self.data, "qvel") and len(self.data.qvel) > self.gripper_dof_idx:
            vel = abs(float(self.data.qvel[self.gripper_dof_idx]))

        busy = (vel > 0.01 or abs(current_q - self._target_gripper) > 0.02) and not grip_detected
        status_raw = (1 if busy else 0) | (2 if grip_detected else 0)
        return {
            "width_mm": round(width_mm, 1),
            "status_raw": status_raw,
            "busy": busy,
            "grip_detected": grip_detected,
            "safety_circuit_active": False,
        }

    def move_gripper(
        self,
        width_mm: float,
        force_n: float = 20.0,
        wait: bool = True,
    ) -> dict:
        """Commands RG-2 gripper to target width in mm (0.0 to 110.0) with force limit in N."""
        if not self._running:
            self.start()

        width_clamped = max(0.0, min(110.0, float(width_mm)))
        force_clamped = max(3.0, min(40.0, float(force_n)))
        target_q = -0.45 + (width_clamped / 110.0) * 1.15
        self.set_gripper_angle(target_q)

        tau_limit = max(0.5, force_clamped * 0.11)
        if hasattr(self.model, "actuator_forcerange"):
            self.model.actuator_forcerange[self.gripper_actuator_id] = [-tau_limit, tau_limit]

        if wait:
            start_t = time.time()
            stable_grip_ticks = 0
            while time.time() - start_t < 2.5:
                current_q = float(self.data.qpos[self.gripper_joint_idx])
                vel = (
                    abs(float(self.data.qvel[self.gripper_dof_idx]))
                    if hasattr(self.data, "qvel") and len(self.data.qvel) > self.gripper_dof_idx
                    else 0.0
                )
                closing = target_q < current_q
                if abs(current_q - target_q) < 0.02 and abs(self._ctrl_gripper - target_q) < 0.02:
                    break
                if closing and self._check_grip_detected() and vel < 0.02:
                    stable_grip_ticks += 1
                    if stable_grip_ticks >= 3:
                        self.set_gripper_angle(max(-0.45, current_q - 0.06))
                        break
                else:
                    stable_grip_ticks = 0
                time.sleep(0.05)

        return self.get_gripper_state()

    def open_gripper(self, force_n: float = 20.0, duration: float = 1.0) -> dict:
        """Smoothly opens the OnRobot RG-2 gripper (110 mm)."""
        if not self._running:
            self.start()
        print("[Gripper] Opening RG-2 gripper...")
        state = self.move_gripper(110.0, force_n=force_n, wait=True)
        if duration > 0.0:
            time.sleep(min(0.2, duration))
        return state

    def close_gripper(self, force_n: float = 20.0, duration: float = 1.0) -> dict:
        """Smoothly closes the OnRobot RG-2 gripper (0 mm)."""
        if not self._running:
            self.start()
        print("[Gripper] Closing RG-2 gripper...")
        state = self.move_gripper(0.0, force_n=force_n, wait=True)
        if duration > 0.0:
            time.sleep(min(0.2, duration))
        return state

    # -----------------------------------------------------------------------
    # Camera Capture & 3D Vision Rendering
    # -----------------------------------------------------------------------

    def capture_camera_frame(
        self,
        camera_name: str = "wrist_realsense",
        width: int = 640,
        height: int = 480,
    ) -> Tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
        """Captures aligned color and depth frames from the specified simulated camera."""
        if self._is_native_mujoco():
            try:
                if (
                    not hasattr(self, "_renderer")
                    or self._renderer is None
                    or self._renderer.height != height
                    or self._renderer.width != width
                ):
                    self._renderer = mujoco.Renderer(self.model, height=height, width=width)

                if self.viewer is not None:
                    with self.viewer.lock():
                        self._renderer.update_scene(self.data, camera=camera_name)
                else:
                    self._renderer.update_scene(self.data, camera=camera_name)

                rgb = self._renderer.render()
                color_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                self._renderer.enable_depth_rendering()
                depth_m = self._renderer.render().astype(np.float32)
                self._renderer.disable_depth_rendering()

                fovy_deg = 58.0
                cid = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_CAMERA, camera_name)
                if cid >= 0 and hasattr(self.model, "cam_fovy"):
                    fovy_deg = float(self.model.cam_fovy[cid])

                fy = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
                intrinsics = CameraIntrinsics(
                    fx=fy, fy=fy, cx=width / 2.0, cy=height / 2.0, width=width, height=height
                )
                return color_bgr, depth_m, intrinsics
            except Exception:
                pass

        return self._render_pinhole_perspective_frame(camera_name, width, height)

    def _render_pinhole_perspective_frame(
        self,
        camera_name: str = "wrist_realsense",
        width: int = 640,
        height: int = 480,
    ) -> Tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
        """Delegates to the software optical pinhole perspective projection rasterizer."""
        return render_pinhole_perspective_frame(
            tcp_pose=self.get_actual_tcp_pose(),
            actual_q=self.get_actual_q(),
            tray_pose=self.tray_pose,
            waypoints=self.waypoints,
            trolley_pos=self.trolley_pos,
            scalpel_pos=self.scalpel_pos,
            scissors_pos=self.scissors_pos,
            camera_name=camera_name,
            width=width,
            height=height,
        )
