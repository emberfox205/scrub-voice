#!/usr/bin/env python3
"""
Headless Kinematic Fallback Structures for MuJoCo Simulation.

Provides drop-in mock equivalents for `mujoco.MjModel`, `mujoco.MjData`,
and core `mujoco` module functions when compiled MuJoCo C bindings are absent.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

import numpy as np

from src.actuators.kinematics import (
    ur10e_rg2_fk as _analytical_ur10e_rg2_fk,
    ur10e_rg2_jacobian as _numerical_ur10e_rg2_jacobian,
)

__all__ = [
    "_FallbackMjJoint",
    "_FallbackMjModel",
    "_FallbackMjContact",
    "_FallbackMjData",
    "_FallbackMujocoModule",
]


class _FallbackMjJoint:
    def __init__(self, qposadr: int, dofadr: Optional[int] = None):
        self.qposadr = [qposadr]
        self.dofadr = [dofadr if dofadr is not None else qposadr]


class _FallbackMjModel:
    """Mock model holding identical indices and structure as scene.xml."""

    def __init__(self):
        self.nq = 26
        self.nv = 24
        self.nu = 7
        self.opt = type("Opt", (), {"timestep": 0.002})()
        self._joints = {
            "shoulder_pan_joint": _FallbackMjJoint(0, 0),
            "shoulder_lift_joint": _FallbackMjJoint(1, 1),
            "elbow_joint": _FallbackMjJoint(2, 2),
            "wrist_1_joint": _FallbackMjJoint(3, 3),
            "wrist_2_joint": _FallbackMjJoint(4, 4),
            "wrist_3_joint": _FallbackMjJoint(5, 5),
            "gripper_joint": _FallbackMjJoint(6, 6),
            "scalpel_joint": _FallbackMjJoint(12, 12),
            "scissors_joint": _FallbackMjJoint(19, 18),
        }
        self.actuator_forcerange = np.tile([-40.0, 40.0], (7, 1))
        self._geom_names = {
            "hand_col": 0, "l_moment_col": 1, "l_finger_col": 2, "l_truss_col": 3,
            "r_moment_col": 4, "r_finger_col": 5, "r_truss_col": 6,
            "scalpel_handle": 10, "scalpel_blade": 11, "floor": 12,
            "scissors_shank": 20, "scissors_blade_col": 21, "scissors_handle_col": 22,
            "scissors_blade_left": 23, "scissors_blade_right": 24,
            "scissors_handle_left": 25, "scissors_handle_right": 26,
            "scissors_vis": 27, "scissors_blades_vis": 28, "scissors_handles_vis": 29,
        }

    def joint(self, name: str) -> _FallbackMjJoint:
        return self._joints[name]


class _FallbackMjContact:
    def __init__(self, geom1: int, geom2: int):
        self.geom1 = geom1
        self.geom2 = geom2


class _FallbackMjData:
    """Mock data holding qpos, qvel, ctrl, contacts, and site transforms."""

    def __init__(self, model: _FallbackMjModel):
        self.model = model
        self.qpos = np.zeros(model.nq, dtype=float)
        self.qvel = np.zeros(model.nv, dtype=float)
        self.ctrl = np.zeros(model.nu, dtype=float)
        self.site_xpos = np.zeros((10, 3), dtype=float)
        self.site_xmat = np.zeros((10, 9), dtype=float)
        self.ncon = 0
        self.contact: List[_FallbackMjContact] = []


class _FallbackMujocoModule:
    """Mock mujoco module providing mj_name2id, mj_forward, mj_step, and viewer."""

    class mjtObj:
        mjOBJ_JOINT = 1
        mjOBJ_ACTUATOR = 2
        mjOBJ_SITE = 3
        mjOBJ_GEOM = 4
        mjOBJ_CAMERA = 7

    @staticmethod
    def mj_name2id(model: Any, obj_type: int, name: str) -> int:
        actuators = {
            "shoulder_pan": 0, "shoulder_lift": 1, "elbow": 2,
            "wrist_1": 3, "wrist_2": 4, "wrist_3": 5, "rg2_actuator": 6,
        }
        sites = {"rg2_tcp": 0}
        cameras = {"wrist_realsense": 0, "overview_cam": 1}
        geoms = {
            "hand_col": 0, "l_moment_col": 1, "l_finger_col": 2, "l_truss_col": 3,
            "r_moment_col": 4, "r_finger_col": 5, "r_truss_col": 6,
            "scalpel_handle": 10, "scalpel_blade": 11, "floor": 12,
            "scissors_shank": 20, "scissors_blade_col": 21, "scissors_handle_col": 22,
            "scissors_blade_left": 23, "scissors_blade_right": 24,
            "scissors_handle_left": 25, "scissors_handle_right": 26,
            "scissors_vis": 27, "scissors_blades_vis": 28, "scissors_handles_vis": 29,
        }
        if obj_type == _FallbackMujocoModule.mjtObj.mjOBJ_ACTUATOR:
            return actuators.get(name, -1)
        if obj_type == _FallbackMujocoModule.mjtObj.mjOBJ_SITE:
            return sites.get(name, -1)
        if obj_type == _FallbackMujocoModule.mjtObj.mjOBJ_GEOM:
            return geoms.get(name, -1)
        if obj_type == _FallbackMujocoModule.mjtObj.mjOBJ_CAMERA:
            return cameras.get(name, -1)
        return 0

    @staticmethod
    def mj_forward(model: Any, data: Any):
        pos, mat = _analytical_ur10e_rg2_fk(data.qpos[:6])
        data.site_xpos[0] = pos
        data.site_xmat[0] = mat.flatten()

    @staticmethod
    def mj_fwdPosition(model: Any, data: Any):
        pos, mat = _analytical_ur10e_rg2_fk(data.qpos[:6])
        data.site_xpos[0] = pos
        data.site_xmat[0] = mat.flatten()

    @staticmethod
    def mj_step(model: Any, data: Any):
        alpha = 0.15
        for i in range(6):
            diff = data.ctrl[i] - data.qpos[i]
            data.qvel[i] = diff / 0.016
            data.qpos[i] += alpha * diff

        grip_diff = data.ctrl[6] - data.qpos[6]
        new_qpos = data.qpos[6] + alpha * grip_diff

        tcp_pos = data.site_xpos[0]
        s_pos = getattr(model, "scissors_pos", [-0.630, -0.7287, 0.0219])
        sc_pos = getattr(model, "scalpel_pos", [-0.520, -0.7287, 0.0155])
        dist_s = math.sqrt((tcp_pos[0] - s_pos[0]) ** 2 + (tcp_pos[1] - s_pos[1]) ** 2)
        dist_sc = math.sqrt((tcp_pos[0] - sc_pos[0]) ** 2 + (tcp_pos[1] - sc_pos[1]) ** 2)
        dist_z = abs(tcp_pos[2] - 0.0151)

        min_allowed_q = -0.45  # Closed 0.0 mm
        if dist_z < 0.040:
            if dist_s < 0.060 and dist_s <= dist_sc:
                min_allowed_q = -0.45 + (14.0 / 110.0) * 1.15  # 14.0 mm shank
            elif dist_sc < 0.060 and dist_sc < dist_s:
                min_allowed_q = -0.45 + (12.0 / 110.0) * 1.15  # 12.0 mm neck

        if new_qpos < min_allowed_q and data.qpos[6] >= min_allowed_q - 0.01:
            new_qpos = min_allowed_q
            data.qvel[6] = 0.0
        else:
            data.qvel[6] = grip_diff / 0.016

        data.qpos[6] = new_qpos
        _FallbackMujocoModule.mj_forward(model, data)

    @staticmethod
    def mj_jacSite(model: Any, data: Any, jacp: np.ndarray, jacr: np.ndarray, site_id: int):
        j = _numerical_ur10e_rg2_jacobian(data.qpos[:6])
        jacp[:, :6] = j[:3, :]
        jacr[:, :6] = j[3:, :]

    class viewer:
        @staticmethod
        def launch_passive(model: Any, data: Any):
            raise RuntimeError("GUI viewer unavailable in headless fallback mode")
