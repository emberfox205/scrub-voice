#!/usr/bin/env python3
"""
Tool Retrieval and Sterile Handover Execution Pipeline.

Implements the multi-stage vision-to-actuation grasp workflow for UR10e & RG-2:
1. Joint space transit to calibrated tray scan pose (moveJ).
2. On-demand snap-and-stop RealSense camera capture and YOLOv8-seg detection.
3. Affordance grasp calculation via PCA with RG-2 linkage arc compensation.
4. Pre-open gripper fingers at standoff height (approach pose).
5. Guarded tactile plunge with F/T contact stopping (|Fz| >= touch_force).
6. Micro-lift above surface and force-controlled clamping with grip confirmation.
7. Retract and transit to handover pose (moveJ).
8. High-frequency wrist F/T pull force monitoring (compliant release).
9. Safe return to home pose.
"""

from __future__ import annotations

import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.actuators.context import ActuatorContext
from src.actuators.control.arm_actions import (
    clear_emergency,
    halt_emergency,
    move_camera,
    park_arm,
    reset_camera,
)
from src.actuators.control.motion_primitives import (
    APPROACH_ACCEL_M_S2,
    APPROACH_SPEED_M_S,
    CLOSE_TABLE_COLLISION_FORCE_N,
    DEFAULT_JOINT_ACCEL_RAD_S2,
    DEFAULT_JOINT_SPEED_RAD_S,
    DEFAULT_TOOL_GRASP_FORCES,
    DEFAULT_TOUCH_SPEED_M_S,
    HOVER_ACCEL_M_S2,
    HOVER_SPEED_M_S,
    MICRO_LIFT_ACCEL_M_S2,
    MICRO_LIFT_SPEED_M_S,
    RETRACT_ACCEL_M_S2,
    RETRACT_SPEED_M_S,
    SAFE_CLOSE_FORCE_N,
    SAFE_CLOSE_WIDTH_MM,
    TOUCH_ACCEL_M_S2,
    MissionAbortedError,
    MissionResult,
    _check_aborted,
    _execute_move_interruptible,
    _interruptible_sleep,
    _is_numeric_seq,
    compute_micro_lift_height_m,
    compute_rg2_fingertip_offset_m,
    make_actuator_result,
)
from src.vision.detector import DetectionResult
from src.vision.grasp_estimator import (
    DEFAULT_TOOL_NOMINAL_SHANK_WIDTH_MM,
    GraspEstimate,
    GraspEstimator,
)
from src.vision.realsense_stream import RealSenseStream

DEFAULT_EXTRINSICS_PATH = Path(__file__).resolve().parent.parent / "camera_extrinsics.json"
DEFAULT_HANDOVER_TIMEOUT_S = 120.0
logger = logging.getLogger("actuators.control.tool_retrieval")

__all__ = [
    "DEFAULT_EXTRINSICS_PATH",
    "DEFAULT_HANDOVER_TIMEOUT_S",
    "DEFAULT_TOOL_GRASP_FORCES",
    "DEFAULT_TOOL_NOMINAL_SHANK_WIDTH_MM",
    "SAFE_CLOSE_FORCE_N",
    "SAFE_CLOSE_WIDTH_MM",
    "CLOSE_TABLE_COLLISION_FORCE_N",
    "compute_rg2_fingertip_offset_m",
    "compute_micro_lift_height_m",
    "MissionResult",
    "MissionAbortedError",
    "acquire_and_estimate_grasp",
    "monitor_handover_release",
    "ToolRetrievalPipeline",
    "park_arm",
    "reset_camera",
    "move_camera",
    "halt_emergency",
    "clear_emergency",
    "make_actuator_result",
]


def acquire_and_estimate_grasp(
    source: str = "realsense",
    target: str = "scissors",
    conf: float = 0.35,
    model: Optional[str] = None,
    sim: bool = False,
    extrinsics_path: Optional[Path] = None,
    fps: int = 15,
    exposure: int = 16600,
    gain: int = 32,
    camera_base_tcp: Optional[List[float]] = None,
) -> GraspEstimate:
    """Captures an on-demand snapshot via RealSenseStream and computes 3D grasp pose."""
    eff_source = source
    if sim and (not source or source.lower() in ("realsense", "auto")):
        eff_source = "sim"

    logger.info("Acquiring on-demand vision snapshot (source: %s)...", eff_source)
    stream = RealSenseStream(
        source=eff_source,
        fps=fps,
        exposure=exposure,
        gain=gain,
    )
    color_img, depth_img_m, intrinsics = stream.capture_snapshot()
    logger.info(
        "Snapshot acquired (%dx%d, depth: %s). Stream stopped.",
        intrinsics.width,
        intrinsics.height,
        depth_img_m is not None,
    )

    estimator = GraspEstimator(
        extrinsics_path=extrinsics_path,
        camera_base_tcp=camera_base_tcp,
    )

    detections: List[DetectionResult] = []
    try:
        from src.vision.detector import ToolDetector

        detector = ToolDetector(
            model_name=model,
            conf_threshold=conf,
            allow_fallback=True,
            use_sim_detector=(eff_source.lower() == "sim" and model is None),
        )
        detections = detector.detect(color_img, target_classes=[target])
    except Exception as e:
        logger.warning("ToolDetector inference error: %s", e)

    if not detections:
        raise RuntimeError(f"Target object '{target}' not detected in camera snapshot.")

    best_det = detections[0]
    logger.info(
        "Identified '%s' (conf: %.2f, bbox: %s)",
        best_det.label,
        best_det.confidence,
        best_det.bbox,
    )

    estimate = estimator.estimate(
        best_det,
        intrinsics,
        depth_img_m,
        camera_base_tcp=camera_base_tcp,
    )
    if estimate is None:
        raise RuntimeError(f"Failed to calculate valid grasp pose for '{target}'")

    logger.info(
        "Grasp Estimate: Approach=%s | Pick=%s | Gripper θ=%.1f° | RG-2 Opening=%.1f mm",
        estimate.robot_approach_pose[:3],
        estimate.robot_pick_pose[:3],
        estimate.yaw_deg,
        estimate.gripper_open_width_mm,
    )
    logger.info(
        "Grasp Telemetry: pixel=%s | cam_m=%s | depth_src=%s (valid=%.0f%%) | tray_tcp=%s",
        estimate.pixel_grasp,
        estimate.camera_coords_m,
        estimate.depth_source,
        estimate.depth_valid_ratio * 100.0,
        [round(float(v), 4) for v in camera_base_tcp] if camera_base_tcp is not None else "default",
    )
    return estimate


def monitor_handover_release(
    rtde_c: Any,
    rtde_r: Any,
    gripper: Any,
    force_threshold_n: float = 10.0,
    timeout_s: float = DEFAULT_HANDOVER_TIMEOUT_S,
    poll_rate_hz: float = 500.0,
    sim_auto_pull: bool = False,
    sim_pull_delay_s: float = 2.0,
    context: Optional[ActuatorContext] = None,
) -> bool:
    """Stabilizes at handover_pose and monitors for surgeon pull force (F_pull >= force_threshold_n)."""
    logger.info("Stabilizing arm at handover pose (0.2s)...")
    _interruptible_sleep(context, 0.2)

    logger.info("Zeroing wrist F/T sensor via rtde_c.zeroFtSensor()...")
    rtde_c.zeroFtSensor()

    logger.info(
        "Monitoring TCP pull force (threshold: %.1f N, timeout: %.1fs)...",
        force_threshold_n,
        timeout_s,
    )

    start_t = time.time()
    poll_interval = 1.0 / max(10.0, poll_rate_hz)
    pull_injected = False

    while time.time() - start_t < timeout_s:
        _check_aborted(context)

        # Automated simulated surgeon pull
        if sim_auto_pull and not pull_injected and (time.time() - start_t >= sim_pull_delay_s):
            logger.info(
                "Triggering simulated surgeon pull (%.1f N >= %.1f N)...",
                force_threshold_n + 2.5,
                force_threshold_n,
            )
            pull_injected = True
            is_sim_shim = type(rtde_r).__name__ == "SimRTDEReceiveInterface"
            if is_sim_shim and hasattr(rtde_r, "_sim") and hasattr(rtde_r._sim, "_simulated_tcp_force"):
                rtde_r._sim._simulated_tcp_force = [0.0, 0.0, force_threshold_n + 2.5, 0.0, 0.0, 0.0]
            elif is_sim_shim and hasattr(rtde_r, "set_simulated_tcp_force"):
                rtde_r.set_simulated_tcp_force([0.0, 0.0, force_threshold_n + 2.5, 0.0, 0.0, 0.0])
            else:
                gripper.open(force_n=20.0)
                _interruptible_sleep(context, 0.5)
                return True

        # Query live 6-axis F/T sensor from UR10e wrist flange
        forces = rtde_r.getActualTCPForce()
        if forces and len(forces) >= 3:
            fx, fy, fz = float(forces[0]), float(forces[1]), float(forces[2])
            f_pull = math.sqrt(fx * fx + fy * fy + fz * fz)

            if f_pull >= force_threshold_n:
                logger.info(
                    "Surgeon pull detected! Force: %.2f N (Fx=%.2f, Fy=%.2f, Fz=%.2f)",
                    f_pull,
                    fx,
                    fy,
                    fz,
                )
                gripper.open(force_n=20.0)
                _interruptible_sleep(context, 0.5)
                return True

        _interruptible_sleep(context, poll_interval)

    logger.warning("Handover safety timeout reached (%.1fs) without surgeon pull.", timeout_s)
    return False


@dataclass
class _SurfaceGeometry:
    """Resolved workspace surface and open-jaw contact heights (meters)."""
    table_floor_z: float
    surface_calib_z: float
    nominal_contact_z: float
    effective_floor_z: float
    actual_open_w_mm: float


class ToolRetrievalPipeline:
    """Modular, stateful execution pipeline for surgical tool pick and handover."""

    def __init__(
        self,
        *,
        target: str,
        context: ActuatorContext,
        source: str = "realsense",
        speed: float = DEFAULT_JOINT_SPEED_RAD_S,
        force_threshold: float = 10.0,
        handover_timeout: Optional[float] = None,
        sim_auto_pull: Optional[bool] = None,
        sim_pull_delay: float = 2.0,
        conf: float = 0.35,
        model: Optional[str] = None,
        fps: int = 15,
        exposure: int = 16600,
        gain: int = 32,
        extrinsics_path: Optional[Path] = None,
        touch_force: float = 5.0,
        touch_speed: float = DEFAULT_TOUCH_SPEED_M_S,
        lift_mm: float = -1.0,
        grasp_force: Optional[float] = None,
        offset_x_mm: float = 0.0,
        offset_y_mm: float = 0.0,
        surface: str = "padded",
        pad_offset_mm: float = 0.0,
    ) -> None:
        self.target = target
        self.context = context
        self.sim = context.sim
        self.rtde_c = context.rtde_c
        self.rtde_r = context.rtde_r
        self.gripper = context.gripper
        self.waypoints = context.waypoints

        self.eff_source = (
            "sim"
            if self.sim and (not source or source.lower() in ("realsense", "auto"))
            else source
        )
        self.speed = speed
        self.force_threshold = force_threshold
        self.eff_handover_timeout = (
            DEFAULT_HANDOVER_TIMEOUT_S if handover_timeout is None else float(handover_timeout)
        )
        self.eff_sim_auto_pull = self.sim if sim_auto_pull is None else bool(sim_auto_pull)
        self.sim_pull_delay = sim_pull_delay
        self.conf = conf
        self.model = model
        self.fps = fps
        self.exposure = exposure
        self.gain = gain
        self.extrinsics_path = extrinsics_path or DEFAULT_EXTRINSICS_PATH
        self.touch_force = touch_force
        self.touch_speed = touch_speed
        self.lift_mm = lift_mm
        self.grasp_force = grasp_force
        self.offset_x_mm = offset_x_mm
        self.offset_y_mm = offset_y_mm
        self.surface = surface
        self.pad_offset_mm = pad_offset_mm

        self._start_time = time.time()
        self._phase = "init"
        self._estimate: Optional[GraspEstimate] = None
        self._geom: Optional[_SurfaceGeometry] = None

    @classmethod
    def execute(
        cls,
        target: str,
        context: ActuatorContext,
        source: str = "realsense",
        speed: float = DEFAULT_JOINT_SPEED_RAD_S,
        force_threshold: float = 10.0,
        handover_timeout: Optional[float] = None,
        sim_auto_pull: Optional[bool] = None,
        sim_pull_delay: float = 2.0,
        conf: float = 0.35,
        model: Optional[str] = None,
        fps: int = 15,
        exposure: int = 16600,
        gain: int = 32,
        extrinsics_path: Optional[Path] = None,
        touch_force: float = 5.0,
        touch_speed: float = DEFAULT_TOUCH_SPEED_M_S,
        lift_mm: float = -1.0,
        grasp_force: Optional[float] = None,
        offset_x_mm: float = 0.0,
        offset_y_mm: float = 0.0,
        surface: str = "padded",
        pad_offset_mm: float = 0.0,
    ) -> MissionResult:
        """Executes full tool retrieval and handover cycle on given ActuatorContext."""
        runner = cls(
            target=target,
            context=context,
            source=source,
            speed=speed,
            force_threshold=force_threshold,
            handover_timeout=handover_timeout,
            sim_auto_pull=sim_auto_pull,
            sim_pull_delay=sim_pull_delay,
            conf=conf,
            model=model,
            fps=fps,
            exposure=exposure,
            gain=gain,
            extrinsics_path=extrinsics_path,
            touch_force=touch_force,
            touch_speed=touch_speed,
            lift_mm=lift_mm,
            grasp_force=grasp_force,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
            surface=surface,
            pad_offset_mm=pad_offset_mm,
        )
        return runner._run()

    def _fail(
        self,
        phase: str,
        message: str,
        *,
        include_estimate: bool = True,
        grip_detected: bool = False,
    ) -> MissionResult:
        return MissionResult(
            success=False,
            target=self.target,
            phase=phase,
            message=message,
            grasp_estimate=self._estimate if include_estimate else None,
            grip_detected=grip_detected,
            handover_released=False,
            elapsed_time_s=time.time() - self._start_time,
        )

    def _safe_retract_to_approach(self, release_width_mm: Optional[float] = None) -> None:
        """
        Recovers safely from a tray-proximity failure:
        1. Optionally opens jaws to a bounded clearance width (avoiding full 110 mm flare).
        2. Lifts linearly to at least max(current_z + 0.05, approach_pose[2]).
        3. Gently closes empty jaws to the unified 4.0 mm safe gap via safe_close().
        """
        if release_width_mm is not None:
            try:
                self.gripper.move(float(release_width_mm), force_n=20.0)
            except MissionAbortedError:
                raise
            except Exception as e:
                logger.warning(
                    "Bounded gripper release to %.1f mm failed during retract: %s",
                    release_width_mm,
                    e,
                )

        if self._estimate is not None:
            retract_pose = list(self._estimate.robot_approach_pose)
            try:
                curr_tcp = self.rtde_r.getActualTCPPose()
                if _is_numeric_seq(curr_tcp, 3):
                    retract_pose[2] = max(float(curr_tcp[2]) + 0.05, float(retract_pose[2]))
            except Exception as e:
                logger.debug("Could not query live TCP Z during safe retract: %s", e)

            try:
                ok_retract = _execute_move_interruptible(
                    self.context,
                    self.rtde_c.moveL,
                    retract_pose,
                    speed=RETRACT_SPEED_M_S,
                    acceleration=RETRACT_ACCEL_M_S2,
                    is_joint=False,
                )
                if not ok_retract:
                    logger.warning("Safe retract moveL returned False (target Z=%.4f m).", retract_pose[2])
            except MissionAbortedError:
                raise
            except Exception as e:
                logger.warning("Safe retract moveL failed: %s", e)

        try:
            self.gripper.safe_close()
        except MissionAbortedError:
            raise
        except Exception as e:
            logger.warning("Post-retract safe_close() failed: %s", e)

    def _run(self) -> MissionResult:
        logger.info(
            "Executing ToolRetrievalPipeline for '%s' (Mode: %s)...",
            self.target,
            "Simulation" if self.sim else "Physical Hardware",
        )
        try:
            tray_tcp, err = self._transit_to_tray()
            if err is not None:
                return err
            self._acquire_and_calibrate_grasp(tray_tcp)

            hover_pose, err = self._pre_open_and_approach()
            if err is not None:
                return err

            contact_tcp, err = self._execute_guarded_touch(hover_pose)
            if err is not None:
                return err

            grip_detected, err = self._micro_lift_and_clamp(contact_tcp)
            if err is not None:
                return err

            return self._handover_and_return(grip_detected)

        except MissionAbortedError as e:
            logger.warning("Mission aborted in phase '%s': %s", self._phase, e)
            return self._fail("aborted", str(e), include_estimate=False)
        except Exception as e:
            logger.error("Mission failed in phase '%s': %s", self._phase, e, exc_info=True)
            return self._fail(self._phase, str(e), include_estimate=False)

    def _transit_to_tray(self) -> Tuple[Optional[List[float]], Optional[MissionResult]]:
        """Phase 1: Transit home -> tray_pose, close gripper, resolve tray TCP pose."""
        self._phase = "transit_home"
        logger.info("[Phase 1] Moving to home_pose (speed=%.2f rad/s)...", self.speed)
        ok_home = _execute_move_interruptible(
            self.context,
            self.rtde_c.moveJ,
            self.waypoints["home_pose"]["joints_rad"],
            speed=self.speed,
            acceleration=DEFAULT_JOINT_ACCEL_RAD_S2,
            is_joint=True,
        )
        if not ok_home:
            return None, self._fail(
                "transit_home_failed",
                "Joint motion to home_pose failed: check UR10e Remote Control / RTDE connection",
                include_estimate=False,
            )
        logger.info("[Phase 1] Safe-closing gripper fingers to %.1f mm at home_pose...", SAFE_CLOSE_WIDTH_MM)
        self.gripper.safe_close()
        _check_aborted(self.context)

        self._phase = "transit_tray"
        logger.info("[Phase 1] Moving to tray_pose (speed=%.2f rad/s)...", self.speed)
        ok_tray = _execute_move_interruptible(
            self.context,
            self.rtde_c.moveJ,
            self.waypoints["tray_pose"]["joints_rad"],
            speed=self.speed,
            acceleration=DEFAULT_JOINT_ACCEL_RAD_S2,
            is_joint=True,
        )
        if not ok_tray:
            return None, self._fail(
                "transit_tray_failed",
                "Joint motion to tray_pose failed: check UR10e Remote Control / RTDE connection",
                include_estimate=False,
            )
        logger.info(
            "[Phase 1] Safe-closing gripper fingers to %.1f mm at tray_pose before vision snapshot...",
            SAFE_CLOSE_WIDTH_MM,
        )
        self.gripper.safe_close()
        _interruptible_sleep(self.context, 0.3)  # Vibration damping dwell

        tray_tcp = None
        if "tray_pose" in self.waypoints and "tcp_pose" in self.waypoints["tray_pose"]:
            tray_tcp = [float(v) for v in self.waypoints["tray_pose"]["tcp_pose"]]

        try:
            actual_tcp = self.rtde_r.getActualTCPPose()
            if actual_tcp and len(actual_tcp) == 6 and not self.sim:
                tray_tcp = [float(v) for v in actual_tcp]
        except Exception as e:
            logger.debug("Could not query live TCP pose via RTDE: %s", e)

        return tray_tcp, None

    def _acquire_and_calibrate_grasp(self, tray_tcp: Optional[List[float]]) -> None:
        """Phase 2: Snap-and-stop vision capture, grasp estimation, and surface Z calibration."""
        self._phase = "vision_grasp_estimation"
        logger.info("[Phase 2] Capturing snapshot & calculating grasp pose for '%s'...", self.target)
        estimate = acquire_and_estimate_grasp(
            source=self.eff_source,
            target=self.target,
            conf=self.conf,
            model=self.model,
            sim=self.sim,
            extrinsics_path=self.extrinsics_path,
            fps=self.fps,
            exposure=self.exposure,
            gain=self.gain,
            camera_base_tcp=tray_tcp,
        )
        _check_aborted(self.context)

        table_floor_z = -0.0025
        if "table_contact_pose" in self.waypoints and "tcp_pose" in self.waypoints["table_contact_pose"]:
            table_floor_z = float(self.waypoints["table_contact_pose"]["tcp_pose"][2])

        surface_calib_z = 0.0151
        if self.surface == "padded":
            if "padded_contact_pose" in self.waypoints and "tcp_pose" in self.waypoints["padded_contact_pose"]:
                surface_calib_z = float(self.waypoints["padded_contact_pose"]["tcp_pose"][2])
            elif "tray_contact_pose" in self.waypoints and "tcp_pose" in self.waypoints["tray_contact_pose"]:
                surface_calib_z = float(self.waypoints["tray_contact_pose"]["tcp_pose"][2])
            surface_calib_z += self.pad_offset_mm / 1000.0
        else:
            surface_calib_z = table_floor_z

        surface_calib_z = max(surface_calib_z, table_floor_z)
        estimate.robot_pick_pose[2] = surface_calib_z

        fingertip_offset_m = compute_rg2_fingertip_offset_m(estimate.gripper_open_width_mm)
        if abs(self.offset_x_mm) > 1e-4 or abs(self.offset_y_mm) > 1e-4:
            dx_m = self.offset_x_mm / 1000.0
            dy_m = self.offset_y_mm / 1000.0
            estimate.robot_approach_pose[0] += dx_m
            estimate.robot_approach_pose[1] += dy_m
            estimate.robot_pick_pose[0] += dx_m
            estimate.robot_pick_pose[1] += dy_m

        self._estimate = estimate
        self._geom = _SurfaceGeometry(
            table_floor_z=table_floor_z,
            surface_calib_z=surface_calib_z,
            nominal_contact_z=surface_calib_z - fingertip_offset_m,
            effective_floor_z=table_floor_z - fingertip_offset_m,
            actual_open_w_mm=float(estimate.gripper_open_width_mm),
        )

    def _pre_open_and_approach(self) -> Tuple[List[float], Optional[MissionResult]]:
        """Phase 3a: Pre-open gripper, move linearly to approach & hover poses, tare F/T sensor."""
        assert self._estimate is not None and self._geom is not None
        estimate = self._estimate
        geom = self._geom

        self._phase = "pre_open_gripper"
        logger.info("[Phase 3] Pre-opening RG-2 gripper to %.1f mm...", estimate.gripper_open_width_mm)
        self.gripper.move(estimate.gripper_open_width_mm, force_n=20.0)
        _check_aborted(self.context)

        try:
            open_state = self.gripper.get_state()
            if isinstance(open_state, dict) and isinstance(open_state.get("width_mm"), (int, float)):
                geom.actual_open_w_mm = float(open_state["width_mm"])
                fingertip_offset_m = compute_rg2_fingertip_offset_m(geom.actual_open_w_mm)
                geom.nominal_contact_z = geom.surface_calib_z - fingertip_offset_m
                geom.effective_floor_z = geom.table_floor_z - fingertip_offset_m
        except Exception:
            pass

        self._phase = "approach"
        logger.info("[Phase 3] Moving linearly to approach_pose (Z=%.4f m)...", estimate.robot_approach_pose[2])
        ok_approach = _execute_move_interruptible(
            self.context,
            self.rtde_c.moveL,
            estimate.robot_approach_pose,
            speed=min(self.speed, APPROACH_SPEED_M_S),
            acceleration=APPROACH_ACCEL_M_S2,
            is_joint=False,
        )
        if not ok_approach:
            return [], self._fail(
                "approach_failed",
                "Linear motion to approach pose failed: target TCP unreachable",
            )

        self._phase = "fast_hover"
        hover_clearance_m = 0.020
        hover_pose = list(estimate.robot_approach_pose)
        hover_pose[0] = estimate.robot_pick_pose[0]
        hover_pose[1] = estimate.robot_pick_pose[1]
        hover_pose[2] = geom.nominal_contact_z + hover_clearance_m

        ok_hover = _execute_move_interruptible(
            self.context,
            self.rtde_c.moveL,
            hover_pose,
            speed=min(self.speed, HOVER_SPEED_M_S),
            acceleration=HOVER_ACCEL_M_S2,
            is_joint=False,
        )
        if not ok_hover:
            self._safe_retract_to_approach()
            return [], self._fail(
                "hover_failed",
                "Rapid descent to hover pose failed: target TCP unreachable",
            )

        self._phase = "quiescent_tare"
        _interruptible_sleep(self.context, 0.15)
        try:
            self.rtde_c.zeroFtSensor()
            _interruptible_sleep(self.context, 0.05)
        except MissionAbortedError:
            raise
        except Exception as e:
            logger.debug("zeroFtSensor warning: %s", e)

        return hover_pose, None

    def _execute_guarded_touch(
        self, hover_pose: List[float]
    ) -> Tuple[List[float], Optional[MissionResult]]:
        """Phase 3b: Guarded tactile plunge with F/T contact stopping and floor clamp."""
        assert self._geom is not None
        geom = self._geom

        self._phase = "guarded_touch"
        plunge_floor_z = geom.nominal_contact_z if self.sim else geom.effective_floor_z
        target_touch = list(hover_pose)
        target_touch[2] = plunge_floor_z
        creep_speed = max(0.002, float(self.touch_speed))
        max_plunge_stroke_m = max(0.015, (hover_pose[2] - plunge_floor_z) + 0.005)

        ok_plunge = self.rtde_c.moveL(target_touch, speed=creep_speed, acceleration=TOUCH_ACCEL_M_S2, asynchronous=True)
        if not ok_plunge:
            self._safe_retract_to_approach()
            return [], self._fail(
                "plunge_failed",
                "Guarded plunge moveL initiation failed: target TCP unreachable",
            )

        contact_detected = False
        plunge_t0 = time.time()
        timeout_plunge = max(6.0, (max_plunge_stroke_m / creep_speed) * 1.8)
        consecutive_force_hits = 0

        while time.time() - plunge_t0 < timeout_plunge:
            if self.context.is_aborted():
                try:
                    self.rtde_c.stopL(a=2.0)
                except Exception:
                    pass
                raise MissionAbortedError("Guarded touch aborted by emergency command")

            curr_tcp = self.rtde_r.getActualTCPPose()
            curr_z = curr_tcp[2] if curr_tcp and len(curr_tcp) >= 3 else hover_pose[2]

            forces = self.rtde_r.getActualTCPForce()
            if forces and len(forces) >= 3:
                if abs(float(forces[2])) >= self.touch_force:
                    consecutive_force_hits += 1
                    if consecutive_force_hits >= 2:
                        self.rtde_c.stopL(a=2.0)
                        contact_detected = True
                        break
                else:
                    consecutive_force_hits = 0

            if curr_tcp and curr_tcp[2] <= plunge_floor_z + 0.0005:
                self.rtde_c.stopL(a=2.0)
                break

            if (hover_pose[2] - curr_z) >= max_plunge_stroke_m:
                self.rtde_c.stopL(a=2.0)
                break

            time.sleep(0.004)

        if not contact_detected:
            try:
                self.rtde_c.stopL(a=2.0)
            except Exception:
                pass
            if not self.sim:
                msg = (
                    f"Guarded touch stopped at floor limit (Z={plunge_floor_z:.4f} m) "
                    f"without |Fz| >= {self.touch_force:.1f} N contact trigger"
                )
                logger.warning("%s; aborting grasp and retracting.", msg)
                self._safe_retract_to_approach()
                return [], self._fail("guarded_touch_failed", msg)
        _interruptible_sleep(self.context, 0.05)

        contact_tcp = self.rtde_r.getActualTCPPose()
        if not contact_tcp or len(contact_tcp) < 6:
            contact_tcp = list(hover_pose)
            contact_tcp[2] = geom.nominal_contact_z

        return list(contact_tcp), None

    def _resolve_grasp_force(self) -> float:
        if self.grasp_force is not None:
            return float(self.grasp_force)
        label_lower = self.target.lower()
        for k_tool, f_val in DEFAULT_TOOL_GRASP_FORCES.items():
            if k_tool in label_lower:
                return f_val
        return 20.0

    def _micro_lift_and_clamp(
        self, contact_tcp: List[float]
    ) -> Tuple[bool, Optional[MissionResult]]:
        """Phase 3c: RG-2 linkage micro-lift, force-controlled clamp, collision guard, and retract."""
        assert self._estimate is not None and self._geom is not None
        estimate = self._estimate
        geom = self._geom

        self._phase = "micro_lift"
        total_lift_m = compute_micro_lift_height_m(geom.actual_open_w_mm, self.lift_mm)
        lift_pose = list(contact_tcp)
        lift_pose[2] = float(contact_tcp[2]) + total_lift_m
        logger.info(
            "[Phase 3] Micro-lifting %.2f mm (linkage %.2f mm + pad clearance %.2f mm) to Z=%.4f m...",
            total_lift_m * 1000.0,
            compute_rg2_fingertip_offset_m(geom.actual_open_w_mm) * 1000.0,
            float(self.lift_mm),
            lift_pose[2],
        )
        _execute_move_interruptible(
            self.context,
            self.rtde_c.moveL,
            lift_pose,
            speed=MICRO_LIFT_SPEED_M_S,
            acceleration=MICRO_LIFT_ACCEL_M_S2,
            is_joint=False,
        )
        _interruptible_sleep(self.context, 0.1)

        self._phase = "grasp"
        eff_grasp_force = self._resolve_grasp_force()

        pre_close_fz: Optional[float] = None
        if not self.sim:
            try:
                pre_forces = self.rtde_r.getActualTCPForce()
                if _is_numeric_seq(pre_forces, 3):
                    pre_close_fz = float(pre_forces[2])
            except Exception:
                pass

        if self.sim and hasattr(self.gripper, "_sim") and self.eff_source != "sim":
            self.gripper._sim._simulated_contact_override = True

        close_state = self.gripper.close(force_n=eff_grasp_force)
        _check_aborted(self.context)
        grip_detected = bool(close_state.get("grip_detected", False))
        width_mm = float(close_state.get("width_mm", 0.0))
        safety_active = bool(close_state.get("safety_circuit_active", False))

        table_collision_detected = False
        delta_fz = 0.0
        if not self.sim and pre_close_fz is not None:
            try:
                post_forces = self.rtde_r.getActualTCPForce()
                if _is_numeric_seq(post_forces, 3):
                    delta_fz = abs(float(post_forces[2]) - pre_close_fz)
                    if delta_fz >= CLOSE_TABLE_COLLISION_FORCE_N:
                        table_collision_detected = True
                        logger.warning(
                            "Abnormal vertical F/T spike during jaw closure (|ΔFz|=%.2f N >= %.1f N): "
                            "rejecting possible table collision.",
                            delta_fz,
                            CLOSE_TABLE_COLLISION_FORCE_N,
                        )
            except Exception:
                pass

        if safety_active or table_collision_detected or not grip_detected or width_mm < 1.0:
            self._safe_retract_to_approach(release_width_mm=estimate.gripper_open_width_mm)
            if table_collision_detected:
                fail_msg = (
                    f"Grasp rejected: vertical F/T spike during closure (|ΔFz|={delta_fz:.2f} N) "
                    f"indicates table/surface collision (width={width_mm:.1f} mm)"
                )
            elif safety_active:
                fail_msg = f"Grasp aborted: RG-2 safety circuit triggered (width={width_mm:.1f} mm)"
            else:
                fail_msg = f"Grasp verification failed: grip not detected on '{self.target}' (width={width_mm:.1f} mm)"
            return False, self._fail("grasp_failed", fail_msg)

        self._phase = "retract"
        _execute_move_interruptible(
            self.context,
            self.rtde_c.moveL,
            estimate.robot_approach_pose,
            speed=RETRACT_SPEED_M_S,
            acceleration=RETRACT_ACCEL_M_S2,
            is_joint=False,
        )
        return grip_detected, None

    def _handover_and_return(self, grip_detected: bool) -> MissionResult:
        """Phase 4: Transit to handover pose, monitor pull release, and return to home_pose."""
        self._phase = "traverse_handover"
        _execute_move_interruptible(
            self.context,
            self.rtde_c.moveJ,
            self.waypoints["handover_pose"]["joints_rad"],
            speed=self.speed,
            acceleration=DEFAULT_JOINT_ACCEL_RAD_S2,
            is_joint=True,
        )

        self._phase = "handover_release"
        handover_released = monitor_handover_release(
            rtde_c=self.rtde_c,
            rtde_r=self.rtde_r,
            gripper=self.gripper,
            force_threshold_n=self.force_threshold,
            timeout_s=self.eff_handover_timeout,
            sim_auto_pull=self.eff_sim_auto_pull,
            sim_pull_delay_s=self.sim_pull_delay,
            context=self.context,
        )

        if not handover_released:
            return self._fail(
                "handover_timeout",
                f"Surgeon pull not detected within {self.eff_handover_timeout:.1f}s timeout.",
                grip_detected=grip_detected,
            )

        self._phase = "return_home"
        _execute_move_interruptible(
            self.context,
            self.rtde_c.moveJ,
            self.waypoints["home_pose"]["joints_rad"],
            speed=self.speed,
            acceleration=DEFAULT_JOINT_ACCEL_RAD_S2,
            is_joint=True,
        )
        self.gripper.safe_close()

        return MissionResult(
            success=True,
            target=self.target,
            phase="completed",
            message="Mission executed successfully",
            grasp_estimate=self._estimate,
            grip_detected=grip_detected,
            handover_released=handover_released,
            elapsed_time_s=time.time() - self._start_time,
        )
