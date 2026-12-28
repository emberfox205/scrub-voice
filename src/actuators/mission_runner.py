#!/usr/bin/env python3
"""
Automated Vision-to-Actuation Grasp and Handover Pipeline for UR10e & OnRobot RG-2.

Orchestrates the complete surgical retrieval workflow:
1. Transit from home_pose to tray_pose via joint interpolation (moveJ).
2. On-demand snap-and-stop vision capture via RealSense RGB-D (stops camera to save Pi CPU).
3. YOLOv8-seg tool detection and PCA-based affordance grasp estimation.
4. Pre-opening of RG-2 gripper fingers at standoff height (approach_pose).
5. Guarded linear plunge (moveL) to pick_pose (capped at 3 cm/s).
6. Clamping of object with 25 N force and grip confirmation.
7. Retraction straight up (moveL) and transit to handover_pose via moveJ.
8. Compliant handover release via high-frequency wrist F/T sensor monitoring (F_pull >= 10 N).
9. Safe dwell (0.5s) and return to home_pose.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

# Dynamic root resolution
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.actuators.context import ActuatorContext
from src.actuators.control.motion_primitives import (
    DEFAULT_JOINT_SPEED_RAD_S,
    DEFAULT_TOOL_GRASP_FORCES,
    DEFAULT_TOUCH_SPEED_M_S,
    MissionResult,
    compute_micro_lift_height_m,
    compute_rg2_fingertip_offset_m,
)
from src.actuators.control.tool_retrieval import (
    DEFAULT_HANDOVER_TIMEOUT_S,
    DEFAULT_TOOL_NOMINAL_SHANK_WIDTH_MM,
    ToolRetrievalPipeline,
    acquire_and_estimate_grasp,
    monitor_handover_release,
)
from src.vision.detector import DetectionResult
from src.vision.grasp_estimator import GraspEstimate, GraspEstimator
from src.vision.realsense_stream import RealSenseStream

DEFAULT_EXTRINSICS_PATH = Path(__file__).resolve().parent / "camera_extrinsics.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [MissionRunner] %(message)s",
)
logger = logging.getLogger("actuators.mission_runner")


def run_mission(
    target: str = "scissors",
    sim: bool = False,
    headless: Optional[bool] = None,
    robot_ip: Optional[str] = None,
    gripper_ip: Optional[str] = None,
    source: str = "realsense",
    speed: float = DEFAULT_JOINT_SPEED_RAD_S,
    force_threshold: float = 10.0,
    handover_timeout: Optional[float] = DEFAULT_HANDOVER_TIMEOUT_S,
    sim_auto_pull: Optional[bool] = None,
    sim_pull_delay: float = 2.0,
    conf: float = 0.35,
    model: Optional[str] = None,
    fps: int = 15,
    exposure: int = 16600,
    gain: int = 32,
    waypoints_path: Optional[Path] = None,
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
    """
    Executes the end-to-end vision-to-actuation grasp and handover pipeline.
    """
    context = ActuatorContext(
        robot_ip=robot_ip,
        gripper_ip=gripper_ip,
        sim=sim,
        headless=headless,
        waypoints_path=waypoints_path,
    )
    return ToolRetrievalPipeline.execute(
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


def main():
    parser = argparse.ArgumentParser(
        description="UR10e & OnRobot RG-2 Vision-to-Actuation Grasp and Handover Mission"
    )
    parser.add_argument("--target", type=str, default="scissors", help="Target tool label (default: scissors)")
    parser.add_argument("--sim", action="store_true", help="Run against MuJoCo physics simulation")
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run simulation in headless mode (default: auto-detect display)",
    )
    parser.add_argument("--robot-ip", type=str, default=None, help="UR10e robot IP address (default: 192.168.1.105)")
    parser.add_argument("--gripper-ip", type=str, default=None, help="OnRobot Compute Box IP (default: 192.168.1.101)")
    parser.add_argument(
        "--source", type=str, default="realsense",
        help="Camera source ('realsense', 'auto', or image file path)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_JOINT_SPEED_RAD_S,
        help=f"Joint motion speed in rad/s (default: {DEFAULT_JOINT_SPEED_RAD_S:.2f} rad/s)",
    )
    parser.add_argument(
        "--surface", type=str, choices=["padded", "table"], default="padded",
        help="Target workspace surface reference (default: 'padded')",
    )
    parser.add_argument(
        "--pad-offset-mm", type=float, default=0.0,
        help="Fine-tuning vertical offset in mm for varying foam pad stacks (default: 0.0 mm)",
    )
    parser.add_argument(
        "--force-threshold", type=float, default=10.0,
        help="Surgeon pull trigger force threshold in Newtons (default: 10.0 N)",
    )
    parser.add_argument(
        "--handover-timeout", type=float, default=DEFAULT_HANDOVER_TIMEOUT_S,
        help=f"Max seconds to wait for surgeon pull (default: {DEFAULT_HANDOVER_TIMEOUT_S:.1f}s)",
    )
    parser.add_argument(
        "--sim-auto-pull",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Trigger automated surgeon pull in simulation (default: enabled in --sim, disabled on hardware)",
    )
    parser.add_argument(
        "--sim-pull-delay", type=float, default=2.0,
        help="Seconds before triggering simulated pull (default: 2.0s)",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold (default: 0.35)")
    parser.add_argument("--model", type=str, default=None, help="Optional model checkpoint path")
    parser.add_argument("--fps", type=int, default=15, help="Camera stream framerate (default: 15)")
    parser.add_argument("--exposure", type=int, default=16600, help="Manual exposure in microseconds (default: 16600)")
    parser.add_argument("--gain", type=int, default=32, help="Sensor hardware gain (default: 32)")
    parser.add_argument(
        "--touch-force", type=float, default=5.0,
        help="Contact force threshold in N to detect surface touch during plunge (default: 5.0 N)",
    )
    parser.add_argument(
        "--touch-speed",
        type=float,
        default=DEFAULT_TOUCH_SPEED_M_S,
        help=(
            f"Creep speed in m/s for second stage guarded descent to touch "
            f"(default: {DEFAULT_TOUCH_SPEED_M_S:.3f} m/s = {DEFAULT_TOUCH_SPEED_M_S * 100:.1f} cm/s)"
        ),
    )
    parser.add_argument(
        "--lift-mm", type=float, default=-1.0,
        help="Micro-lift distance in mm above contact before grasping (default: -1.0 mm)",
    )
    parser.add_argument(
        "--grasp-force", type=float, default=None,
        help="Gripper clamping force in N for tool grasp (default: tool-specific, 12-20 N)",
    )
    parser.add_argument(
        "--offset-x", type=float, default=0.0,
        help="Lateral X compensation offset in mm (shifts tool grasp left/right, default: 0.0)",
    )
    parser.add_argument(
        "--offset-y", type=float, default=0.0,
        help="Lateral Y compensation offset in mm (shifts tool grasp forward/backward, default: 0.0)",
    )

    args = parser.parse_args()

    result = run_mission(
        target=args.target,
        sim=args.sim,
        headless=args.headless,
        robot_ip=args.robot_ip,
        gripper_ip=args.gripper_ip,
        source=args.source,
        speed=args.speed,
        force_threshold=args.force_threshold,
        handover_timeout=args.handover_timeout,
        sim_auto_pull=args.sim_auto_pull,
        sim_pull_delay=args.sim_pull_delay,
        conf=args.conf,
        model=args.model,
        fps=args.fps,
        exposure=args.exposure,
        gain=args.gain,
        touch_force=args.touch_force,
        touch_speed=args.touch_speed,
        lift_mm=args.lift_mm,
        grasp_force=args.grasp_force,
        offset_x_mm=args.offset_x,
        offset_y_mm=args.offset_y,
        surface=args.surface,
        pad_offset_mm=args.pad_offset_mm,
    )

    if result.success:
        print("\n=======================================================")
        print(" MISSION COMPLETED SUCCESSFULLY")
        print("=======================================================")
        print(f" Target Object    : {result.target}")
        print(f" Grip Confirmed   : {result.grip_detected}")
        print(f" Handover Release : {result.handover_released}")
        print(f" Total Duration   : {result.elapsed_time_s:.2f} s")
        print("=======================================================\n")
    else:
        print("\n=======================================================")
        print(" MISSION EXECUTION FAILED")
        print("=======================================================")
        print(f" Phase Failed     : {result.phase}")
        print(f" Error            : {result.message}")
        print(f" Elapsed Time     : {result.elapsed_time_s:.2f} s")
        print("=======================================================\n")

    if args.sim and args.headless is not True:
        try:
            from src.actuators.hal.sim_shims import get_shared_sim
            sim_ctrl = get_shared_sim()
            if sim_ctrl and sim_ctrl.viewer:
                print("[MuJoCo] Simulation complete. Interactive 3D viewer is active.")
                print("[MuJoCo] Inspect the scene with mouse controls, then close the viewer window or press Ctrl+C to exit.\n")
                while sim_ctrl.viewer.is_running():
                    time.sleep(0.1)
                sim_ctrl.close_viewer()
        except (KeyboardInterrupt, BaseException):
            try:
                from src.actuators.hal.sim_shims import reset_shared_sim
                reset_shared_sim()
            except BaseException:
                pass

    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
