#!/usr/bin/env python3
"""
Interactive MuJoCo Console for Universal Robots UR-10e & OnRobot RG-2 Gripper.

Provides an interactive console to test arm motion to tray pose,
home pose, gripper open/close, and query robot telemetry with live 3D visualization.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure local imports work dynamically
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.actuators.context import ActuatorContext
from src.actuators.hal.sim_shims import (
    SimRG2Gripper,
    SimRTDEControlInterface,
    SimRTDEReceiveInterface,
)
from src.actuators.handlers import handle_actuator_command
from src.actuators.sim_ws.mujoco_controller import MujocoSimController


def print_banner():
    """Prints clean interactive console menu."""
    banner = """
============================================================
       MuJoCo UR-10e & RG-2 Gripper Simulation Console
============================================================
 Available Commands:
   tray                       - Smoothly move arm to surgical tray pose
   home                       - Smoothly return arm to home standby pose
   park_arm                   - Execute park_arm intent (home + close gripper + TOOL_HANDLING)
   reset_camera               - Execute reset_camera intent (camera_start_pose + CAMERA_LIGHT)
   move_camera <dir> [cm]     - Camera-frame linear jog (e.g. 'move_camera left 10', 'move up')
   tilt_camera <dir> [deg]    - Camera-center angular tilt (e.g. 'tilt_camera down 20', 'tilt right')
   open                       - Open OnRobot RG-2 gripper
   close                      - Close OnRobot RG-2 gripper
   status                     - Print current joint positions, TCP, and actuator state
   exit                       - Close 3D viewer and exit console
============================================================
"""
    print(banner)


def _dispatch_intent(
    context: ActuatorContext,
    intent: str,
    category: str,
    seq: int,
    slots: dict | None = None,
) -> None:
    """Dispatches an actuator intent through registry.handle_actuator_command."""
    cmd = {
        "command_id": f"cmd_console_{seq:04d}",
        "intent": intent,
        "category": category,
        "status": "EXECUTE",
        "slots": slots if slots is not None else {},
    }
    res = handle_actuator_command(context, cmd)
    if res.get("success"):
        q_deg = [round(d, 1) for d in context.rtde_r._sim.get_actual_q_deg()]
        print(f"✓ {intent} succeeded (mode={context.mode.value}, state={context.state.value}): {q_deg}")
    else:
        reason = res.get("reason") or res.get("error") or "Unknown failure"
        print(f"✗ {intent} failed/rejected: {reason}")


def main():
    parser = argparse.ArgumentParser(
        description="MuJoCo Simulation Interactive Console for UR-10e and RG-2"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without graphical 3D viewer window (headless mode)",
    )
    args = parser.parse_args()

    # Initialize simulation controller and actuator context sharing the same sim instance
    sim = MujocoSimController(headless=args.headless)
    if not args.headless:
        sim.start_viewer()
    else:
        sim.start()

    context = ActuatorContext(
        sim=True,
        headless=args.headless,
        rtde_c=SimRTDEControlInterface(sim_controller=sim),
        rtde_r=SimRTDEReceiveInterface(sim_controller=sim),
        gripper=SimRG2Gripper(sim_controller=sim),
    )
    cmd_seq = 0

    print_banner()

    try:
        while sim.is_running():
            try:
                cmd = input("sim> ").strip()
            except EOFError:
                break

            if not cmd:
                continue

            cmd_lower = cmd.lower()

            if cmd_lower in ("exit", "quit", "q"):
                print("Exiting simulation...")
                break

            elif cmd_lower == "tray":
                sim.move_to_tray(duration=2.5)
                print(f"✓ Reached Tray Pose: {[round(d, 1) for d in sim.get_actual_q_deg()]}")

            elif cmd_lower == "home":
                sim.move_to_home(duration=2.5)
                print(f"✓ Reached Home Pose: {[round(d, 1) for d in sim.get_actual_q_deg()]}")

            elif cmd_lower in ("park_arm", "park"):
                cmd_seq += 1
                _dispatch_intent(context, "park_arm", "TOOL_HANDLING", cmd_seq)

            elif cmd_lower in ("reset_camera", "reset_cam", "camera"):
                cmd_seq += 1
                _dispatch_intent(context, "reset_camera", "CAMERA_LIGHT", cmd_seq)

            elif cmd_lower.startswith(("move_camera ", "move ")):
                parts = cmd_lower.split()
                if len(parts) < 2:
                    print("Usage: move_camera <left|right|up|down|forward|backward> [distance_cm]")
                    continue
                slots: dict = {"direction": parts[1].upper()}
                if len(parts) >= 3:
                    try:
                        slots["distance_cm"] = float(parts[2])
                    except ValueError:
                        print(f"Invalid distance_cm: '{parts[2]}'")
                        continue
                cmd_seq += 1
                _dispatch_intent(context, "move_camera", "CAMERA_LIGHT", cmd_seq, slots=slots)

            elif cmd_lower.startswith(("tilt_camera ", "tilt ")):
                parts = cmd_lower.split()
                if len(parts) < 2:
                    print("Usage: tilt_camera <up|down|left|right> [angle_deg]")
                    continue
                slots = {"direction": parts[1].upper()}
                if len(parts) >= 3:
                    try:
                        slots["angle_deg"] = float(parts[2])
                    except ValueError:
                        print(f"Invalid angle_deg: '{parts[2]}'")
                        continue
                cmd_seq += 1
                _dispatch_intent(context, "tilt_camera", "CAMERA_LIGHT", cmd_seq, slots=slots)

            elif cmd_lower == "open":
                sim.open_gripper(duration=1.0)
                print("✓ RG-2 Gripper Opened.")

            elif cmd_lower == "close":
                sim.close_gripper(duration=1.0)
                print("✓ RG-2 Gripper Closed.")

            elif cmd_lower == "status":
                q_deg = sim.get_actual_q_deg()
                q_rad = sim.get_actual_q()
                tcp = sim.get_actual_tcp_pose()
                ctx_status = context.get_status()
                print("--------------------------------------------------")
                print(f"Actuator State   : {ctx_status['state']} | Mode: {ctx_status['mode']}")
                print(f"Joint Angles (deg): {q_deg}")
                print(f"Joint Angles (rad): {[round(x, 4) for x in q_rad]}")
                print(f"TCP Pose [X,Y,Z,Rx,Ry,Rz]: {tcp}")
                print("--------------------------------------------------")

            else:
                print(
                    f"Unknown command: '{cmd}'. Type: 'tray', 'home', 'park_arm', "
                    "'reset_camera', 'open', 'close', 'status', or 'exit'."
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user. Closing simulation...")
    finally:
        sim.close_viewer()
        print("Simulation closed successfully.")


if __name__ == "__main__":
    main()
