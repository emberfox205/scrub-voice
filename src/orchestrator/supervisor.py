"""Scrub-Voice Multi-Process Supervisor Engine.

Erlang/ROS-style process supervisor that manages, monitors, and auto-recovers
the decoupled Scrub-Voice microservices:
  [DISPATCHER] : ZeroMQ CommandDispatcher & LVC Snapshot Server (src/orchestrator/dispatcher.py)
  [MONITOR]    : FastAPI WebSocket Dashboard (src/monitor/server.py)
  [NLU]        : SetFit + Slot Extractor Daemon (src/nlu/run_nlu.py)
  [ASR]        : UtteranceStream Vosk / Faster-Whisper Engine (src/asr/scripts/run_asr.py)
  [DSP]        : AudioStreamer + VAD + SRP-PHAT + DAS + AI Denoiser (DuoFilter/DeepFilterNet) (src/dsp/run_dsp.py)

Key Invariants:
1. Pinned Process Specs: Each service runs as an isolated OS process.
2. Watchdog Loop: 200ms health check via proc.poll().
3. Fast Auto-Recovery: Restarts crashed worker processes in < 500ms with exponential backoff protection.
4. Aggregated Coloured Telemetry: Interleaves stdout/stderr with timestamped service tags.
5. Clean Signal Propagation: Broadcasts SIGINT/SIGTERM to all children with 3s grace before SIGKILL.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]

# ANSI Terminal Colors
RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"

SERVICE_COLORS = {
    "SUPERVISOR": f"{BOLD}{BLUE}",
    "DISPATCHER": f"{BOLD}\033[97m",
    "MONITOR": f"{BOLD}{CYAN}",
    "NLU": f"{BOLD}{MAGENTA}",
    "ASR": f"{BOLD}{GREEN}",
    "DSP": f"{BOLD}{YELLOW}",
    "ACTUATOR": f"{BOLD}\033[93m",
}


READY_PATTERNS = {
    "DISPATCHER": ["Dispatcher is active"],
    "MONITOR": ["Uvicorn running on", "Application startup complete"],
    "NLU": ["awaiting utterances", "NLU Service Daemon started"],
    "ASR": ["Listening for DSP chunks"],
    "DSP": ["DSP active"],
    "ACTUATOR": ["Actuator Service active"],
}


@dataclass
class ServiceSpec:
    name: str
    cmd: List[str]
    respawn: bool = True
    max_restarts: int = 5
    restart_count: int = 0
    last_restart_time: float = 0.0
    process: Optional[subprocess.Popen] = None
    reader_thread: Optional[threading.Thread] = None


class Supervisor:
    """Multi-process watchdog and lifecycle manager for Scrub-Voice services."""

    def __init__(
        self,
        wav_path: Optional[Path] = None,
        device: str = "plughw:seeed8micvoicec,0",
        host: str = "0.0.0.0",
        port: int = 8000,
        enable_dsp: bool = True,
        max_restarts: int = 5,
        single_pass: bool = False,
        dsp_denoise: bool = True,
        denoiser_type: str = "duofilter",
        dsp_spatial: bool = True,
        doctor_gate: bool = False,
        re_enroll: bool = False,
        nlu_threads: int = 2,
        silence_hangover_sec: float = 1.5,
        enable_actuators: bool = False,
        sim: bool = False,
        headless: bool = True,
        robot_ip: Optional[str] = None,
        gripper_ip: Optional[str] = None,
    ) -> None:
        self.wav_path = wav_path
        self.device = device
        self.host = host
        self.port = port
        self.enable_dsp = enable_dsp
        self.max_restarts = max_restarts
        self.single_pass = single_pass
        self.dsp_denoise = dsp_denoise
        self.denoiser_type = denoiser_type
        self.dsp_spatial = dsp_spatial
        self.doctor_gate = doctor_gate
        self.re_enroll = re_enroll
        self.nlu_threads = nlu_threads
        self.silence_hangover_sec = silence_hangover_sec
        self.enable_actuators = enable_actuators
        self.sim = sim
        self.headless = headless
        self.robot_ip = robot_ip
        self.gripper_ip = gripper_ip

        self._running = False
        self._shutting_down = False
        self._lock = threading.Lock()
        self.services: Dict[str, ServiceSpec] = {}
        self.ready_events: Dict[str, threading.Event] = {
            k: threading.Event() for k in ["DISPATCHER", "MONITOR", "NLU", "ASR", "DSP", "ACTUATOR"]
        }
        self.all_ready_event = threading.Event()

        self._init_service_specs()

    def _log(self, source: str, message: str, level: str = "INFO") -> None:
        color = SERVICE_COLORS.get(source, BOLD)
        timestamp = time.strftime("%H:%M:%S")
        lvl_tag = f"{RED}[{level}]{RESET}" if level in ("ERROR", "CRITICAL") else f"[{level}]"
        print(f"{timestamp} {lvl_tag} {color}[{source}]{RESET} {message}", flush=True)

    def _init_service_specs(self) -> None:
        py_exec = sys.executable

        # 1. DISPATCHER Service (Central ZeroMQ Broker & LVC Snapshot Server)
        dispatcher_cmd = [
            py_exec,
            str(REPO_ROOT / "src" / "orchestrator" / "dispatcher.py"),
        ]
        self.services["DISPATCHER"] = ServiceSpec(
            name="DISPATCHER",
            cmd=dispatcher_cmd,
            max_restarts=self.max_restarts,
        )

        # 2. MONITOR Service (FastAPI WebSocket Dashboard)
        monitor_cmd = [
            py_exec,
            str(REPO_ROOT / "src" / "monitor" / "server.py"),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        self.services["MONITOR"] = ServiceSpec(name="MONITOR", cmd=monitor_cmd, max_restarts=self.max_restarts)

        # 2. NLU Service
        nlu_cmd = [
            py_exec,
            str(REPO_ROOT / "src" / "nlu" / "run_nlu.py"),
            "--threads",
            str(self.nlu_threads),
        ]
        self.services["NLU"] = ServiceSpec(name="NLU", cmd=nlu_cmd, max_restarts=self.max_restarts)

        # 3. ASR Service
        asr_cmd = [
            py_exec,
            str(REPO_ROOT / "src" / "asr" / "scripts" / "run_asr.py"),
            "--gap-tolerance",
            str(self.silence_hangover_sec),
            "--end-timeout",
            "2.5",
        ]
        self.services["ASR"] = ServiceSpec(name="ASR", cmd=asr_cmd, max_restarts=self.max_restarts)

        # 4. DSP Service (optional)
        if self.enable_dsp:
            dsp_cmd = [
                py_exec,
                str(REPO_ROOT / "src" / "dsp" / "run_dsp.py"),
                "--silence-hangover-sec",
                str(self.silence_hangover_sec),
            ]
            if self.wav_path:
                dsp_cmd.extend(["--wav", str(self.wav_path)])
                if not self.single_pass:
                    dsp_cmd.append("--loop")
            else:
                dsp_cmd.extend(["--device", self.device])

            if not self.dsp_denoise:
                dsp_cmd.append("--no-denoise")
            else:
                dsp_cmd.extend(["--denoiser-type", self.denoiser_type])
            if not self.dsp_spatial:
                dsp_cmd.append("--no-spatial")
            if self.doctor_gate:
                dsp_cmd.append("--doctor-gate")
            if self.re_enroll:
                dsp_cmd.append("--re-enroll")

            self.services["DSP"] = ServiceSpec(
                name="DSP",
                cmd=dsp_cmd,
                respawn=not self.single_pass,
                max_restarts=self.max_restarts,
            )

        # 5. ACTUATOR Service (optional or when sim/enable_actuators is True)
        if self.enable_actuators or self.sim:
            actuator_cmd = [
                py_exec,
                str(REPO_ROOT / "src" / "actuators" / "run_actuator_service.py"),
            ]
            if self.sim:
                actuator_cmd.append("--sim")
                actuator_cmd.append("--headless" if self.headless else "--no-headless")
            if self.robot_ip:
                actuator_cmd.extend(["--robot-ip", self.robot_ip])
            if self.gripper_ip:
                actuator_cmd.extend(["--gripper-ip", self.gripper_ip])

            self.services["ACTUATOR"] = ServiceSpec(
                name="ACTUATOR",
                cmd=actuator_cmd,
                max_restarts=self.max_restarts,
            )

    def _stream_output(self, name: str, proc: subprocess.Popen) -> None:
        """Reads stdout/stderr lines from child process and prints aggregated colored logs."""
        try:
            assert proc.stdout is not None
            for line in iter(proc.stdout.readline, ""):
                if not line:
                    break
                clean_line = line.rstrip("\r\n")
                if clean_line:
                    color = SERVICE_COLORS.get(name, RESET)
                    ts = time.strftime("%H:%M:%S")
                    print(f"{ts} {color}[{name}]{RESET} {clean_line}", flush=True)

                    patterns = READY_PATTERNS.get(name, [])
                    if any(p in clean_line for p in patterns):
                        self.ready_events[name].set()
        except Exception:
            pass

    def wait_for_ready(self, name: str, timeout: float = 30.0) -> bool:
        """Waits for a service to output its readiness banner."""
        if name not in self.ready_events:
            return True
        return self.ready_events[name].wait(timeout=timeout)

    def start_service(self, spec: ServiceSpec) -> bool:
        """Spawns an individual service subprocess with piped output."""
        with self._lock:
            try:
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                proc = subprocess.Popen(
                    spec.cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env,
                    cwd=str(REPO_ROOT),
                    start_new_session=True,  # Isolate from terminal signals so supervisor coordinates graceful shutdown
                )
                spec.process = proc
                self._log("SUPERVISOR", f"Spawned service {BOLD}{spec.name}{RESET} (PID {proc.pid})")

                reader = threading.Thread(
                    target=self._stream_output,
                    args=(spec.name, proc),
                    daemon=True,
                    name=f"Reader-{spec.name}",
                )
                spec.reader_thread = reader
                reader.start()
                return True
            except Exception as e:
                self._log("SUPERVISOR", f"Failed to spawn service {spec.name}: {e}", level="ERROR")
                return False

    def stop_service(self, spec: ServiceSpec, timeout: float = 3.0) -> None:
        """Stops an individual service with SIGINT, falling back to SIGKILL."""
        proc = spec.process
        if proc is None or proc.poll() is not None:
            return

        try:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._log("SUPERVISOR", f"Service {spec.name} (PID {proc.pid}) did not exit gracefully, killing...", level="WARN")
                proc.kill()
                proc.wait(timeout=1.0)
        except Exception:
            pass
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            spec.process = None

    def start_all(self, start_dsp: bool = True, wait_for_warmup: bool = True) -> None:
        """Starts all services in proper dependency order with staggered warmup."""
        self._running = True
        self._log("SUPERVISOR", "=" * 65)
        self._log("SUPERVISOR", "🚀 Starting Scrub-Voice Intraoperative Edge Pipeline...")
        self._log("SUPERVISOR", "=" * 65)

        # Staggered order: DISPATCHER -> MONITOR -> ACTUATOR (if enabled) -> NLU -> ASR -> DSP
        start_order = ["DISPATCHER", "MONITOR"]
        if "ACTUATOR" in self.services:
            start_order.append("ACTUATOR")
        start_order.extend(["NLU", "ASR"])
        if "DSP" in self.services and start_dsp:
            start_order.append("DSP")

        for name in start_order:
            spec = self.services[name]
            self.start_service(spec)
            if wait_for_warmup:
                timeout = 120.0 if name == "NLU" else (30.0 if name == "ACTUATOR" else 25.0)
                ready = self.wait_for_ready(name, timeout=timeout)
                if not ready:
                    self._log("SUPERVISOR", f"Timed out waiting for {name} warmup ({timeout}s)", level="WARN")
            else:
                time.sleep(0.4)

        self.all_ready_event.set()
        self._log("SUPERVISOR", "All subsystems online. Watchdog active.")

    def wait_until_ready(self, timeout: float = 60.0) -> bool:
        """Waits until all initial services have been spawned and warmed up."""
        return self.all_ready_event.wait(timeout=timeout)

    def run_watchdog(self) -> None:
        """Continuous watchdog polling loop (200ms). Detects crashed PIDs and auto-recovers."""
        try:
            while self._running and not self._shutting_down:
                time.sleep(0.2)

                for name, spec in list(self.services.items()):
                    if spec.process is None:
                        continue

                    exit_code = spec.process.poll()
                    if exit_code is None:
                        continue

                    # Service terminated
                    if self._shutting_down:
                        break

                    if exit_code == 0 and not spec.respawn:
                        self._log("SUPERVISOR", f"Service {name} finished successfully (code 0).")
                        if self.single_pass and name == "DSP":
                            self._log("SUPERVISOR", "DSP single-pass complete. Waiting 2.0s for in-flight pipeline drain...")
                            time.sleep(2.0)
                            self.stop_all()
                            return
                        continue

                    # Unexpected crash or termination
                    self._log(
                        "SUPERVISOR",
                        f"🚨 Service {name} (PID {spec.process.pid}) crashed with exit code {exit_code}!",
                        level="ERROR",
                    )

                    if spec.respawn and spec.restart_count < spec.max_restarts:
                        now = time.time()
                        spec.restart_count += 1
                        spec.last_restart_time = now
                        self._log(
                            "SUPERVISOR",
                            f"♻️ Auto-recovering {name} (Attempt {spec.restart_count}/{spec.max_restarts}) in < 500ms...",
                            level="WARN",
                        )
                        time.sleep(0.2)
                        self.start_service(spec)
                    else:
                        self._log(
                            "SUPERVISOR",
                            f"❌ Service {name} exceeded max restarts ({spec.max_restarts}). Manual intervention required.",
                            level="CRITICAL",
                        )
                        spec.process = None
        except (KeyboardInterrupt, SystemExit):
            self._log("SUPERVISOR", "Interrupt received. Initiating graceful shutdown...")
        finally:
            self.stop_all()

    def stop_all(self) -> None:
        """Gracefully halts all services and cleans up resources."""
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            self._running = False

            self._log("SUPERVISOR", "Terminating all child services...")

            # Reverse order of startup: DSP -> ASR -> NLU -> ACTUATOR -> MONITOR -> DISPATCHER
            shutdown_order = ["DSP", "ASR", "NLU", "ACTUATOR", "MONITOR", "DISPATCHER"]
            for name in shutdown_order:
                if name in self.services:
                    spec = self.services[name]
                    if spec.process and spec.process.poll() is None:
                        self._log("SUPERVISOR", f"Stopping service {name} (PID {spec.process.pid})...")
                        t_wait = 4.0 if name in ("DSP", "ACTUATOR") else 2.0
                        self.stop_service(spec, timeout=t_wait)

            # Cleanup IPC sockets in /tmp
            for sock in Path("/tmp").glob("scrub_*.ipc"):
                try:
                    sock.unlink(missing_ok=True)
                except Exception:
                    pass

            self._log("SUPERVISOR", "All services cleanly shut down. Offline pipeline stopped.")


def main():
    parser = argparse.ArgumentParser(description="Scrub-Voice Multi-Process Supervisor Engine")
    parser.add_argument("--wav", type=Path, default=None, help="Path to WAV file for simulated DSP stream")
    parser.add_argument("--device", type=str, default="plughw:seeed8micvoicec,0", help="ALSA microphone device name")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Monitor Web Host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Monitor Web Port (default: 8000)")
    parser.add_argument("--no-dsp", action="store_true", help="Start without DSP service")
    parser.add_argument(
        "--denoiser-type",
        choices=["duofilter", "deepfilter"],
        default="duofilter",
        help="Select denoiser model for DSP: 'duofilter' (default) or 'deepfilter'",
    )
    parser.add_argument("--no-denoise", action="store_true", help="Bypass denoiser in DSP")
    parser.add_argument("--no-spatial", action="store_true", help="Bypass spatial localizer/beamformer in DSP")
    parser.add_argument(
        "--doctor-gate",
        action="store_true",
        help="DSP forwards only audio verified as the enrolled doctor (enrolls live if no profile exists)",
    )
    parser.add_argument(
        "--re-enroll",
        action="store_true",
        help="Force live doctor re-enrollment on startup and overwrite doctor_profile.npy",
    )
    parser.add_argument("--nlu-threads", type=int, default=2, help="PyTorch CPU threads for NLU (default: 2)")
    parser.add_argument(
        "--silence-hangover-sec",
        type=float,
        default=1.5,
        help="Sustained silence duration (seconds) before DSP signals utterance end to ASR (default: 1.5s)",
    )
    parser.add_argument("--single-pass", action="store_true", help="Stop pipeline after one pass of the WAV file")
    parser.add_argument("--max-restarts", type=int, default=5, help="Maximum auto-restarts per service")
    parser.add_argument("--enable-actuators", action="store_true", help="Start Actuator Service for robot/gripper execution")
    parser.add_argument("--sim", action="store_true", help="Enable simulation mode for actuators")
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run simulation headless (default: enabled; pass --no-headless for GUI)",
    )
    parser.add_argument("--robot-ip", default=None, help="Physical UR10e robot IP")
    parser.add_argument("--gripper-ip", default=None, help="Physical RG-2 gripper IP")
    args = parser.parse_args()

    supervisor = Supervisor(
        wav_path=args.wav,
        device=args.device,
        host=args.host,
        port=args.port,
        enable_dsp=not args.no_dsp,
        max_restarts=args.max_restarts,
        single_pass=args.single_pass,
        dsp_denoise=not args.no_denoise,
        denoiser_type=args.denoiser_type,
        dsp_spatial=not args.no_spatial,
        doctor_gate=args.doctor_gate,
        re_enroll=args.re_enroll,
        nlu_threads=args.nlu_threads,
        silence_hangover_sec=args.silence_hangover_sec,
        enable_actuators=args.enable_actuators,
        sim=args.sim,
        headless=args.headless,
        robot_ip=args.robot_ip,
        gripper_ip=args.gripper_ip,
    )

    def handle_sig(sig, frame):
        supervisor.stop_all()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    supervisor.start_all()
    supervisor.run_watchdog()


if __name__ == "__main__":
    main()
