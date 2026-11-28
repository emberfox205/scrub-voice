"""
State representation for the Scrub-Voice Monitor subsystem.
Maintains DICOM viewport state, surgical EMR milestones, emergency interlock status,
and robot telemetry placeholders.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RobotTelemetry:
    """Robot arm and gripper telemetry state (standby placeholders for edge display)."""
    status: str = "STANDBY / OFFLINE"
    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0
    rx_deg: float = 0.0
    ry_deg: float = 0.0
    rz_deg: float = 0.0
    gripper_status: str = "STANDBY / OFFLINE"
    gripper_force_n: float = 0.0
    gripper_width_mm: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_SCAN_METADATA: Dict[str, Dict[str, Any]] = {
    "ct": {"total_slices": 16, "name": "Computed Tomography (Axial Brain)", "planar": False},
    "mri": {"total_slices": 16, "name": "Magnetic Resonance Imaging (Brain T1 Axial)", "planar": False},
    "xray": {"total_slices": 1, "name": "Planar Radiograph (Chest PA)", "planar": True},
}

VALID_SCAN_TYPES = frozenset(DEFAULT_SCAN_METADATA.keys())
VALID_TOOLS = frozenset({"scalpel", "scissors", "forceps", "tweezers"})
MIN_ZOOM = 1.0
MAX_ZOOM = 10.0
DEFAULT_ZOOM_FACTOR = 2.0
MAX_MILESTONES = 50


@dataclass
class MonitorState:
    """Canonical intraoperative state cache for the monitor UI."""
    active_scan: Optional[str] = None  # "ct", "mri", "xray" or None
    current_slice: int = 1
    total_slices: int = 16
    zoom_factor: float = 1.0  # Clamped between 1.0 and 10.0
    held_tool: Optional[str] = None  # "scalpel", "forceps", "scissors", "tweezers" or None
    recent_milestones: List[Dict[str, Any]] = field(default_factory=list)
    emergency_active: bool = False
    last_command: Optional[Dict[str, Any]] = None
    last_updated: float = field(default_factory=time.time)
    telemetry: RobotTelemetry = field(default_factory=RobotTelemetry)
    # Thread-safe reentrant lock to protect concurrent reads/writes across ZMQ and ASGI threads
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    @property
    def lock(self) -> threading.RLock:
        """Exposes reentrant lock for thread-safe external compound transactions."""
        return self._lock

    def to_dict(self) -> Dict[str, Any]:
        """Serializes state to a plain dictionary for JSON transmission in a thread-safe manner."""
        with self._lock:
            zoom = 1.0 if self.zoom_factor is None else float(self.zoom_factor)
            return {
                "active_scan": self.active_scan,
                "current_slice": self.current_slice,
                "total_slices": self.total_slices,
                "zoom_factor": round(zoom, 2),
                "held_tool": self.held_tool,
                "recent_milestones": list(self.recent_milestones) if self.recent_milestones else [],
                "emergency_active": bool(self.emergency_active),
                "last_command": copy.deepcopy(self.last_command) if self.last_command else None,
                "last_updated": float(self.last_updated) if self.last_updated is not None else time.time(),
                "telemetry": self.telemetry.to_dict() if self.telemetry else RobotTelemetry().to_dict(),
            }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MonitorState:
        """Hydrates a MonitorState instance from a dictionary."""
        if not isinstance(data, dict):
            return cls()

        telemetry_raw = data.get("telemetry") or {}
        if not isinstance(telemetry_raw, dict):
            telemetry_raw = {}

        def _safe_float(val: Any, default: float) -> float:
            if val is None:
                return default
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        def _safe_int(val: Any, default: int) -> int:
            if val is None:
                return default
            try:
                return int(val)
            except (ValueError, TypeError):
                return default

        telemetry = RobotTelemetry(
            status=str(telemetry_raw.get("status") or "STANDBY / OFFLINE"),
            x_mm=_safe_float(telemetry_raw.get("x_mm"), 0.0),
            y_mm=_safe_float(telemetry_raw.get("y_mm"), 0.0),
            z_mm=_safe_float(telemetry_raw.get("z_mm"), 0.0),
            rx_deg=_safe_float(telemetry_raw.get("rx_deg"), 0.0),
            ry_deg=_safe_float(telemetry_raw.get("ry_deg"), 0.0),
            rz_deg=_safe_float(telemetry_raw.get("rz_deg"), 0.0),
            gripper_status=str(telemetry_raw.get("gripper_status") or "STANDBY / OFFLINE"),
            gripper_force_n=_safe_float(telemetry_raw.get("gripper_force_n"), 0.0),
            gripper_width_mm=_safe_float(telemetry_raw.get("gripper_width_mm"), 0.0),
        )

        raw_milestones = data.get("recent_milestones")
        milestones = list(raw_milestones) if isinstance(raw_milestones, list) else []

        return cls(
            active_scan=data.get("active_scan"),
            current_slice=_safe_int(data.get("current_slice"), 1),
            total_slices=_safe_int(data.get("total_slices"), 16),
            zoom_factor=_safe_float(data.get("zoom_factor"), 1.0),
            held_tool=data.get("held_tool"),
            recent_milestones=milestones,
            emergency_active=bool(data.get("emergency_active", False)),
            last_command=data.get("last_command") if isinstance(data.get("last_command"), dict) else None,
            last_updated=_safe_float(data.get("last_updated"), time.time()),
            telemetry=telemetry,
        )

    def reset_scan(self) -> None:
        """Resets viewport back to empty default state in a thread-safe manner."""
        with self._lock:
            self.active_scan = None
            self.current_slice = 1
            self.total_slices = 16
            self.zoom_factor = 1.0

    def open_scan(self, scan_type: str) -> bool:
        """Activates a diagnostic scan modality and resets slice/zoom viewport state."""
        norm = str(scan_type).strip().lower()
        if norm not in VALID_SCAN_TYPES:
            return False
        with self._lock:
            self.active_scan = norm
            self.current_slice = 1
            self.zoom_factor = 1.0
            meta = DEFAULT_SCAN_METADATA.get(norm, {})
            self.total_slices = int(meta.get("total_slices", 16))
        return True

    def close_scan(self, target_scan: Optional[str] = None) -> bool:
        """Closes the active scan if target_scan matches or is omitted."""
        with self._lock:
            if not target_scan or str(target_scan).strip().lower() == self.active_scan:
                self.reset_scan()
                return True
            return False

    def zoom(self, direction: str = "IN", factor: float = DEFAULT_ZOOM_FACTOR) -> float:
        """Applies magnification or reduction clamped to [MIN_ZOOM, MAX_ZOOM]."""
        eff_factor = float(factor) if factor and factor > 0 else DEFAULT_ZOOM_FACTOR
        with self._lock:
            if str(direction).upper() == "OUT":
                new_zoom = self.zoom_factor / eff_factor
            else:
                new_zoom = self.zoom_factor * eff_factor
            self.zoom_factor = round(max(MIN_ZOOM, min(MAX_ZOOM, new_zoom)), 2)
            return self.zoom_factor

    def navigate_slice(
        self,
        slice_index: Optional[int] = None,
        direction: Optional[str] = None,
        step_count: int = 1,
    ) -> int:
        """Moves the active cross-sectional slice directly or relatively, bounded to [1, total_slices]."""
        with self._lock:
            max_slices = max(1, int(self.total_slices))
            if self.active_scan == "xray" or max_slices <= 1:
                self.current_slice = 1
                return 1

            if slice_index is not None:
                self.current_slice = max(1, min(max_slices, int(slice_index)))
            elif direction is not None:
                step = max(1, int(step_count))
                if str(direction).upper() == "PREVIOUS":
                    self.current_slice = max(1, self.current_slice - step)
                else:
                    self.current_slice = min(max_slices, self.current_slice + step)
            return self.current_slice

    def record_milestone(
        self,
        event_name: str,
        comment: str = "",
        command_id: str = "cmd_manual",
        timestamp: Optional[float] = None,
    ) -> bool:
        """Appends a surgical milestone record, enforcing FIFO MAX_MILESTONES cap."""
        clean_name = str(event_name).strip()
        if not clean_name:
            return False
        record = {
            "event_name": clean_name,
            "comment": str(comment).strip(),
            "timestamp": float(timestamp if timestamp is not None else time.time()),
            "command_id": str(command_id),
        }
        with self._lock:
            self.recent_milestones.append(record)
            if len(self.recent_milestones) > MAX_MILESTONES:
                self.recent_milestones.pop(0)
        return True

    def set_emergency(self, active: bool) -> None:
        """Sets or clears the software emergency interlock flag."""
        with self._lock:
            self.emergency_active = bool(active)

    def set_held_tool(self, tool: Optional[str]) -> bool:
        """Updates or clears held_tool, validating against canonical tool identifiers."""
        with self._lock:
            if tool is None:
                self.held_tool = None
                return True
            norm = str(tool).strip().lower()
            if norm not in VALID_TOOLS:
                return False
            self.held_tool = norm
            return True
