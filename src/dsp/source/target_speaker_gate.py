"""Gate 4: target speaker (Lead Surgeon) tracking and ECAPA-TDNN verification.

Shared by the standalone TSE runner (`source/run_pipeline.py`) and the
supervisor DSP daemon (`run_dsp.py --doctor-gate`), so both use one
implementation of:

  * DOA track association: detected angles within `tolerance_deg` of a live
    track refresh it; unmatched tracks age out after `max_ttl_frames` chunks.
  * 1.5 s tumbling verification windows per track (`verification_chunks`).
  * ECAPA staggering: at most `max_ecapa_per_frame` verifications per chunk.
    Two back-to-back ECAPA runs plus 3-source SRP-CLEAN push a Pi 4 frame past
    the 500 ms ALSA budget (see DSP_GUIDE.md, ECAPA limitations).
  * A per-track doctor latch: once a track verifies as the doctor it stays
    the doctor until it ages out, so a streaming consumer can forward its
    audio chunk by chunk instead of waiting 1.5 s per decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np

if TYPE_CHECKING:  # keep onnxruntime out of the import path for unit tests
    from .speaker_verifier import SpeakerVerifier


@dataclass
class _Track:
    ttl: int
    buffer: List[np.ndarray] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)  # push() frame id of each buffered chunk
    is_doctor: bool = False
    last_score: Optional[float] = None


@dataclass
class Verification:
    """Result of one ECAPA check on a track's 1.5 s window."""

    angle: float
    is_doctor: bool
    score: float
    audio: List[np.ndarray]  # the chunks that were verified, oldest first
    frames: List[int]  # push() frame id of each chunk in `audio`
    newly_latched: bool = False  # doctor now, but the track was not latched before this check


class TargetSpeakerGate:
    def __init__(
        self,
        verifier: "SpeakerVerifier",
        doctor_embedding: np.ndarray,
        max_tracks: int = 3,
        max_ttl_frames: int = 4,
        tolerance_deg: float = 15.0,
        verification_chunks: int = 3,
        max_ecapa_per_frame: int = 1,
    ):
        self.verifier = verifier
        self.doctor_embedding = doctor_embedding
        self.max_tracks = max_tracks
        self.max_ttl_frames = max_ttl_frames
        self.tolerance_deg = tolerance_deg
        self.verification_chunks = verification_chunks
        self.max_ecapa_per_frame = max_ecapa_per_frame
        self._tracks: Dict[float, _Track] = {}
        self.frame = 0  # id of the most recent push(); every track's chunk from one push shares it

    # ------------------------------------------------------------------ tracks
    @property
    def track_angles(self) -> List[float]:
        return list(self._tracks.keys())

    def is_doctor(self, angle: float) -> bool:
        track = self._tracks.get(angle)
        return bool(track and track.is_doctor)

    @property
    def doctor_angle(self) -> Optional[float]:
        """Angle of the latched doctor track with the best last score, if any."""
        doctors = [(t.last_score or 0.0, a) for a, t in self._tracks.items() if t.is_doctor]
        return max(doctors)[1] if doctors else None

    @staticmethod
    def _circ_dist(a: float, b: float) -> float:
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)

    def _age_unmatched(self, matched: set) -> None:
        for angle in list(self._tracks):
            if angle in matched:
                continue
            self._tracks[angle].ttl -= 1
            if self._tracks[angle].ttl <= 0:
                del self._tracks[angle]

    def decay(self) -> None:
        """Call on a non-speech chunk: every track loses one frame of TTL."""
        self._age_unmatched(set())

    def update(self, detected_angles: List[float]) -> List[float]:
        """Associate this chunk's DOA estimates with tracks; return live track angles."""
        matched = set()
        for ang in detected_angles:
            hit = next(
                (t for t in self._tracks if self._circ_dist(ang, t) <= self.tolerance_deg),
                None,
            )
            if hit is not None:
                self._tracks[hit].ttl = self.max_ttl_frames
                matched.add(hit)
            elif len(self._tracks) < self.max_tracks:
                self._tracks[ang] = _Track(ttl=self.max_ttl_frames)
                matched.add(ang)
        self._age_unmatched(matched)
        return self.track_angles

    # ------------------------------------------------------------ verification
    def push(self, angles: List[float], streams: List[np.ndarray]) -> List[Verification]:
        """Buffer one beamformed chunk per track and run due ECAPA checks.

        `angles` must be the list returned by `update()` for this chunk, and
        `streams` the beamformer output steered at them, in the same order.
        """
        self.frame += 1
        results: List[Verification] = []
        for angle, stream in zip(angles, streams):
            track = self._tracks.get(angle)
            if track is None:
                continue
            track.buffer.append(np.asarray(stream, dtype=np.float32).copy())
            track.frames.append(self.frame)
            if (
                len(track.buffer) >= self.verification_chunks
                and len(results) < self.max_ecapa_per_frame
            ):
                window = track.buffer[-self.verification_chunks:]
                window_frames = track.frames[-self.verification_chunks:]
                is_doc, score = self.verifier.verify(np.concatenate(window), self.doctor_embedding)
                newly = bool(is_doc) and not track.is_doctor
                track.is_doctor = bool(is_doc)
                track.last_score = float(score)
                track.buffer = []
                track.frames = []
                results.append(
                    Verification(angle, bool(is_doc), float(score), window, window_frames, newly)
                )
            elif len(track.buffer) > self.verification_chunks:
                # Deferred by the ECAPA cap: keep only the newest full window.
                track.buffer = track.buffer[-self.verification_chunks:]
                track.frames = track.frames[-self.verification_chunks:]
        return results

    def reset(self) -> None:
        self._tracks.clear()
        self.frame = 0
