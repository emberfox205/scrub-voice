"""Gate 4: Track speakers by DOA and gate audio on ECAPA-TDNN doctor verification.

Shared state machine for Stage 2 of the decoupled async DSP pipeline (`run_dsp.py` +
`async_worker.py`). Maintains up to `max_tracks` (default 4) active azimuth tracks with
TTL decay, fail-closed initial verification (`verification_chunks` = 1.5 s), rolling
sliding-window re-verification (`sliding_window_chunks` = 2.5 s) for latched Doctor
tracks, early flush (`flush_pending()`) on VAD silence for short commands, and
fail-closed utterance-end latch resets (`reset_latches()`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Deque, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .speaker_verifier import SpeakerVerifier


@dataclass
class _Track:
    ttl: int
    buffer: List[np.ndarray] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)  # process() frame id of each buffered chunk
    history: Deque[np.ndarray] = field(default_factory=deque)  # rolling 2.0-2.5s history for re-verification
    is_doctor: bool = False
    last_score: Optional[float] = None


@dataclass
class Verification:
    """Result of one ECAPA-TDNN check on a track."""

    angle: float
    is_doctor: bool
    score: float
    audio: List[np.ndarray]  # pending chunks that were verified, oldest first
    frames: List[int]  # process() frame id of each chunk in `audio`
    newly_latched: bool = False  # doctor now, and not latched before this check


class TargetSpeakerGate:
    def __init__(
        self,
        verifier: "SpeakerVerifier",
        doctor_embedding: np.ndarray,
        max_tracks: int = 4,
        max_ttl_frames: int = 4,
        tolerance_deg: float = 15.0,
        verification_chunks: int = 3,
        sliding_window_chunks: int = 5,
        max_ecapa_per_frame: int = 1,
    ):
        self.verifier = verifier
        self.doctor_embedding = doctor_embedding
        self.max_tracks = max_tracks
        self.max_ttl_frames = max_ttl_frames
        self.tolerance_deg = tolerance_deg
        self.verification_chunks = verification_chunks
        self.sliding_window_chunks = max(verification_chunks, sliding_window_chunks)
        self.max_ecapa_per_frame = max_ecapa_per_frame
        self._tracks: Dict[float, _Track] = {}
        self.frame = 0  # id of the most recent process() call; all streams in one chunk share it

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
    def circ_dist(a: float, b: float) -> float:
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

    def _match_or_create_track(self, ang: float, exclude: set) -> Optional[float]:
        """Match `ang` to the nearest unclaimed track within tolerance, or create one if under capacity."""
        hit = min(
            (
                t for t in self._tracks
                if t not in exclude and self.circ_dist(ang, t) <= self.tolerance_deg
            ),
            key=lambda t: self.circ_dist(ang, t),
            default=None,
        )
        if hit is not None:
            self._tracks[hit].ttl = self.max_ttl_frames
            return hit
        if len(self._tracks) < self.max_tracks:
            self._tracks[ang] = _Track(
                ttl=self.max_ttl_frames,
                history=deque(maxlen=self.sliding_window_chunks),
            )
            return ang
        return None

    # ------------------------------------------------------------ verification
    def _verify_track(self, angle: float, track: _Track, use_sliding_history: bool) -> Verification:
        """Run ECAPA verification on a track and update its latch and buffers."""
        window = track.buffer[-self.verification_chunks:]
        window_frames = track.frames[-self.verification_chunks:]
        if use_sliding_history and track.is_doctor and len(track.history) > len(window):
            verify_audio = np.concatenate(list(track.history))
        else:
            verify_audio = np.concatenate(window)

        is_doc, score = self.verifier.verify(verify_audio, self.doctor_embedding)
        newly = bool(is_doc) and not track.is_doctor
        track.is_doctor = bool(is_doc)
        track.last_score = float(score)
        if not is_doc:
            track.history.clear()
        track.buffer = []
        track.frames = []
        return Verification(angle, bool(is_doc), float(score), window, window_frames, newly)

    def process(
        self,
        detected_angles: List[float],
        streams: List[np.ndarray],
    ) -> Tuple[List[float], List[np.ndarray], List[Verification]]:
        """Associate Stage 1 DOAs/streams to tracks, buffer audio, and run due ECAPA checks.

        Returns `(matched_angles, matched_streams, verifications)` aligned 1-to-1 with
        the canonical track angles active in this frame.
        """
        matched: set = set()
        matched_angles: List[float] = []
        matched_streams: List[np.ndarray] = []
        for ang, stream in zip(detected_angles, streams):
            track_ang = self._match_or_create_track(ang, exclude=matched)
            if track_ang is not None:
                matched.add(track_ang)
                matched_angles.append(track_ang)
                matched_streams.append(stream)
        self._age_unmatched(matched)

        if not matched_angles:
            return [], [], []

        self.frame += 1
        results: List[Verification] = []
        for angle, stream in zip(matched_angles, matched_streams):
            track = self._tracks[angle]
            chunk_copy = np.asarray(stream, dtype=np.float32).copy()
            track.buffer.append(chunk_copy)
            track.frames.append(self.frame)
            track.history.append(chunk_copy)
            if (
                len(track.buffer) >= self.verification_chunks
                and len(results) < self.max_ecapa_per_frame
            ):
                results.append(self._verify_track(angle, track, use_sliding_history=track.is_doctor))
            elif len(track.buffer) > self.verification_chunks:
                # Deferred by the ECAPA cap: keep only the newest full window.
                track.buffer = track.buffer[-self.verification_chunks:]
                track.frames = track.frames[-self.verification_chunks:]
        return matched_angles, matched_streams, results

    def flush_pending(self, min_chunks: int = 1) -> List[Verification]:
        """Early-flush unverified short-utterance buffers on speech -> silence transition."""
        results: List[Verification] = []
        for angle, track in list(self._tracks.items()):
            if track.is_doctor or len(track.buffer) < min_chunks:
                continue
            if len(results) >= self.max_ecapa_per_frame:
                break
            results.append(self._verify_track(angle, track, use_sliding_history=False))
        return results

    def reset_latches(self) -> None:
        """Fail-closed reset on utterance end: require fresh verification for the next command."""
        for track in self._tracks.values():
            track.is_doctor = False
            track.history.clear()
            track.buffer.clear()
            track.frames.clear()

    def reset(self) -> None:
        self._tracks.clear()
        self.frame = 0
