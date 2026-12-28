"""Thread 2 async fail-closed biometric & output worker for the decoupled DSP pipeline.

Decouples variable-latency ECAPA-TDNN speaker verification, neural denoising (DuoFilter),
and ZeroMQ output from Thread 1's real-time ALSA/spatial capture loop via a bounded FIFO
queue (`queue.Queue(maxsize=10)`).
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .target_speaker_gate import TargetSpeakerGate

logger = logging.getLogger("dsp")


@dataclass
class StagePacket:
    """Immutable functional handoff packet from Thread 1 (Spatial) to Thread 2 (Biometric + Output)."""

    kind: str  # "speech", "silence", "direct_chunk", "end", "flush_eof"
    chunk_index: int
    capture_time: float
    angles: list[float] = field(default_factory=list)
    streams: list[np.ndarray] = field(default_factory=list)
    preroll_raw: Optional[tuple[np.ndarray, float]] = None
    mono_audio: Optional[np.ndarray] = None
    is_speech: bool = True


def enqueue_bounded(
    pkt_queue: "queue.Queue[Optional[StagePacket]]",
    packet: StagePacket,
) -> bool:
    """Push a packet into the bounded FIFO queue without ever blocking Thread 1.

    If the queue is full, drops the oldest queued packet to preserve real-time ALSA
    capture cadence and returns True (indicating a drop occurred).
    """
    dropped = False
    try:
        pkt_queue.put_nowait(packet)
    except queue.Full:
        try:
            pkt_queue.get_nowait()
            dropped = True
        except queue.Empty:
            pass
        try:
            pkt_queue.put_nowait(packet)
        except queue.Full:
            dropped = True
    return dropped


class AsyncOutputWorker(threading.Thread):
    """Thread 2: Consumes StagePackets, runs fail-closed ECAPA gating, DuoFilter, and ZeroMQ PUSH.

    Exclusively owns `gate`, `preroll_beamform_fn`, `denoise_fn`, and `send_chunk_fn`/`send_end_fn`
    so there is zero shared mutable DSP or ZeroMQ state with Thread 1.
    """

    def __init__(
        self,
        pkt_queue: "queue.Queue[Optional[StagePacket]]",
        send_chunk_fn: Callable[[np.ndarray, float], None],
        send_end_fn: Callable[[], None],
        denoise_fn: Callable[[np.ndarray, bool], np.ndarray],
        reset_denoiser_fn: Callable[[], None],
        gate: Optional[TargetSpeakerGate] = None,
        preroll_beamform_fn: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
        hangover_silence_chunks: int = 3,
    ) -> None:
        super().__init__(name="dsp-async-worker", daemon=True)
        self.pkt_queue = pkt_queue
        self.send_chunk_fn = send_chunk_fn
        self.send_end_fn = send_end_fn
        self.denoise_fn = denoise_fn
        self.reset_denoiser_fn = reset_denoiser_fn
        self.gate = gate
        self.preroll_beamform_fn = preroll_beamform_fn
        self.hangover_silence_chunks = max(1, hangover_silence_chunks)

        self.in_speech: bool = False
        self.silence_chunks: int = 0
        self.last_sent_frame: int = 0
        self.last_doctor_angle: Optional[float] = None
        self.preroll_raw: Optional[tuple[np.ndarray, float]] = None
        self.preroll_frame: Optional[int] = None
        self.exception: Optional[BaseException] = None

    def _consume_preroll(self, sent_frames: list[int], angle: float) -> list[tuple[np.ndarray, float]]:
        """Return [(beamformed_preroll, capture_time)] if `sent_frames` begins at the onset frame."""
        if (
            self.preroll_raw is None
            or self.preroll_frame is None
            or not sent_frames
            or self.preroll_beamform_fn is None
        ):
            return []
        out: list[tuple[np.ndarray, float]] = []
        if sent_frames[0] == self.preroll_frame:
            raw_chunk, raw_ts = self.preroll_raw
            out.append((self.preroll_beamform_fn(raw_chunk, angle), raw_ts))
        if sent_frames[-1] >= self.preroll_frame:
            self.preroll_raw = None
            self.preroll_frame = None
        return out

    def _emit_chunks(self, items: list[tuple[np.ndarray, bool, float]]) -> int:
        """Run neural denoiser and ZeroMQ PUSH on each verified chunk."""
        for mono_audio, is_speech, capture_time in items:
            clean_chunk = self.denoise_fn(mono_audio, is_speech)
            self.send_chunk_fn(clean_chunk, capture_time)
        return len(items)

    def _maybe_reset_denoiser_for_angle(self, angle: float) -> None:
        if self.gate is None:
            return
        if (
            self.last_doctor_angle is not None
            and self.gate.circ_dist(angle, self.last_doctor_angle) > self.gate.tolerance_deg
        ):
            self.reset_denoiser_fn()
        self.last_doctor_angle = angle

    def _end_utterance_now(self) -> None:
        """Emit END marker, reset stateful denoiser, and enforce fail-closed gate reset."""
        self.send_end_fn()
        self.reset_denoiser_fn()
        if self.gate is not None:
            self.gate.reset_latches()
        self.in_speech = False
        self.silence_chunks = 0
        self.last_doctor_angle = None

    def _end_utterance_if_due(self) -> bool:
        if not self.in_speech:
            return False
        self.silence_chunks += 1
        if self.silence_chunks > self.hangover_silence_chunks:
            self._end_utterance_now()
            return True
        return False

    def _handle_gated_speech(self, pkt: StagePacket) -> None:
        assert self.gate is not None
        if pkt.preroll_raw is not None:
            self.preroll_raw = pkt.preroll_raw
            self.preroll_frame = None

        matched_angles, matched_streams, results = self.gate.process(pkt.angles, pkt.streams)
        if not matched_angles:
            if self.preroll_frame is None:
                self.preroll_raw = None
            if self._end_utterance_if_due():
                logger.info(f"Chunk #{pkt.chunk_index:04d} | Utterance END (fail-closed reset)")
            return

        if self.preroll_raw is not None and self.preroll_frame is None:
            self.preroll_frame = self.gate.frame

        out_items: list[tuple[np.ndarray, bool, float]] = []
        newly = [r for r in results if r.newly_latched]
        if newly:
            best = max(newly, key=lambda r: r.score)
            sent = [(f, a) for f, a in zip(best.frames, best.audio) if f > self.last_sent_frame]
            if sent:
                self._maybe_reset_denoiser_for_angle(best.angle)
                pre_items = self._consume_preroll([f for f, _ in sent], best.angle)
                out_items.extend((arr, True, ts) for arr, ts in pre_items)
                out_items.extend((arr, True, pkt.capture_time) for _, arr in sent)
            self.last_sent_frame = max(self.last_sent_frame, best.frames[-1])
            logger.info(
                f"Chunk #{pkt.chunk_index:04d} | DOCTOR {best.angle:.0f}° verified "
                f"(score={best.score:.2f}, chunks={len(out_items)})"
            )
        else:
            doc = self.gate.doctor_angle
            if doc is not None and doc in matched_angles and self.gate.frame > self.last_sent_frame:
                self._maybe_reset_denoiser_for_angle(doc)
                self.last_sent_frame = self.gate.frame
                pre_items = self._consume_preroll([self.gate.frame], doc)
                out_items.extend((arr, True, ts) for arr, ts in pre_items)
                out_items.append((matched_streams[matched_angles.index(doc)], True, pkt.capture_time))

        if out_items:
            self.in_speech = True
            self.silence_chunks = 0
            self._emit_chunks(out_items)
        elif self._end_utterance_if_due():
            logger.info(f"Chunk #{pkt.chunk_index:04d} | Utterance END (fail-closed reset)")

    def _handle_gated_silence(self, pkt: StagePacket) -> None:
        assert self.gate is not None
        # Early flush for short unverified commands (0.5-1.0s) on speech -> silence transition
        flushed = self.gate.flush_pending(min_chunks=1)
        pushed = 0
        newly = [r for r in flushed if r.newly_latched]
        if newly:
            best = max(newly, key=lambda r: r.score)
            sent = [(f, a) for f, a in zip(best.frames, best.audio) if f > self.last_sent_frame]
            if sent:
                self._maybe_reset_denoiser_for_angle(best.angle)
                pre_items = self._consume_preroll([f for f, _ in sent], best.angle)
                out_items: list[tuple[np.ndarray, bool, float]] = [
                    (arr, True, ts) for arr, ts in pre_items
                ]
                out_items.extend((arr, True, pkt.capture_time) for _, arr in sent)
                self.in_speech = True
                self.silence_chunks = 0
                pushed = self._emit_chunks(out_items)
                logger.info(
                    f"Chunk #{pkt.chunk_index:04d} | DOCTOR {best.angle:.0f}° early-flushed "
                    f"(score={best.score:.2f}, chunks={pushed})"
                )
            self.last_sent_frame = max(self.last_sent_frame, best.frames[-1])

        self.gate.decay()

        if pkt.preroll_raw is not None and not self.in_speech:
            self.preroll_raw = pkt.preroll_raw
            self.preroll_frame = None

        if pushed == 0 and self._end_utterance_if_due():
            logger.info(f"Chunk #{pkt.chunk_index:04d} | Utterance END (fail-closed reset)")

    def _handle_flush_eof(self, pkt: StagePacket) -> None:
        if self.gate is not None:
            flushed = self.gate.flush_pending(min_chunks=1)
            newly = [r for r in flushed if r.newly_latched]
            if newly:
                best = max(newly, key=lambda r: r.score)
                sent = [(f, a) for f, a in zip(best.frames, best.audio) if f > self.last_sent_frame]
                if sent:
                    self._maybe_reset_denoiser_for_angle(best.angle)
                    pre_items = self._consume_preroll([f for f, _ in sent], best.angle)
                    out_items: list[tuple[np.ndarray, bool, float]] = [
                        (arr, True, ts) for arr, ts in pre_items
                    ]
                    out_items.extend((arr, True, pkt.capture_time) for _, arr in sent)
                    self.in_speech = True
                    self._emit_chunks(out_items)
                self.last_sent_frame = max(self.last_sent_frame, best.frames[-1])
        if self.in_speech:
            self._end_utterance_now()

    def run(self) -> None:
        try:
            while True:
                pkt = self.pkt_queue.get()
                if pkt is None:
                    self.pkt_queue.task_done()
                    break

                if pkt.kind == "speech" and self.gate is not None:
                    self._handle_gated_speech(pkt)
                elif pkt.kind == "silence" and self.gate is not None:
                    self._handle_gated_silence(pkt)
                elif pkt.kind == "direct_chunk" and pkt.mono_audio is not None:
                    self.in_speech = True
                    self._emit_chunks([(pkt.mono_audio, pkt.is_speech, pkt.capture_time)])
                elif pkt.kind == "end":
                    self._end_utterance_now()
                elif pkt.kind == "flush_eof":
                    self._handle_flush_eof(pkt)

                self.pkt_queue.task_done()
        except BaseException as exc:
            self.exception = exc
            logger.exception("AsyncOutputWorker crashed")
        finally:
            if self.in_speech:
                try:
                    self.send_end_fn()
                except Exception:
                    pass
                self.in_speech = False
