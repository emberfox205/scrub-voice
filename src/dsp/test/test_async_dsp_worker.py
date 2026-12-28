"""Unit and integration tests for the 2-thread async DSP architecture in src/dsp/run_dsp.py."""

import queue
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "src" / "dsp") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "dsp"))

from src.dsp.source.async_worker import AsyncOutputWorker, StagePacket, enqueue_bounded
from src.dsp.source.target_speaker_gate import TargetSpeakerGate


class FakeVerifier:
    """Deterministic speaker verifier: score equals mean amplitude of the concatenated audio."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.calls: int = 0

    def verify(self, audio: np.ndarray, doctor_embedding: np.ndarray):
        self.calls += 1
        score = float(np.mean(audio))
        return score >= self.threshold, score


def _chunk(value: float, n: int = 160) -> np.ndarray:
    return np.full(n, value, dtype=np.float32)


def _start_worker(gate=None, hangover_silence_chunks: int = 2, preroll_fn=None):
    pkt_queue: "queue.Queue" = queue.Queue(maxsize=10)
    sent_chunks: list[tuple[np.ndarray, float]] = []
    end_count = [0]
    denoised_count = [0]
    reset_count = [0]

    def send_chunk(audio: np.ndarray, ts: float) -> None:
        sent_chunks.append((audio.copy(), ts))

    def send_end() -> None:
        end_count[0] += 1

    def denoise(audio: np.ndarray, is_speech: bool) -> np.ndarray:
        denoised_count[0] += 1
        return audio

    def reset_denoiser() -> None:
        reset_count[0] += 1

    worker = AsyncOutputWorker(
        pkt_queue=pkt_queue,
        send_chunk_fn=send_chunk,
        send_end_fn=send_end,
        denoise_fn=denoise,
        reset_denoiser_fn=reset_denoiser,
        gate=gate,
        preroll_beamform_fn=preroll_fn,
        hangover_silence_chunks=hangover_silence_chunks,
    )
    worker.start()
    return worker, pkt_queue, sent_chunks, end_count, denoised_count, reset_count


def _stop_worker(worker: AsyncOutputWorker, pkt_queue: "queue.Queue") -> None:
    pkt_queue.put(None)
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert worker.exception is None


def test_enqueue_bounded_drops_oldest_when_full():
    q: "queue.Queue" = queue.Queue(maxsize=2)
    assert enqueue_bounded(q, StagePacket(kind="silence", chunk_index=1, capture_time=1.0)) is False
    assert enqueue_bounded(q, StagePacket(kind="silence", chunk_index=2, capture_time=2.0)) is False
    # Queue is full (maxsize=2); pushing #3 must drop #1 without blocking
    assert enqueue_bounded(q, StagePacket(kind="silence", chunk_index=3, capture_time=3.0)) is True
    assert q.qsize() == 2
    assert q.get_nowait().chunk_index == 2
    assert q.get_nowait().chunk_index == 3


def test_async_worker_fail_closed_gates_impostor_and_releases_doctor():
    verifier = FakeVerifier(threshold=0.5)
    gate = TargetSpeakerGate(
        verifier=verifier,
        doctor_embedding=np.ones(192, dtype=np.float32),
        max_tracks=4,
        verification_chunks=3,
        sliding_window_chunks=5,
        max_ecapa_per_frame=1,
    )
    worker, q, sent_chunks, end_count, denoised_count, _ = _start_worker(gate=gate)

    # 3 frames of simultaneous Impostor (180°, val=0.1) and Doctor (60°, val=0.9)
    for i in range(1, 4):
        q.put(
            StagePacket(
                kind="speech",
                chunk_index=i,
                capture_time=float(i),
                angles=[180.0, 60.0],
                streams=[_chunk(0.1), _chunk(0.9)],
            )
        )
    # 4th frame allows the deferred Doctor track to run ECAPA (max_ecapa_per_frame=1)
    q.put(
        StagePacket(
            kind="speech",
            chunk_index=4,
            capture_time=4.0,
            angles=[180.0, 60.0],
            streams=[_chunk(0.1), _chunk(0.9)],
        )
    )
    _stop_worker(worker, q)

    # Only the Doctor's 3-chunk verified window should be denoised and sent; zero impostor audio
    assert len(sent_chunks) == 3
    assert denoised_count[0] == 3
    for audio, _ in sent_chunks:
        assert np.allclose(audio, 0.9)
    # Clean shutdown closes the active utterance with END
    assert end_count[0] == 1


def test_async_worker_early_flushes_short_doctor_command_on_silence():
    verifier = FakeVerifier(threshold=0.5)
    gate = TargetSpeakerGate(
        verifier=verifier,
        doctor_embedding=np.ones(192, dtype=np.float32),
        max_tracks=4,
        verification_chunks=3,
        sliding_window_chunks=5,
    )
    worker, q, sent_chunks, _, denoised_count, _ = _start_worker(gate=gate)

    # Short 1-chunk (0.5 s) command followed immediately by VAD silence
    q.put(
        StagePacket(
            kind="speech",
            chunk_index=1,
            capture_time=1.0,
            angles=[45.0],
            streams=[_chunk(0.85)],
        )
    )
    q.put(StagePacket(kind="silence", chunk_index=2, capture_time=1.5))
    _stop_worker(worker, q)

    assert len(sent_chunks) == 1
    assert denoised_count[0] == 1
    assert np.allclose(sent_chunks[0][0], 0.85)


def test_async_worker_resets_latches_and_denoiser_on_utterance_end():
    verifier = FakeVerifier(threshold=0.5)
    gate = TargetSpeakerGate(
        verifier=verifier,
        doctor_embedding=np.ones(192, dtype=np.float32),
        max_tracks=4,
        verification_chunks=3,
        sliding_window_chunks=5,
    )
    worker, q, sent_chunks, end_count, _, reset_count = _start_worker(
        gate=gate, hangover_silence_chunks=2
    )

    # Verify Doctor (3 chunks)
    for i in range(1, 4):
        q.put(
            StagePacket(
                kind="speech",
                chunk_index=i,
                capture_time=float(i),
                angles=[90.0],
                streams=[_chunk(0.9)],
            )
        )
    # Hangover is 2 chunks -> 3 silent chunks must trigger END + fail-closed latch reset
    for i in range(4, 7):
        q.put(StagePacket(kind="silence", chunk_index=i, capture_time=float(i)))
    _stop_worker(worker, q)

    assert len(sent_chunks) == 3
    assert end_count[0] == 1
    assert reset_count[0] == 1
    assert gate.doctor_angle is None


def test_async_worker_deduplicates_wall_reflection_frames():
    verifier = FakeVerifier(threshold=0.5)
    gate = TargetSpeakerGate(
        verifier=verifier,
        doctor_embedding=np.ones(192, dtype=np.float32),
        max_tracks=4,
        verification_chunks=3,
        sliding_window_chunks=5,
        max_ecapa_per_frame=1,
    )
    worker, q, sent_chunks, _, _, _ = _start_worker(gate=gate)

    # Doctor at 60° and a wall reflection at 200° both sound like the Doctor for 4 frames
    for i in range(1, 5):
        q.put(
            StagePacket(
                kind="speech",
                chunk_index=i,
                capture_time=float(i),
                angles=[60.0, 200.0],
                streams=[_chunk(0.9), _chunk(0.8)],
            )
        )
    _stop_worker(worker, q)

    # 4 frames total -> at most 4 chunks emitted (no duplicate release from the reflection track)
    assert len(sent_chunks) == 4


def test_async_worker_prepends_preroll_on_onset():
    verifier = FakeVerifier(threshold=0.5)
    gate = TargetSpeakerGate(
        verifier=verifier,
        doctor_embedding=np.ones(192, dtype=np.float32),
        max_tracks=4,
        verification_chunks=3,
        sliding_window_chunks=5,
    )

    def fake_preroll_beamform(raw: np.ndarray, angle: float) -> np.ndarray:
        return _chunk(0.77)

    worker, q, sent_chunks, _, _, _ = _start_worker(gate=gate, preroll_fn=fake_preroll_beamform)

    raw_dummy = np.zeros((6, 160), dtype=np.float32)
    q.put(
        StagePacket(
            kind="speech",
            chunk_index=1,
            capture_time=1.0,
            angles=[30.0],
            streams=[_chunk(0.9)],
            preroll_raw=(raw_dummy, 0.5),
        )
    )
    for i in range(2, 4):
        q.put(
            StagePacket(
                kind="speech",
                chunk_index=i,
                capture_time=float(i),
                angles=[30.0],
                streams=[_chunk(0.9)],
            )
        )
    _stop_worker(worker, q)

    # 1 pre-roll chunk + 3 speech chunks = 4 chunks, with pre-roll first
    assert len(sent_chunks) == 4
    assert np.allclose(sent_chunks[0][0], 0.77)
    assert sent_chunks[0][1] == 0.5
    for audio, _ in sent_chunks[1:]:
        assert np.allclose(audio, 0.9)


def test_async_worker_ungated_direct_chunks_and_end():
    worker, q, sent_chunks, end_count, denoised_count, reset_count = _start_worker(gate=None)

    q.put(
        StagePacket(
            kind="direct_chunk",
            chunk_index=1,
            capture_time=1.0,
            mono_audio=_chunk(0.42),
            is_speech=True,
        )
    )
    q.put(StagePacket(kind="end", chunk_index=2, capture_time=1.5))
    _stop_worker(worker, q)

    assert len(sent_chunks) == 1
    assert np.allclose(sent_chunks[0][0], 0.42)
    assert denoised_count[0] == 1
    assert end_count[0] == 1
    assert reset_count[0] == 1
