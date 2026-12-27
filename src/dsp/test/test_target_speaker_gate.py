"""Unit tests for TargetSpeakerGate (tracking, fail-closed gating, sliding window, early flush)."""

from pathlib import Path
import sys

import numpy as np

DSP_DIR = Path(__file__).resolve().parents[1]
if str(DSP_DIR) not in sys.path:
    sys.path.insert(0, str(DSP_DIR))

from source.target_speaker_gate import TargetSpeakerGate


class FakeVerifier:
    """Scores a concatenated window by its mean sample value so tests can control pass/fail."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.calls = 0
        self.last_audio_len = 0

    def verify(self, audio: np.ndarray, doctor_embedding: np.ndarray):
        self.calls += 1
        self.last_audio_len = len(audio)
        score = float(np.mean(audio))
        return score >= self.threshold, score


def make_gate(**kwargs):
    verifier = FakeVerifier(threshold=kwargs.pop("threshold", 0.5))
    emb = np.ones(192, dtype=np.float32)
    return TargetSpeakerGate(verifier=verifier, doctor_embedding=emb, **kwargs), verifier


def chunk(value: float, n: int = 160) -> np.ndarray:
    return np.full(n, value, dtype=np.float32)


def test_angles_within_tolerance_share_a_track_across_wraparound():
    gate, _ = make_gate(tolerance_deg=15.0)
    angles1, _, _ = gate.process([355.0], [chunk(0.5)])
    angles2, _, _ = gate.process([5.0], [chunk(0.5)])  # 10° apart across 0°
    assert angles1 == [355.0]
    assert angles2 == [355.0]


def test_track_count_is_capped():
    gate, _ = make_gate(max_tracks=2)
    angles, streams, _ = gate.process(
        [0.0, 90.0, 180.0],
        [chunk(0.1), chunk(0.2), chunk(0.3)],
    )
    assert angles == [0.0, 90.0]
    assert len(streams) == 2


def test_unmatched_track_expires_after_ttl():
    gate, _ = make_gate(max_ttl_frames=2)
    gate.process([0.0], [chunk(0.5)])
    gate.decay()
    assert gate.track_angles == [0.0]
    gate.decay()
    assert gate.track_angles == []


def test_verifies_after_window_and_latches_doctor():
    gate, verifier = make_gate(verification_chunks=3)
    for i in range(3):
        _, _, results = gate.process([40.0], [chunk(0.9)])
        if i < 2:
            assert results == []
            assert not gate.is_doctor(40.0)
        else:
            assert len(results) == 1
            assert results[0].is_doctor and results[0].newly_latched and results[0].angle == 40.0
            assert len(results[0].audio) == 3
            assert gate.doctor_angle == 40.0
    assert verifier.calls == 1


def test_non_doctor_is_not_latched():
    gate, _ = make_gate(verification_chunks=2, sliding_window_chunks=2)
    for _ in range(2):
        _, _, results = gate.process([200.0], [chunk(0.1)])
    assert len(results) == 1 and not results[0].is_doctor
    assert gate.doctor_angle is None


def test_at_most_one_ecapa_per_frame_and_deferred_track_runs_next_frame():
    gate, verifier = make_gate(verification_chunks=2, sliding_window_chunks=2, max_ecapa_per_frame=1)
    for _ in range(2):
        _, _, results = gate.process([10.0, 180.0], [chunk(0.1), chunk(0.9)])
    assert len(results) == 1 and results[0].angle == 10.0 and not results[0].is_doctor
    assert verifier.calls == 1

    _, _, results = gate.process([10.0, 180.0], [chunk(0.1), chunk(0.9)])
    assert len(results) == 1 and results[0].angle == 180.0 and results[0].is_doctor
    assert verifier.calls == 2


def test_doctor_latch_clears_when_track_expires():
    gate, _ = make_gate(verification_chunks=1, sliding_window_chunks=1, max_ttl_frames=2)
    gate.process([90.0], [chunk(1.0)])
    assert gate.doctor_angle == 90.0
    gate.decay()
    assert gate.doctor_angle == 90.0
    gate.decay()
    assert gate.doctor_angle is None


def test_reverification_of_latched_track_is_not_newly_latched():
    gate, _ = make_gate(verification_chunks=2, sliding_window_chunks=2)
    for _ in range(2):
        _, _, results = gate.process([30.0], [chunk(1.0)])
    assert results[0].is_doctor and results[0].newly_latched
    for _ in range(2):
        _, _, results = gate.process([30.0], [chunk(1.0)])
    assert results[0].is_doctor and not results[0].newly_latched


def test_relatch_after_rejection_is_newly_latched():
    gate, _ = make_gate(verification_chunks=1, sliding_window_chunks=1)
    assert gate.process([30.0], [chunk(1.0)])[2][0].newly_latched
    assert not gate.process([30.0], [chunk(0.1)])[2][0].is_doctor
    assert gate.process([30.0], [chunk(1.0)])[2][0].newly_latched


def test_verification_reports_frame_ids_shared_across_tracks():
    gate, _ = make_gate(verification_chunks=2, sliding_window_chunks=2, max_ecapa_per_frame=2)
    for _ in range(2):
        _, _, results = gate.process([30.0, 170.0], [chunk(1.0), chunk(1.0)])
    assert [r.frames for r in results] == [[1, 2], [1, 2]]


def test_deferred_window_keeps_matching_frame_ids():
    gate, _ = make_gate(verification_chunks=2, sliding_window_chunks=2, max_ecapa_per_frame=1)
    for _ in range(2):
        gate.process([30.0, 170.0], [chunk(1.0), chunk(1.0)])
    _, _, results = gate.process([30.0, 170.0], [chunk(1.0), chunk(1.0)])
    assert results[0].angle == 170.0 and results[0].frames == [2, 3]


def test_tracks_up_to_four_simultaneous_speakers_by_default():
    gate, _ = make_gate()
    angles, streams, _ = gate.process(
        [0.0, 90.0, 180.0, 270.0, 45.0],
        [chunk(0.1), chunk(0.2), chunk(0.3), chunk(0.4), chunk(0.5)],
    )
    assert angles == [0.0, 90.0, 180.0, 270.0]
    assert len(streams) == 4


def test_sliding_window_reverification_uses_longer_history():
    gate, verifier = make_gate(verification_chunks=3, sliding_window_chunks=5)
    for _ in range(3):
        _, _, results = gate.process([60.0], [chunk(1.0, n=160)])
    assert len(results) == 1 and results[0].is_doctor and results[0].newly_latched
    assert verifier.last_audio_len == 3 * 160

    for _ in range(3):
        _, _, results = gate.process([60.0], [chunk(1.0, n=160)])
    assert len(results) == 1 and results[0].is_doctor and not results[0].newly_latched
    assert verifier.last_audio_len == 5 * 160


def test_flush_pending_verifies_short_command_on_silence():
    gate, verifier = make_gate(verification_chunks=3, sliding_window_chunks=5)
    for _ in range(2):
        assert gate.process([45.0], [chunk(1.0, n=160)])[2] == []
    assert gate.doctor_angle is None

    flushed = gate.flush_pending(min_chunks=1)
    assert len(flushed) == 1
    assert flushed[0].is_doctor and flushed[0].newly_latched
    assert len(flushed[0].audio) == 2
    assert flushed[0].frames == [1, 2]
    assert verifier.last_audio_len == 2 * 160


def test_reset_latches_enforces_fail_closed_on_next_utterance():
    gate, _ = make_gate(verification_chunks=3, sliding_window_chunks=5)
    for _ in range(3):
        gate.process([60.0], [chunk(1.0)])
    assert gate.doctor_angle == 60.0

    gate.reset_latches()
    assert gate.doctor_angle is None
    assert not gate.is_doctor(60.0)

    for _ in range(3):
        _, _, results = gate.process([60.0], [chunk(0.1)])
    assert len(results) == 1 and not results[0].is_doctor
    assert gate.doctor_angle is None


def test_nearby_second_speaker_not_dropped_when_existing_track_already_claimed():
    gate, _ = make_gate(tolerance_deg=15.0, max_tracks=4)
    gate.process([32.0], [chunk(0.9)])
    # 30° claims track 32°; 46° (14° from 32°) must skip claimed 32° and create its own track
    angles, streams, _ = gate.process([30.0, 46.0], [chunk(0.9), chunk(0.2)])
    assert angles == [32.0, 46.0]
    assert len(streams) == 2
