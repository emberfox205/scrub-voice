"""Unit tests for TargetSpeakerGate (tracking, ECAPA staggering, doctor latch). No hardware, no ONNX."""
import sys
from pathlib import Path

import numpy as np

dsp_root = Path(__file__).resolve().parent.parent
if str(dsp_root) not in sys.path:
    sys.path.insert(0, str(dsp_root))

from source.target_speaker_gate import TargetSpeakerGate


class FakeVerifier:
    """Scores audio by its constant value: chunks filled with 1.0 are 'the doctor'."""

    threshold = 0.4

    def __init__(self):
        self.calls = 0

    def verify(self, audio, reference):
        self.calls += 1
        score = float(np.mean(audio))
        return score >= self.threshold, score


def chunk(value):
    return np.full(8000, value, dtype=np.float32)


def make_gate(**kw):
    verifier = FakeVerifier()
    return TargetSpeakerGate(verifier, np.ones(192, dtype=np.float32), **kw), verifier


def test_angles_within_tolerance_share_a_track_across_wraparound():
    gate, _ = make_gate(tolerance_deg=15.0)
    assert gate.update([355.0]) == [355.0]
    assert gate.update([5.0]) == [355.0]  # 10° apart across 0°


def test_track_count_is_capped():
    gate, _ = make_gate(max_tracks=2)
    assert gate.update([0.0, 90.0, 180.0]) == [0.0, 90.0]


def test_unmatched_track_expires_after_ttl():
    gate, _ = make_gate(max_ttl_frames=2)
    gate.update([0.0])
    gate.update([])
    assert gate.track_angles == [0.0]
    gate.decay()
    assert gate.track_angles == []


def test_verifies_after_window_and_latches_doctor():
    gate, verifier = make_gate(verification_chunks=3)
    for i in range(3):
        angles = gate.update([40.0])
        results = gate.push(angles, [chunk(1.0)])
    assert verifier.calls == 1
    assert len(results) == 1 and results[0].is_doctor
    assert len(results[0].audio) == 3
    assert gate.doctor_angle == 40.0 and gate.is_doctor(40.0)


def test_non_doctor_is_not_latched():
    gate, _ = make_gate(verification_chunks=3)
    for _ in range(3):
        results = gate.push(gate.update([200.0]), [chunk(0.1)])
    assert results and not results[0].is_doctor
    assert gate.doctor_angle is None


def test_at_most_one_ecapa_per_frame_and_deferred_track_runs_next_frame():
    gate, verifier = make_gate(verification_chunks=3, max_ecapa_per_frame=1)
    for _ in range(3):
        angles = gate.update([10.0, 180.0])
        results = gate.push(angles, [chunk(1.0), chunk(0.1)])
    assert verifier.calls == 1 and len(results) == 1

    angles = gate.update([10.0, 180.0])
    results = gate.push(angles, [chunk(1.0), chunk(0.1)])
    assert verifier.calls == 2
    assert [r.angle for r in results] == [180.0]
    assert len(results[0].audio) == 3  # deferred track keeps a full, fresh window


def test_doctor_latch_clears_when_track_expires():
    gate, _ = make_gate(verification_chunks=1, max_ttl_frames=1)
    gate.push(gate.update([90.0]), [chunk(1.0)])
    assert gate.doctor_angle == 90.0
    gate.decay()
    assert gate.doctor_angle is None


def test_reverification_of_latched_track_is_not_newly_latched():
    gate, _ = make_gate(verification_chunks=2)
    results = []
    for _ in range(2):
        results = gate.push(gate.update([30.0]), [chunk(1.0)])
    assert results[0].is_doctor and results[0].newly_latched
    for _ in range(2):
        results = gate.push(gate.update([30.0]), [chunk(1.0)])
    assert results[0].is_doctor and not results[0].newly_latched


def test_relatch_after_rejection_is_newly_latched():
    gate, _ = make_gate(verification_chunks=1)
    assert gate.push(gate.update([30.0]), [chunk(1.0)])[0].newly_latched
    assert not gate.push(gate.update([30.0]), [chunk(0.1)])[0].is_doctor
    assert gate.push(gate.update([30.0]), [chunk(1.0)])[0].newly_latched


def test_verification_reports_frame_ids_shared_across_tracks():
    gate, _ = make_gate(verification_chunks=2, max_ecapa_per_frame=2)
    for _ in range(2):
        results = gate.push(gate.update([30.0, 170.0]), [chunk(1.0), chunk(1.0)])
    # A talker and its reflection hold the same speech: same frame ids, so a consumer can dedupe.
    assert [r.frames for r in results] == [[1, 2], [1, 2]]
    assert gate.frame == 2


def test_deferred_window_keeps_matching_frame_ids():
    gate, _ = make_gate(verification_chunks=2, max_ecapa_per_frame=1)
    for _ in range(2):
        gate.push(gate.update([30.0, 170.0]), [chunk(1.0), chunk(1.0)])
    results = gate.push(gate.update([30.0, 170.0]), [chunk(1.0), chunk(1.0)])
    assert [(r.angle, r.frames) for r in results] == [(170.0, [2, 3])]
