"""
Level 1: Unit Tests for SRPLocalizer (Synthetic Data — No Hardware)
"""
import sys
from pathlib import Path
import numpy as np
import pytest
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
from source.localizer import SRPLocalizer

# ============================================================
# Helpers
# ============================================================
def make_source(loc, angle_deg, snr_db=20.0):
    """Generate fake 6-mic audio with a source at a known angle."""
    n = int(0.5 * loc.framing.sample_rate)
    t = np.arange(n) / loc.framing.sample_rate
    angle_rad = np.deg2rad(angle_deg)
    # Broadband speech-like signal
    source = sum(
        np.sin(2 * np.pi * f * t + np.random.uniform(0, 2 * np.pi))
        for f in range(200, 3400, 100)
    )
    source /= np.max(np.abs(source))
    # Apply per-mic delays in frequency domain
    S = np.fft.rfft(source)
    freqs = np.fft.rfftfreq(n, 1.0 / loc.framing.sample_rate)
    audio = np.zeros((loc.geometry.num_mics, n), dtype=np.float64)
    for m in range(loc.geometry.num_mics):
        tau = -(loc.geometry.radius / loc.geometry.speed_of_sound) * np.cos(angle_rad - loc.geometry.mic_angles_rad[m])
        audio[m] = np.fft.irfft(S * np.exp(-1j * 2 * np.pi * freqs * tau), n=n)
    # Add noise at controlled SNR
    sig_power = np.mean(audio ** 2)
    audio += np.random.randn(*audio.shape) * np.sqrt(sig_power / 10 ** (snr_db / 10))
    audio /= np.max(np.abs(audio)) + 1e-12
    return audio.astype(np.float32)

def circ_dist(a, b):
    """Shortest angular distance on a 360° circle."""
    d = abs(a - b)
    return min(d, 360.0 - d)


def make_modulated_waveform(sample_rate, duration_s=0.5, mod_hz=4.0, seed=0):
    """Generate a non-stationary speech-band modulated waveform."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sample_rate)
    t = np.arange(n) / sample_rate
    raw = rng.standard_normal(n)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * mod_hz * t + rng.uniform(0.0, 2.0 * np.pi)))
    spec = np.fft.rfft(raw * env)
    freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
    spec[(freqs < 200.0) | (freqs > 3400.0)] = 0.0
    sig = np.fft.irfft(spec, n=n)
    return sig / (np.max(np.abs(sig)) + 1e-12)


def steer_waveform(loc, sig, angle_deg, mic_gains=None):
    """Delay-steer an arbitrary mono waveform onto the microphone array."""
    n = len(sig)
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n, 1.0 / loc.framing.sample_rate)
    angle_rad = np.deg2rad(angle_deg)
    audio = np.zeros((loc.geometry.num_mics, n), dtype=np.float64)
    for m in range(loc.geometry.num_mics):
        tau = -(loc.geometry.radius / loc.geometry.speed_of_sound) * np.cos(
            angle_rad - loc.geometry.mic_angles_rad[m]
        )
        gain = 1.0 if mic_gains is None else mic_gains[m]
        audio[m] = gain * np.fft.irfft(spec * np.exp(-1j * 2.0 * np.pi * freqs * tau), n=n)
    return audio.astype(np.float32)

@pytest.fixture
def loc():
    return SRPLocalizer()

# ============================================================
# 1. Input Validation
# ============================================================
def test_wrong_channels_raises(loc):
    with pytest.raises(ValueError):
        loc.localize(np.zeros((4, 8000), dtype=np.float32))
def test_1d_input_raises(loc):
    with pytest.raises(ValueError):
        loc.localize(np.zeros(8000, dtype=np.float32))
def test_too_short_returns_empty(loc):
    angles, power = loc.localize(np.zeros((6, 100), dtype=np.float32))
    assert angles == []
    assert power.shape == (360,)

# ============================================================
# 2. Silence & Noise Rejection
# ============================================================
def test_silence_returns_empty(loc):
    angles, _ = loc.localize(np.zeros((6, 8000), dtype=np.float32))
    assert angles == []

def test_diffuse_noise_rejected(loc):
    noise = np.random.randn(6, 8000).astype(np.float32)
    noise /= np.max(np.abs(noise))
    angles, _ = loc.localize(noise)
    assert len(angles) <= 2

# ============================================================
# 3. Output Shape & Range
# ============================================================
def test_output_types(loc):
    audio = make_source(loc, 60.0)
    angles, power = loc.localize(audio)
    assert isinstance(angles, list)
    assert isinstance(power, np.ndarray)
    assert power.shape == (360,)
    
def test_normalized_power_range(loc):
    audio = make_source(loc, 60.0)
    _, power = loc.localize(audio)
    assert np.min(power) >= -1e-6
    assert np.max(power) <= 1.0 + 1e-6


# ============================================================
# 4. Single Source Detection
# ============================================================
@pytest.mark.parametrize("angle", [0.0, 60.0, 90.0, 180.0, 270.0, 359.0])
def test_single_source(loc, angle):
    audio = make_source(loc, angle, snr_db=25.0)
    angles, _ = loc.localize(audio)
    assert len(angles) >= 1, f"No detection for source at {angle}°"
    closest = min(angles, key=lambda a: circ_dist(a, angle))
    assert circ_dist(closest, angle) <= 15.0, f"Source at {angle}°, got {closest}°"

# ============================================================
# 5. Boundary Wrap-Around (0° / 360°)
# ============================================================
def test_boundary_no_duplicate(loc):
    audio = make_source(loc, 2.0, snr_db=25.0)
    angles, _ = loc.localize(audio)
    near_zero = [a for a in angles if circ_dist(a, 2.0) <= 15.0]
    assert len(near_zero) == 1, f"Expected 1 near 0°, got {near_zero}"


# ============================================================
# 6. Multiple Sources
# ============================================================
def test_two_sources(loc):
    mixed = (make_source(loc, 60.0, snr_db=25.0) + make_source(loc, 180.0, snr_db=25.0)) / 2
    angles, _ = loc.localize(mixed)
    assert len(angles) >= 2, f"Expected 2 sources, got {angles}"
    assert any(circ_dist(a, 60.0) <= 15.0 for a in angles), f"60° missing: {angles}"
    assert any(circ_dist(a, 180.0) <= 15.0 for a in angles), f"180° missing: {angles}"

def test_three_sources(loc):
    mixed = (
        make_source(loc, 60.0, snr_db=25.0)
        + make_source(loc, 180.0, snr_db=25.0)
        + make_source(loc, 300.0, snr_db=25.0)
    ) / 3.0
    angles, _ = loc.localize(mixed)
    assert len(angles) == 3, f"Expected exactly 3 sources, got {angles}"
    assert any(circ_dist(a, 60.0) <= 15.0 for a in angles), f"60° missing: {angles}"
    assert any(circ_dist(a, 180.0) <= 15.0 for a in angles), f"180° missing: {angles}"
    assert any(circ_dist(a, 300.0) <= 15.0 for a in angles), f"300° missing: {angles}"

def test_close_sources_merged(loc):
    """Sources < 15° apart should merge into 1 detection (distance=15 limit)."""
    mixed = (make_source(loc, 60.0) + make_source(loc, 70.0)) / 2
    angles, _ = loc.localize(mixed)
    near_65 = [a for a in angles if circ_dist(a, 65.0) <= 15.0]
    assert len(near_65) == 1, f"Expected 1 merged peak near 65°, got {near_65}"


# ============================================================
# 7. Conditional 180° Front-Back Mirror Guard
# ============================================================
def test_opposing_independent_speakers_preserved(loc):
    """Genuine independent speakers at 180° separation must both be detected."""
    sr = loc.framing.sample_rate
    s1 = make_modulated_waveform(sr, mod_hz=4.0, seed=10)
    s2 = make_modulated_waveform(sr, mod_hz=5.5, seed=21)
    mixed = steer_waveform(loc, s1, 30.0) + 0.65 * steer_waveform(loc, s2, 210.0)
    angles, _ = loc.localize(mixed)
    assert any(circ_dist(a, 30.0) <= 15.0 for a in angles), f"30° missing: {angles}"
    assert any(circ_dist(a, 210.0) <= 15.0 for a in angles), f"210° missing: {angles}"


def test_opposing_coherent_mirror_lobe_rejected(loc):
    """A coherent 180° mirror reflection from the same speaker must be rejected."""
    sr = loc.framing.sample_rate
    s1 = make_modulated_waveform(sr, mod_hz=4.0, seed=10)
    delayed_echo = np.roll(s1, int(0.005 * sr))
    delayed_echo[: int(0.005 * sr)] = 0.0
    mixed = steer_waveform(loc, s1, 30.0) + 0.7 * steer_waveform(loc, delayed_echo, 210.0)
    angles, _ = loc.localize(mixed)
    assert any(circ_dist(a, 30.0) <= 15.0 for a in angles), f"30° missing: {angles}"
    assert not any(circ_dist(a, 210.0) <= 15.0 for a in angles), (
        f"Coherent 180° mirror ghost should be rejected, got {angles}"
    )


def test_third_speaker_preserved_after_mirror_reject(loc):
    """Rejecting a 180° mirror ghost must still allow detecting another real speaker."""
    sr = loc.framing.sample_rate
    s1 = make_modulated_waveform(sr, mod_hz=4.0, seed=10)
    s_other = make_modulated_waveform(sr, mod_hz=6.0, seed=33)
    delayed_echo = np.roll(s1, int(0.005 * sr))
    delayed_echo[: int(0.005 * sr)] = 0.0
    mixed = (
        steer_waveform(loc, s1, 30.0)
        + 0.7 * steer_waveform(loc, delayed_echo, 210.0)
        + 0.75 * steer_waveform(loc, s_other, 110.0)
    )
    angles, _ = loc.localize(mixed)
    assert any(circ_dist(a, 30.0) <= 15.0 for a in angles), f"30° missing: {angles}"
    assert any(circ_dist(a, 110.0) <= 15.0 for a in angles), f"110° missing: {angles}"
    assert not any(circ_dist(a, 210.0) <= 15.0 for a in angles), f"210° ghost leaked: {angles}"


# ============================================================
# 8. Empirical RTF Deflation (Gain Mismatch & Reverberation)
# ============================================================
def test_capsule_gain_mismatch_no_spurious_sidelobes(loc):
    """Per-mic gain mismatch must not spawn residual ghost peaks after deflation."""
    sr = loc.framing.sample_rate
    s1 = make_modulated_waveform(sr, mod_hz=4.0, seed=1)
    gains = [1.0, 0.55, 1.45, 0.65, 1.35, 0.80]
    audio = steer_waveform(loc, s1, 40.0, mic_gains=gains)
    angles, _ = loc.localize(audio)
    assert len(angles) == 1, f"Expected 1 source under gain mismatch, got {angles}"
    assert circ_dist(angles[0], 40.0) <= 15.0, f"40° shifted: {angles}"


def test_heavy_reverberation_suppresses_sidelobe_ghosts(loc):
    """Empirical RTF subtraction avoids reverberant ghost lobes alongside a second speaker."""
    sr = loc.framing.sample_rate
    n = int(0.5 * sr)
    s1 = make_modulated_waveform(sr, mod_hz=4.0, seed=1)
    s2 = make_modulated_waveform(sr, mod_hz=5.5, seed=2)
    reverb_s1 = steer_waveform(loc, s1, 40.0)
    for d_ms, g, ang in [(3, 0.55, 95), (7, 0.45, 155), (11, 0.35, 250), (16, 0.25, 310)]:
        d = int(d_ms * 1e-3 * sr)
        echo = np.pad(s1, (d, 0))[:n]
        reverb_s1 = reverb_s1 + g * steer_waveform(loc, echo, ang)
    mixed = reverb_s1 + 0.9 * steer_waveform(loc, s2, 160.0)
    angles, _ = loc.localize(mixed)
    assert len(angles) == 2, f"Expected 2 real speakers without ghost sidelobes, got {angles}"
    assert any(circ_dist(a, 40.0) <= 15.0 for a in angles), f"40° missing: {angles}"
    assert any(circ_dist(a, 160.0) <= 15.0 for a in angles), f"160° missing: {angles}"


# ============================================================
# 9. Robust Frame Energy-Weighted SRP-PHAT
# ============================================================
def test_short_speech_burst_not_swamped_by_quiet_pauses(loc):
    """Quiet pause background noise must not outweigh a brief active speech burst."""
    sr = loc.framing.sample_rate
    n = int(0.5 * sr)
    rng = np.random.default_rng(7)
    s_short = make_modulated_waveform(sr, mod_hz=4.0, seed=1).copy()
    s_short[int(0.15 * sr) :] = 0.0
    bg_fan = make_modulated_waveform(sr, mod_hz=0.2, seed=99)
    mixed = (
        steer_waveform(loc, s_short, 60.0)
        + 0.22 * steer_waveform(loc, bg_fan, 240.0)
        + 0.03 * rng.standard_normal((loc.geometry.num_mics, n)).astype(np.float32)
    )
    angles, _ = loc.localize(mixed)
    assert len(angles) >= 1, f"Short burst missed: {angles}"
    assert circ_dist(angles[0], 60.0) <= 15.0, f"Quiet fan swamped burst: {angles}"


def test_impulsive_clank_does_not_hijack_speech(loc):
    """A brief single-frame impulsive transient must not overpower sustained speech."""
    sr = loc.framing.sample_rate
    n = int(0.5 * sr)
    rng = np.random.default_rng(7)
    s_long = make_modulated_waveform(sr, mod_hz=4.0, seed=1).copy()
    s_long[: int(0.15 * sr)] = 0.0
    clank = np.zeros(n, dtype=np.float32)
    clank[800:1120] = 3.5 * rng.standard_normal(320).astype(np.float32)
    mixed = steer_waveform(loc, s_long, 60.0) + steer_waveform(loc, clank, 300.0)
    angles, _ = loc.localize(mixed)
    assert len(angles) >= 1, f"Ongoing speech missed: {angles}"
    assert circ_dist(angles[0], 60.0) <= 15.0, f"Transient clank hijacked primary angle: {angles}"


def test_deflation_passes_bounded_by_max_sources(monkeypatch):
    """Total SRP evaluations per chunk must never exceed max_sources + 1."""
    bounded_loc = SRPLocalizer(max_sources=3)
    calls = 0
    orig_srp = bounded_loc._srp_from_stft

    def counted_srp(X):
        nonlocal calls
        calls += 1
        return orig_srp(X)

    monkeypatch.setattr(bounded_loc, "_srp_from_stft", counted_srp)
    sr = bounded_loc.framing.sample_rate
    mixed = (
        steer_waveform(bounded_loc, make_modulated_waveform(sr, 0.5, 4.0, seed=1), 0.0)
        + steer_waveform(bounded_loc, make_modulated_waveform(sr, 0.5, 5.2, seed=2), 90.0)
        + steer_waveform(bounded_loc, make_modulated_waveform(sr, 0.5, 6.7, seed=3), 180.0)
        + steer_waveform(bounded_loc, make_modulated_waveform(sr, 0.5, 7.1, seed=4), 270.0)
    ) / 4.0
    angles, _ = bounded_loc.localize(mixed)
    assert len(angles) <= 3
    assert calls <= bounded_loc.max_sources + 1


def test_bidirectional_lag_catches_reverse_ordered_echo(loc):
    """Bidirectional lag check rejects coherent 180° pair even if delayed path lands first."""
    sr = loc.framing.sample_rate
    s1 = make_modulated_waveform(sr, mod_hz=4.0, seed=10)
    delayed = np.roll(s1, int(0.012 * sr))
    delayed[: int(0.012 * sr)] = 0.0
    # Make delayed path at 210° slightly stronger so Pass 1 locks 210° first
    mixed = 0.85 * steer_waveform(loc, s1, 30.0) + steer_waveform(loc, delayed, 210.0)
    angles, _ = loc.localize(mixed)
    assert len(angles) == 1, f"Bidirectional 180° mirror check failed: {angles}"

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])