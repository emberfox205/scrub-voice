"""Audio hardware constants and DSP thresholds for tests, benchmarks and tools.

One place for the values that `test/`, `bench/` and `tools/` used to hard-code
(ALSA device string 15x, mic radius 7x, SRP PAR threshold 7x, ...).

Scope rule: production code under `src/` keeps its own values and does not
import this module. The values below mirror what the live pipeline
(`src/dsp/source/run_pipeline.py`) uses today, so a benchmark measures the
same configuration that runs on stage. Where production callers disagree with
each other, the disagreement is listed next to the value; settling it is up to
the DSP owner (see docs/guides/EMPIRICAL_THRESHOLDS_REGISTER.md).

Every CLI flag in bench/ and tools/ should take its default from here, so a
non-default value (e.g. VAD 0.35) is always an explicit flag, never a literal.
"""
from __future__ import annotations

import numpy as np

# --- Capture hardware: ReSpeaker 6-mic circular array on Raspberry Pi 4 ------
DEVICE = "plughw:seeed8micvoicec,0"
SAMPLE_RATE = 16000
HARDWARE_CHANNELS = 8  # AC108 TDM streams 8 slots; 6 are microphones
NUM_MICS = 6
MIC_RADIUS_M = 0.04625  # 92.5 mm diameter

# --- Streaming -----------------------------------------------------------------
CHUNK_S = 0.5
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_S)

# --- Thresholds (values used by run_pipeline.py) -------------------------------
VAD_THRESHOLD = 0.50  # some src/dsp/test live scripts use 0.35
SRP_PAR_THRESHOLD = 1.15
SPEAKER_SIM_THRESHOLD = 0.40  # SpeakerVerifier class default and its tests use 0.65
MAX_TTL_FRAMES = 4  # live_beamformer_integration.py uses 6


def mic_xy(radius: float = MIC_RADIUS_M) -> np.ndarray:
    """(NUM_MICS, 2) mic coordinates in metres, in the board's channel order.

    Built from the production geometry (`CircularMicrophoneArray`) instead of a
    second copy of the angles, so simulated audio always matches what the
    localizer and beamformer assume.
    """
    from src.dsp.source.circuit_framing_config import CircularMicrophoneArray

    geom = CircularMicrophoneArray(radius=radius)
    return np.stack([geom.x, geom.y], axis=1)
