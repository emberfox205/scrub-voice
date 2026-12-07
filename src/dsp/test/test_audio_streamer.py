import sys
from pathlib import Path
import pytest
import numpy as np
from unittest.mock import MagicMock, patch 

dsp_root = Path(__file__).resolve().parent.parent
if str(dsp_root) not in sys.path:
    sys.path.insert(0, str(dsp_root))

try:
    from source.audio_streamer import AudioStreamer
except ImportError:
    from src.dsp.source.audio_streamer import AudioStreamer

def test_streamer_initialization():
    streamer = AudioStreamer(sample_rate=16000, chunk_duration=0.5)
    assert streamer.samples_per_chunk == 8000
    # 8000 samples * 8 channels * 2 bytes = 128 000 bytes
    assert streamer.bytes_per_chunk == 128000

def test_read_chunk_shape_and_normalization():
    streamer = AudioStreamer(sample_rate=16000, chunk_duration=0.5)

    # Create simulated raw 8-channel int 16 PCM data
    # Shape: (8000 samples, 8 channels)
    num_samples = 8000
    fake_samples = np.random.randint(-30000, 30000, size=(num_samples, 8), dtype=np.int16)
    fake_bytes = fake_samples.tobytes()

    # Mock subprocess.Popen stdout to return this fake byte stream
    mock_process = MagicMock()
    mock_process.stdout.read.side_effect = [fake_bytes]
    streamer._process = mock_process

    # Read chunk
    audio = streamer.read_chunk()

    # Verify specification
    assert audio.shape == (6, 8000), f"Expected shape (6, 8000), got {audio.shape}"
    assert audio.dtype == np.float32, f"Expected float32, got {audio.dtype}"
    assert -1.0 <= audio.min() and audio.max() <= 1.0, "Values must be normalized to [-1.0, 1.0]"

def test_read_chunk_not_started_raises_error():
    streamer = AudioStreamer()
    # Should raise RuntimeError if read_chunk() called before start()
    with pytest.raises(RuntimeError):
        streamer.read_chunk()


@pytest.mark.parametrize("dummy_pair,expected", [
    ((6, 7), [0, 1, 2, 3, 4, 5]),
    ((0, 1), [2, 3, 4, 5, 6, 7]),
    ((4, 5), [6, 7, 0, 1, 2, 3]),
])
def test_tdm_slot_rotation_remaps_active_mics(dummy_pair, expected):
    """Detects cyclic 2-slot TDM dummy loopback pairs and restores active mic order."""
    pcm = np.random.randint(-8000, 8000, size=(8000, 8), dtype=np.int16)
    pcm[:, dummy_pair[0]] = np.random.randint(-40, 40, size=8000, dtype=np.int16)
    pcm[:, dummy_pair[1]] = np.random.randint(-5, 5, size=8000, dtype=np.int16)
    detected = AudioStreamer._detect_active_channel_indices(pcm)
    assert detected.tolist() == expected


def test_tdm_start_calibrates_and_remaps_stream():
    """start() consumes 1 calibration block and read_chunk() strips rotated loopback slots."""
    cal_pcm = np.full((8000, 8), 5000, dtype=np.int16)
    cal_pcm[:, 4] = 10
    cal_pcm[:, 5] = 2

    data_pcm = np.zeros((8000, 8), dtype=np.int16)
    for ch in range(8):
        data_pcm[:, ch] = ch * 1000

    mock_process = MagicMock()
    mock_process.stdout.read.side_effect = [cal_pcm.tobytes(), data_pcm.tobytes()]

    with patch("subprocess.Popen", return_value=mock_process):
        streamer = AudioStreamer(sample_rate=16000, chunk_duration=0.5)
        streamer.start()
        assert streamer._active_indices.tolist() == [6, 7, 0, 1, 2, 3]
        chunk = streamer.read_chunk()
        # Verify returned rows follow unrolled active channels [6, 7, 0, 1, 2, 3]
        expected_vals = np.array([6, 7, 0, 1, 2, 3], dtype=np.float32) * (1000.0 / 32768.0)
        assert np.allclose(chunk[:, 0], expected_vals, atol=1e-4)
        streamer.stop()


def test_vad_reference_channel_avoids_dead_and_spiked_mics():
    """select_reference_channel ignores dead Mic 0/1 and single-mic spikes."""
    try:
        from source.vad import SileroVAD
    except ImportError:
        from src.dsp.source.vad import SileroVAD

    chunk = np.full((6, 8000), 0.10, dtype=np.float32)
    chunk[0] = 1e-5  # Dead/quiet Mic 0
    chunk[1] = 1e-5  # Dead/quiet Mic 1
    chunk[5] = 0.99  # Single-capsule spike

    selected = SileroVAD.select_reference_channel(chunk)
    assert np.allclose(selected, 0.10)