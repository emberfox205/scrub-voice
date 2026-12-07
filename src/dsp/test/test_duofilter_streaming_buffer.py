"""Unit tests for continuous STFT/iSTFT overlap-add buffering in DuoFilterStreamingDenoiser."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from src.dsp.denoise.stateful_onnx.duofilter_streaming_denoiser import (
    DEFAULT_MODEL_PATH,
    DuoFilterStreamingDenoiser,
)


def _make_test_signal(num_samples: int = 48000, sr: int = 16000) -> np.ndarray:
    """Generate a smooth multi-tone + chirp test signal in [-0.6, 0.6]."""
    t = np.arange(num_samples, dtype=np.float32) / sr
    sig = (
        0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 880.0 * t + 0.4)
        + 0.15 * np.sin(2.0 * np.pi * (300.0 + 400.0 * t) * t)
    )
    return sig.astype(np.float32)


class TestDuoFilterStreamingBuffer(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(
            DEFAULT_MODEL_PATH.exists(),
            f"Expected ONNX model at {DEFAULT_MODEL_PATH}",
        )

    def test_identity_ola_perfect_reconstruction_across_8000_chunks(self) -> None:
        """With identity STFT processing, 8000-sample streaming + flush must reconstruct input to <1e-5."""
        denoiser = DuoFilterStreamingDenoiser(model_path=DEFAULT_MODEL_PATH, threads=1)
        # Bypass ONNX inference to isolate pure STFT -> OLA iSTFT continuity
        denoiser._run_stft_onnx = lambda stft: stft  # type: ignore[method-assign]

        signal = _make_test_signal(num_samples=48000)  # 3.0s = 6 x 8000-sample chunks
        chunk_size = 8000

        outputs = []
        for start in range(0, len(signal), chunk_size):
            chunk = signal[start : start + chunk_size]
            out = denoiser.enhance_chunk(chunk)
            self.assertEqual(len(out), len(chunk))
            outputs.append(out)

        tail = denoiser.flush()
        self.assertEqual(len(tail), denoiser.streaming_delay_samples)

        streamed = np.concatenate(outputs + [tail])
        delay = denoiser.streaming_delay_samples
        aligned = streamed[delay : delay + len(signal)]

        max_err = float(np.max(np.abs(aligned - signal)))
        self.assertLess(
            max_err,
            1e-5,
            f"OLA identity reconstruction error too high: {max_err:.3e}",
        )

        # Explicitly check continuity right at the 8000-sample chunk boundaries
        for boundary in range(chunk_size, len(signal), chunk_size):
            boundary_err = float(np.max(np.abs(aligned[boundary - 16 : boundary + 16] - signal[boundary - 16 : boundary + 16])))
            self.assertLess(boundary_err, 1e-5, f"Discontinuity at chunk boundary {boundary}: {boundary_err:.3e}")

    def test_arbitrary_and_sub_hop_chunk_sizes_preserve_length_and_determinism(self) -> None:
        """Arbitrary chunk sizes (including < hop_length) must preserve 1-to-1 length and match 8000-sample streaming."""
        denoiser = DuoFilterStreamingDenoiser(model_path=DEFAULT_MODEL_PATH, threads=1)
        denoiser._run_stft_onnx = lambda stft: stft  # type: ignore[method-assign]

        sizes = [8000, 1000, 100, 64, 513, 255, 256, 257, 4096, 8000]
        total_len = sum(sizes)
        signal = _make_test_signal(num_samples=total_len)

        outputs = []
        pos = 0
        for sz in sizes:
            chunk = signal[pos : pos + sz]
            out = denoiser.enhance_chunk(chunk)
            self.assertEqual(len(out), sz)
            outputs.append(out)
            pos += sz

        tail = denoiser.flush()
        aligned = np.concatenate(outputs + [tail])[denoiser.streaming_delay_samples : denoiser.streaming_delay_samples + total_len]
        self.assertLess(float(np.max(np.abs(aligned - signal))), 1e-5)

        # Reset and re-run with uniform 8000-sample chunks -> must match bit-for-bit within float tolerance
        denoiser.reset_states()
        outputs_uniform = []
        for start in range(0, total_len, 8000):
            outputs_uniform.append(denoiser.enhance_chunk(signal[start : start + 8000]))
        aligned_uniform = np.concatenate(outputs_uniform + [denoiser.flush()])[
            denoiser.streaming_delay_samples : denoiser.streaming_delay_samples + total_len
        ]
        self.assertLess(float(np.max(np.abs(aligned - aligned_uniform))), 1e-5)

    def test_onnx_streaming_matches_batch_enhance_closely(self) -> None:
        """Real ONNX enhance_chunk() streaming should closely match batch enhance() without boundary spikes."""
        sample_wav = REPO_ROOT / "data" / "asr" / "sample_02.wav"
        if sample_wav.exists():
            audio, sr = sf.read(str(sample_wav), dtype="float32")
            if audio.ndim > 1:
                audio = audio[:, 0]
            if sr != 16000:
                audio = _make_test_signal(32000)
            else:
                audio = audio[:48000]  # up to 3.0s for fast CI
        else:
            rng = np.random.default_rng(42)
            audio = (_make_test_signal(32000) + 0.05 * rng.standard_normal(32000)).astype(np.float32)

        denoiser = DuoFilterStreamingDenoiser(model_path=DEFAULT_MODEL_PATH, threads=1)
        batch_out = denoiser.enhance(audio)

        # 1. Exact 32-frame chunk streaming (8192 = 32 * hop_length) matches enhance()
        #    which uses frame_block=32, proving exact STFT/iSTFT OLA equivalence.
        denoiser.reset_states()
        chunks_32 = []
        for start in range(0, len(audio), 8192):
            chunk = audio[start : start + 8192]
            out = denoiser.enhance_chunk(chunk, is_speech=True)
            self.assertEqual(len(out), len(chunk))
            chunks_32.append(out)
        stream_32 = np.concatenate(chunks_32 + [denoiser.flush(is_speech=True)])[
            denoiser.streaming_delay_samples : denoiser.streaming_delay_samples + len(audio)
        ]

        interior_batch = batch_out[512:-512]
        corr_32 = float(np.corrcoef(interior_batch, stream_32[512:-512])[0, 1])
        rmse_32 = float(np.sqrt(np.mean((interior_batch - stream_32[512:-512]) ** 2)))
        self.assertGreater(corr_32, 0.9999, f"32-frame streaming vs batch correlation too low: {corr_32:.6f}")
        self.assertLess(rmse_32, 5e-4, f"32-frame streaming vs batch RMSE too high: {rmse_32:.6f}")

        # 2. Production 0.5s chunk streaming (8000 samples = 31 or 32 frames per call)
        denoiser.reset_states()
        chunks_out = []
        for start in range(0, len(audio), 8000):
            chunk = audio[start : start + 8000]
            out = denoiser.enhance_chunk(chunk, is_speech=True)
            self.assertEqual(len(out), len(chunk))
            chunks_out.append(out)

        tail = denoiser.flush(is_speech=True)
        stream_aligned = np.concatenate(chunks_out + [tail])[
            denoiser.streaming_delay_samples : denoiser.streaming_delay_samples + len(audio)
        ]

        interior_stream = stream_aligned[512:-512]
        corr = float(np.corrcoef(interior_batch, interior_stream)[0, 1])
        rmse = float(np.sqrt(np.mean((interior_batch - interior_stream) ** 2)))

        self.assertGreater(corr, 0.985, f"0.5s streaming vs batch correlation too low: {corr:.5f}")
        self.assertLess(rmse, 0.02, f"0.5s streaming vs batch RMSE too high: {rmse:.5f}")

    def test_post_processing_rails_with_aligned_ref_buffer(self) -> None:
        """SNR blend, pause noise gate, and dither should work cleanly with _ref_buf."""
        denoiser = DuoFilterStreamingDenoiser(
            model_path=DEFAULT_MODEL_PATH,
            threads=1,
            enable_snr_blend=True,
            pause_gate_db=-18.0,
            dither_dbfs=-70.0,
        )
        rng = np.random.default_rng(7)
        audio = (_make_test_signal(24000) + 0.03 * rng.standard_normal(24000)).astype(np.float32)

        for start in range(0, len(audio), 8000):
            out = denoiser.enhance_chunk(audio[start : start + 8000], is_speech=True)
            self.assertEqual(len(out), 8000)
            self.assertTrue(np.all(np.isfinite(out)))
            self.assertLessEqual(float(np.max(np.abs(out))), 1.0)

        tail = denoiser.flush(is_speech=False)
        self.assertEqual(len(tail), denoiser.streaming_delay_samples)
        self.assertTrue(np.all(np.isfinite(tail)))


if __name__ == "__main__":
    unittest.main()
