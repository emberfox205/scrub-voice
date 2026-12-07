from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

CURRENT_DIR = Path(__file__).resolve().parent
DENOISE_DIR = CURRENT_DIR.parent
REPO_ROOT = CURRENT_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from src.dsp.denoise.continuous_slope_denoiser import (
    ContinuousSlopeGainFloor,
    SoftKneeSNRBlender,
)
DEFAULT_MODEL_PATH = DENOISE_DIR / "onnx" / "duofilter_stateful.onnx"


class DuoFilterStreamingDenoiser:
    """
    Stateful streaming DuoFilter ONNX inference engine configured for 0.5s chunks (8,000 samples).
    Matches the system-wide chunk specification of scrub-voice (AudioStreamer, Silero VAD, DAS Beamformer).

    By default, applies a 10 dB full-band attenuation floor (`atten_lim_db=10.0`) on top of the
    ONNX SM-DM model prediction to preserve soft consonants for downstream Vosk ASR. Optional
    post-processing rails (continuous slope gain floor, micro-dither, soft-knee SNR blend) can
    be enabled explicitly via constructor arguments, or set `atten_lim_db=None` for raw output.
    """

    def __init__(
        self,
        model_path: Optional[Union[Path, str]] = None,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 256,
        win_length: int = 512,
        chunk_samples: int = 8000,  # 0.5s @ 16 kHz
        threads: int = 1,
        atten_lim_db: Optional[float] = 10.0,
        split_band_hz: Optional[float] = None,
        continuous_slope: bool = False,
        f_low: float = 1000.0,
        f_high: float = 3000.0,
        atten_low_db: float = 12.0,
        atten_high_db: float = 0.0,
        dither_dbfs: Optional[float] = None,
        enable_snr_blend: bool = False,
        snr_low_db: float = 8.0,
        snr_high_db: float = 18.0,
        pause_gate_db: Optional[float] = None,
    ):
        if model_path is None:
            self.model_path = DEFAULT_MODEL_PATH
        else:
            self.model_path = Path(model_path).resolve()

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Stateful DuoFilter ONNX model not found at {self.model_path}. "
                f"Run export_duofilter_streaming_onnx.py first to generate it."
            )

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.chunk_samples = chunk_samples
        self.n_overlap = self.n_fft - self.hop_length
        if self.n_overlap < 0:
            raise ValueError(f"n_fft ({n_fft}) must be >= hop_length ({hop_length})")
        self.streaming_delay_samples = self.n_fft

        self.continuous_slope = continuous_slope
        self.f_low = f_low
        self.f_high = f_high
        self.atten_low_db = atten_low_db
        self.atten_high_db = atten_high_db
        self.enable_snr_blend = enable_snr_blend

        # Legacy parameters support
        self.atten_lim_db = atten_lim_db
        self.split_band_hz = split_band_hz

        n_bins = self.n_fft // 2 + 1

        if self.continuous_slope:
            # Pillar 1: Precompute Continuous Psychoacoustic Slope curve
            slope_atten_low = self.atten_low_db
            if atten_lim_db is not None and atten_lim_db != 20.0 and atten_low_db == 12.0:
                slope_atten_low = atten_lim_db

            self.gain_floor_builder = ContinuousSlopeGainFloor(
                n_fft=self.n_fft,
                sample_rate=self.sample_rate,
                f_low=self.f_low,
                f_high=self.f_high,
                atten_low_db=slope_atten_low,
                atten_high_db=self.atten_high_db,
            )
            self.gain_floor = self.gain_floor_builder.get_torch_floor((1, 1, n_bins))
            self.split_weights = None
        else:
            self.gain_floor = None
            # Precompute legacy Split-Band Consonant Shield weights
            if self.split_band_hz is not None and 0 < self.split_band_hz < (self.sample_rate / 2):
                bin_hz = self.sample_rate / self.n_fft
                split_bin = int(round(self.split_band_hz / bin_hz))
                transition_bins = 8
                half_trans = max(1, transition_bins // 2)
                start_bin = max(0, split_bin - half_trans)
                end_bin = min(n_bins, split_bin + half_trans)

                weights = torch.ones(n_bins, dtype=torch.float32)
                if start_bin < end_bin:
                    weights[start_bin:end_bin] = torch.linspace(1.0, 0.0, end_bin - start_bin)
                weights[end_bin:] = 0.0
                self.split_weights: Optional[torch.Tensor] = weights.view(1, 1, 1, n_bins)
            else:
                self.split_weights = None

        # Pillar 3: Micro-dither floor parameter
        self.dither_dbfs = dither_dbfs
        self.dither_std: Optional[float] = (
            10.0 ** (dither_dbfs / 20.0) if dither_dbfs is not None else None
        )
        self.pause_gate_db = pause_gate_db
        self._pause_gate_floor: float = (
            10.0 ** (pause_gate_db / 20.0) if pause_gate_db is not None else 1.0
        )

        # Pillar 4: Soft-knee SNR blender
        self.snr_blender = SoftKneeSNRBlender(
            snr_low_db=snr_low_db,
            snr_high_db=snr_high_db,
        )

        # Square-root Hann window satisfies COLA condition with 50% overlap
        self.window = torch.hann_window(self.win_length).pow(0.5)
        self._window_np = self.window.cpu().numpy().astype(np.float32)
        self._window_sq_np = self._window_np ** 2

        # Configure ONNX runtime session
        torch.set_num_threads(threads)
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = threads
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=session_options, providers=["CPUExecutionProvider"]
        )

        # Cache shapes for streaming convolutional (kt=3) and recurrent states
        self.cache_shapes = {
            "enc0_cache": (1, 9, 2, 128),
            "glu_cache": (1, 64, 2, 16),
            "gru_state": (1, 16, 64),
        }

        self.reset_states()

    def reset_states(self) -> None:
        """Reset internal streaming caches, OLA buffers, and SNR estimator to zeros."""
        self.states: Dict[str, np.ndarray] = {
            name: np.zeros(shape, dtype=np.float32) for name, shape in self.cache_shapes.items()
        }
        self._pause_noise_rms: Optional[float] = None
        self.snr_blender.reset()

        # Continuous STFT/iSTFT overlap-add streaming buffers.
        # Invariant: (len(_in_buf) - n_overlap) + len(_out_buf) == hop_length
        # Guarantees exact 1-to-1 len(out) == len(chunk) for arbitrary chunk sizes
        # with fixed algorithmic latency of streaming_delay_samples (n_fft = 512 = 32 ms @ 16 kHz),
        # while aligning Frame 0 ([n_overlap zeros, x[0:hop]]) with center=True STFT.
        self._in_buf = np.zeros(self.n_overlap, dtype=np.float32)
        self._ola_buf = np.zeros(self.n_overlap, dtype=np.float32)
        self._ola_norm_buf = np.zeros(self.n_overlap, dtype=np.float32)
        self._out_buf = np.zeros(self.hop_length, dtype=np.float32)
        self._ref_buf = np.zeros(self.streaming_delay_samples, dtype=np.float32)

    def _run_stft_onnx(self, stft: torch.Tensor) -> torch.Tensor:
        """Run stateful ONNX inference and optional post-processing on STFT [1, 2, T, 257]."""
        ort_inputs = {"noisy_frame": stft.numpy().astype(np.float32), **self.states}
        outputs = self.session.run(None, ort_inputs)

        enh_stft = outputs[0]  # [1, 2, T, 257]
        self.states["enc0_cache"] = outputs[1]
        self.states["glu_cache"] = outputs[2]
        self.states["gru_state"] = outputs[3]

        enh_stft_t = torch.from_numpy(enh_stft)

        if self.continuous_slope and self.gain_floor is not None:
            noisy_mag = torch.sqrt(stft[:, 0] ** 2 + stft[:, 1] ** 2 + 1e-12)
            enh_mag = torch.sqrt(enh_stft_t[:, 0] ** 2 + enh_stft_t[:, 1] ** 2 + 1e-12)

            floor_mag = self.gain_floor.to(device=enh_mag.device) * noisy_mag
            effective_mag = torch.maximum(enh_mag, floor_mag)

            scale = effective_mag / (enh_mag + 1e-12)
            enh_stft_t = enh_stft_t * scale.unsqueeze(1)
        else:
            if self.atten_lim_db is not None and self.atten_lim_db < 100.0:
                min_gain = 10.0 ** (-self.atten_lim_db / 20.0)
                noisy_mag = torch.sqrt(stft[:, 0] ** 2 + stft[:, 1] ** 2 + 1e-12)
                enh_mag = torch.sqrt(enh_stft_t[:, 0] ** 2 + enh_stft_t[:, 1] ** 2 + 1e-12)
                floor_mag = min_gain * noisy_mag

                below_floor = (enh_mag < floor_mag).unsqueeze(1)
                floor_stft = min_gain * stft
                enh_stft_t = torch.where(below_floor, floor_stft, enh_stft_t)

            if self.split_weights is not None:
                enh_stft_t = self.split_weights * enh_stft_t + (1.0 - self.split_weights) * stft

        return enh_stft_t

    def _apply_pause_noise_gate(self, audio: np.ndarray, ref_audio: np.ndarray) -> np.ndarray:
        """Smoothly attenuate low-energy pause frames near the tracked noise floor."""
        if self.pause_gate_db is None or len(audio) == 0:
            return audio

        hop = self.hop_length
        n = len(audio)
        n_frames = max(1, (n + hop - 1) // hop)
        pad_len = n_frames * hop - n
        ref_p = np.pad(ref_audio, (0, pad_len)) if pad_len > 0 else ref_audio

        frames = ref_p.reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        p15 = float(np.percentile(frame_rms, 15))
        if self._pause_noise_rms is None or self._pause_noise_rms <= 1e-6:
            self._pause_noise_rms = p15
        elif p15 < self._pause_noise_rms * 1.5:
            self._pause_noise_rms = 0.85 * self._pause_noise_rms + 0.15 * p15
        noise_est = float(self._pause_noise_rms)

        # Smooth soft-knee gate: 1.0 above 2.5x noise_est, floor below 1.2x noise_est
        low_thr = max(noise_est * 1.2, 1e-5)
        high_thr = max(noise_est * 2.5, low_thr + 1e-5)
        ratio = np.clip((frame_rms - low_thr) / (high_thr - low_thr), 0.0, 1.0)
        target_gain = self._pause_gate_floor + (1.0 - self._pause_gate_floor) * (
            0.5 * (1.0 - np.cos(np.pi * ratio))
        )

        # Fast attack (0.7), smooth release (0.15) to avoid clipping speech onsets/tails
        gains = np.empty(n_frames, dtype=np.float32)
        g = float(target_gain[0])
        for i in range(n_frames):
            tg = float(target_gain[i])
            coeff = 0.7 if tg > g else 0.15
            g = coeff * tg + (1.0 - coeff) * g
            gains[i] = g

        sample_gains = np.interp(
            np.arange(n, dtype=np.float32),
            np.arange(n_frames, dtype=np.float32) * hop + (hop * 0.5),
            gains,
        ).astype(np.float32)
        return audio * sample_gains

    def _apply_post_processing(
        self,
        clean_out: np.ndarray,
        raw_ref: np.ndarray,
        is_speech: Optional[bool] = None,
    ) -> np.ndarray:
        """Apply optional post-processing safety rails (SNR blend, pause gate, dither, clip)."""
        target_len = len(clean_out)
        if target_len == 0:
            return clean_out.astype(np.float32)

        if self.enable_snr_blend:
            # Seed noise_power_est from quietest frames on cold start so single-chunk
            # low-SNR inputs (e.g. 0 dB / 10 dB) are not misread as > 50 dB SNR.
            if self.snr_blender.noise_power_est <= self.snr_blender.min_noise_power * 1.1:
                hop = self.hop_length
                n_f = max(1, len(raw_ref) // hop)
                if n_f >= 4:
                    f_pow = np.mean(raw_ref[: n_f * hop].reshape(n_f, hop) ** 2, axis=1)
                    self.snr_blender.noise_power_est = max(
                        float(np.percentile(f_pow, 10)),
                        self.snr_blender.min_noise_power,
                    )
            # Blend per chunk_samples window so pauses use denoised audio while active speech stays crisp
            out_blocks = []
            for start in range(0, target_len, self.chunk_samples):
                end = min(start + self.chunk_samples, target_len)
                blended, _, _ = self.snr_blender.blend(
                    denoised=clean_out[start:end],
                    beamformed=raw_ref[start:end],
                    is_speech=is_speech,
                )
                out_blocks.append(blended.astype(np.float32))
            clean_out = np.concatenate(out_blocks) if out_blocks else clean_out

        clean_out = self._apply_pause_noise_gate(clean_out, raw_ref)

        if self.dither_std is not None and self.dither_std > 0:
            dither = np.random.normal(0.0, self.dither_std, size=clean_out.shape).astype(np.float32)
            clean_out = clean_out + dither

        return np.clip(clean_out, -0.9999, 0.9999).astype(np.float32)

    def _post_istft(
        self,
        enh_stft_t: torch.Tensor,
        target_len: int,
        raw_ref: np.ndarray,
        is_speech: Optional[bool] = None,
    ) -> np.ndarray:
        """Synthesize full-signal waveform from enhanced STFT and apply optional safety rails."""
        enh_complex = torch.complex(
            enh_stft_t[:, 0, :, :],
            enh_stft_t[:, 1, :, :],
        ).transpose(-1, -2)

        enh_wav = torch.istft(
            enh_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            length=target_len,
        )

        clean_out = enh_wav.squeeze(0).cpu().numpy().astype(np.float32)
        return self._apply_post_processing(clean_out, raw_ref, is_speech=is_speech)

    def _streaming_istft_ola(self, enh_stft_t: torch.Tensor) -> np.ndarray:
        """
        Synthesize time-domain frames from enhanced STFT [1, 2, T, n_bins] using
        continuous overlap-add across calls. Returns T * hop_length ready samples
        and updates _ola_buf / _ola_norm_buf with the trailing n_overlap samples.
        """
        n_frames = enh_stft_t.shape[2]
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)

        enh_complex = torch.complex(
            enh_stft_t[0, 0, :, :],
            enh_stft_t[0, 1, :, :],
        )  # [T, n_bins]
        frames = (
            torch.fft.irfft(enh_complex, n=self.n_fft, dim=-1) * self.window
        ).cpu().numpy().astype(np.float32)  # [T, n_fft]

        ready_len = n_frames * self.hop_length
        ola_len = ready_len + self.n_overlap
        ola = np.zeros(ola_len, dtype=np.float32)
        ola_norm = np.zeros(ola_len, dtype=np.float32)

        if self.n_overlap > 0:
            ola[: self.n_overlap] = self._ola_buf
            ola_norm[: self.n_overlap] = self._ola_norm_buf

        hop = self.hop_length
        n_fft = self.n_fft
        win_sq = self._window_sq_np
        for i in range(n_frames):
            start = i * hop
            end = start + n_fft
            ola[start:end] += frames[i]
            ola_norm[start:end] += win_sq

        if self.n_overlap > 0:
            self._ola_buf = ola[ready_len:].copy()
            self._ola_norm_buf = ola_norm[ready_len:].copy()

        ready = ola[:ready_len]
        norm = ola_norm[:ready_len]
        valid = norm > 1e-8
        ready[valid] /= norm[valid]
        return ready

    def enhance_chunk(
        self,
        chunk: np.ndarray,
        is_speech: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Enhance a streaming audio chunk (e.g., 0.5s = 8,000 samples @ 16 kHz) using
        continuous STFT/iSTFT overlap-add buffering across chunk boundaries.

        Preserves exact 1-to-1 output length (len(out) == len(chunk)) with a fixed
        algorithmic delay of self.streaming_delay_samples (512 samples = 32 ms @ 16 kHz).
        Directly drop-in compatible with run_dsp.py streaming loop.
        """
        if chunk.ndim > 1:
            chunk = chunk[0, :] if chunk.shape[0] < chunk.shape[1] else chunk[:, 0]

        target_len = len(chunk)
        if target_len == 0:
            return np.zeros(0, dtype=np.float32)

        raw_chunk = chunk.astype(np.float32)
        self._in_buf = np.concatenate((self._in_buf, raw_chunk))
        self._ref_buf = np.concatenate((self._ref_buf, raw_chunk))

        if len(self._in_buf) >= self.n_fft:
            n_frames = (len(self._in_buf) - self.n_fft) // self.hop_length + 1
            frame_span = (n_frames - 1) * self.hop_length + self.n_fft
            wav_t = torch.from_numpy(self._in_buf[:frame_span]).unsqueeze(0)

            spec = torch.stft(
                wav_t,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=False,
                return_complex=True,
            )
            stft = torch.stack([spec.real, spec.imag], dim=1).transpose(-1, -2)
            enh_stft_t = self._run_stft_onnx(stft)
            ready = self._streaming_istft_ola(enh_stft_t)

            self._in_buf = self._in_buf[n_frames * self.hop_length :]
            self._out_buf = np.concatenate((self._out_buf, ready))

        clean_out = self._out_buf[:target_len].copy()
        self._out_buf = self._out_buf[target_len:]

        aligned_ref = self._ref_buf[:target_len].copy()
        self._ref_buf = self._ref_buf[target_len:]

        return self._apply_post_processing(clean_out, aligned_ref, is_speech=is_speech)

    def flush(self, is_speech: Optional[bool] = None) -> np.ndarray:
        """
        Drain the remaining self.streaming_delay_samples (512 samples) buffered inside
        the streaming OLA pipeline by feeding trailing zeros.
        """
        return self.enhance_chunk(
            np.zeros(self.streaming_delay_samples, dtype=np.float32),
            is_speech=is_speech,
        )

    def enhance(self, audio: np.ndarray, sample_rate: Optional[int] = None) -> np.ndarray:
        """
        Enhance 1D audio array using continuous STFT/iSTFT overlap-add streamed
        in 32-frame blocks through the stateful ONNX model.
        """
        if audio.ndim > 1:
            audio = audio[0, :] if audio.shape[0] < audio.shape[1] else audio[:, 0]

        total_samples = len(audio)
        if total_samples == 0:
            return np.zeros(0, dtype=np.float32)

        if sample_rate is not None and sample_rate != self.sample_rate:
            import torchaudio

            wav_t = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
            resampled = torchaudio.functional.resample(
                wav_t, orig_freq=sample_rate, new_freq=self.sample_rate
            )
            audio = resampled.squeeze(0).numpy()
            total_samples = len(audio)

        self.reset_states()
        raw_audio = audio.astype(np.float32)
        wav_t = torch.from_numpy(raw_audio).unsqueeze(0)

        spec = torch.stft(
            wav_t,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        stft = torch.stack([spec.real, spec.imag], dim=1).transpose(-1, -2)

        frame_block = 32
        enh_blocks = [
            self._run_stft_onnx(stft[:, :, t : t + frame_block, :])
            for t in range(0, stft.shape[2], frame_block)
        ]
        enh_stft_full = torch.cat(enh_blocks, dim=2)
        return self._post_istft(enh_stft_full, total_samples, raw_audio)

    def enhance_file(
        self, input_path: Union[Path, str], output_path: Union[Path, str]
    ) -> Tuple[Path, float]:
        """
        Enhance a WAV file from disk in 0.5s streaming chunks and compute RTF.
        """
        in_p = Path(input_path).resolve()
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        audio, sr = sf.read(str(in_p), dtype="float32")
        duration = (audio.shape[0] if audio.ndim == 1 else audio.shape[1]) / sr

        t0 = time.perf_counter()
        clean = self.enhance(audio, sample_rate=sr)
        proc_time = time.perf_counter() - t0

        rtf = proc_time / max(1e-6, duration)
        sf.write(str(out_p), clean, self.sample_rate)

        return out_p, rtf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stateful 0.5s Chunk DuoFilter with Continuous Psychoacoustic Slope & Hybrid Denoiser"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(REPO_ROOT / "data" / "asr" / "sample_02.wav"),
        help="Input noisy wav file path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DENOISE_DIR / "audio" / "clean_duofilter_chunk_05s.wav"),
        help="Output enhanced wav file path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to duofilter_stateful.onnx",
    )
    parser.add_argument(
        "--atten-lim-db",
        type=float,
        default=10.0,
        help="Optional attenuation limit in dB (default: 10.0 dB)",
    )
    parser.add_argument(
        "--split-band-hz",
        type=float,
        default=None,
        help="Optional split-band frequency in Hz (default: None to disable)",
    )
    parser.add_argument(
        "--f-low",
        type=float,
        default=1000.0,
        help="Low frequency boundary in Hz for deep cleaning (default: 1000 Hz)",
    )
    parser.add_argument(
        "--f-high",
        type=float,
        default=3000.0,
        help="High frequency boundary in Hz for unmolested pass-through (default: 3000 Hz)",
    )
    parser.add_argument(
        "--atten-low-db",
        type=float,
        default=None,
        help="Attenuation limit below f_low in dB (default: 12.0 dB)",
    )
    parser.add_argument(
        "--dither-dbfs",
        type=float,
        default=None,
        help="Optional micro-dither floor in dBFS (default: None to disable)",
    )
    parser.add_argument(
        "--continuous-slope",
        dest="continuous_slope",
        action="store_true",
        help="Enable legacy continuous psychoacoustic slope gain floor",
    )
    parser.add_argument(
        "--no-continuous-slope",
        dest="continuous_slope",
        action="store_false",
        help="Disable continuous slope gain floor (default)",
    )
    parser.add_argument(
        "--snr-blend",
        dest="snr_blend",
        action="store_true",
        help="Enable soft-knee SNR dynamic blending",
    )
    parser.add_argument(
        "--no-snr-blend",
        dest="snr_blend",
        action="store_false",
        help="Disable soft-knee SNR dynamic blending (default)",
    )
    parser.set_defaults(continuous_slope=False, snr_blend=False)
    args = parser.parse_args()

    denoiser = DuoFilterStreamingDenoiser(
        model_path=args.model,
        atten_lim_db=args.atten_lim_db,
        split_band_hz=args.split_band_hz,
        continuous_slope=args.continuous_slope,
        f_low=args.f_low,
        f_high=args.f_high,
        atten_low_db=args.atten_low_db,
        dither_dbfs=args.dither_dbfs,
        enable_snr_blend=args.snr_blend,
    )
    out_file, rtf = denoiser.enhance_file(args.input, args.output)
    print(f"[Continuous Slope DuoFilter] Enhanced audio saved to: {out_file}")
    print(f"[Continuous Slope DuoFilter] Real-Time Factor (RTF): {rtf:.4f}")
