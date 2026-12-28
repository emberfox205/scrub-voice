from typing import Optional, Tuple, List
import numpy as np
from scipy.signal import find_peaks

from .circuit_framing_config import CircularMicrophoneArray, AudioFramingConfig


class SRPLocalizer:
    """
    Steered Response Power with Phase Transform and CLEAN Deflation (SRP-CLEAN).
    Module 2 in the DSP pipeline:
    - Multi-speaker acoustic source localization using dynamic spatial deflation.
    - Iteratively resolves up to M - 1 active speakers without mutual side-lobe masking.
    - Dynamically halts when the residual spatial power field drops below par_threshold.
    """
    def __init__(
        self,
        geometry: Optional[CircularMicrophoneArray] = None,
        framing: Optional[AudioFramingConfig] = None,
        freq_range: Tuple[float, float] = (100.0, 3500.0),
        par_threshold: float = 1.15,
        tolerance_deg: float = 15.0,
        max_sources: Optional[int] = None,
        coherence_threshold: float = 0.50,
        frame_ref_percentile: float = 90.0,
    ):
        self.geometry = geometry or CircularMicrophoneArray()
        self.framing = framing or AudioFramingConfig()

        self.freq_range = freq_range
        self.par_threshold = par_threshold
        self.tolerance_deg = tolerance_deg
        self.coherence_threshold = coherence_threshold
        self.frame_ref_percentile = frame_ref_percentile

        # An array of M microphones has at most M - 1 spatial degrees of freedom
        self.max_sources = max_sources if max_sources is not None else (self.geometry.num_mics - 1)

        # 360-degree search grid (1-degree resolution)
        self.angles_deg = np.arange(0, 360, 1)

        # Precompute STFT frequency bins
        freqs = np.fft.rfftfreq(self.framing.frame_size, 1.0 / self.framing.sample_rate)
        self.loc_mask = (freqs >= self.freq_range[0]) & (freqs <= self.freq_range[1])
        self.freqs_loc = freqs[self.loc_mask]

        # Precomputed steering phase tensor: Shape (360, num_mics, num_freqs_loc)
        self.steering_phase = self.geometry.compute_steering_phases(self.angles_deg, self.freqs_loc)

        # Hann window for STFT frames
        self.window = np.hanning(self.framing.frame_size).astype(np.float32)

    def _compute_stft_tensor(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Computes multi-channel STFT tensor for human speech band (100 - 3500 Hz).
        Returns:
            X: Complex tensor of shape (num_frames, num_mics, num_freqs_loc)
        """
        num_samples = audio_chunk.shape[1]
        num_frames = max(0, 1 + (num_samples - self.framing.frame_size) // self.framing.hop_size)
        if num_frames == 0:
            return np.zeros((0, self.geometry.num_mics, len(self.freqs_loc)), dtype=np.complex64)

        X = np.zeros((num_frames, self.geometry.num_mics, len(self.freqs_loc)), dtype=np.complex64)
        for frame_idx in range(num_frames):
            start = frame_idx * self.framing.hop_size
            frame = audio_chunk[:, start : start + self.framing.frame_size] * self.window
            X[frame_idx] = np.fft.rfft(frame, axis=1)[:, self.loc_mask]

        return X

    def _srp_from_stft(self, X: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Computes 360-degree steered response power directly from STFT tensor.
        Returns:
            norm_power: 1D array of shape (360,) normalized to [0.0, 1.0]
            par: Peak-to-Average Ratio (PAR)
        """
        num_frames = X.shape[0]
        if num_frames == 0:
            return np.zeros(len(self.angles_deg), dtype=np.float32), 0.0, 0.0

        # PHAT whitening preserves sharp TDOA across frequencies; frame RMS weighting
        # prevents silent pauses from overpowering short bursts while P90 reference
        # resists single-frame impulsive clanks.
        X_phat = X / (np.abs(X) + 1e-12)
        frame_rms = np.sqrt(np.mean(np.abs(X) ** 2, axis=(1, 2)))
        ref_rms = float(np.percentile(frame_rms, self.frame_ref_percentile))
        if ref_rms <= 1e-12:
            return np.zeros(len(self.angles_deg), dtype=np.float32), 0.0, 0.0
        frame_weights = np.clip(frame_rms / ref_rms, 0.0, 1.0) ** 1.5

        # Steer across 360 degrees and compute weighted spatial power per active frame
        power_360 = np.zeros(len(self.angles_deg), dtype=np.float32)

        for t in range(num_frames):
            Y = np.sum(self.steering_phase * X_phat[t, None, :, :], axis=1)     # (360, num_freqs_loc)
            power_360 += frame_weights[t] * np.sum(np.abs(Y) ** 2, axis=1)

        power_360 /= float(np.sum(frame_weights)) + 1e-12
        
        min_p = np.min(power_360)
        max_p = np.max(power_360)
        mean_p = np.mean(power_360)
        par = max_p / (mean_p + 1e-12)
        norm_power = (power_360 - min_p) / (max_p - min_p + 1e-12)

        return norm_power, float(par), float(max_p)

    @staticmethod
    def _circular_dist_deg(angle_a: float, angle_b: float) -> float:
        """Shortest angular distance in degrees on a 360-degree circle."""
        diff = abs(angle_a - angle_b)
        return min(diff, 360.0 - diff)

    @staticmethod
    def _spectral_coherence(beam_a: np.ndarray, beam_b: np.ndarray) -> float:
        """Energy-weighted temporal coherence in [0, 1] across STFT frequency bins."""
        if beam_a.shape[0] < 2:
            return 0.0
        cross_per_freq = np.abs(np.sum(np.conj(beam_a) * beam_b, axis=0))
        energy_a = np.sum(np.abs(beam_a) ** 2, axis=0)
        energy_b = np.sum(np.abs(beam_b) ** 2, axis=0)
        denom = float(np.sum(np.sqrt(energy_a * energy_b))) + 1e-12
        return float(np.sum(cross_per_freq) / denom)

    def _is_mirror_ghost(
        self,
        cand_angle: float,
        cand_beam: np.ndarray,
        detected_angles: List[float],
        detected_beams: List[np.ndarray],
        max_frame_lag: int = 2,
    ) -> bool:
        """Checks if an opposite (~180 deg) candidate matches a prior source across short lags."""
        num_frames = cand_beam.shape[0]
        for prev_angle, prev_beam in zip(detected_angles, detected_beams):
            if abs(self._circular_dist_deg(cand_angle, prev_angle) - 180.0) < self.tolerance_deg:
                if self._spectral_coherence(prev_beam, cand_beam) >= self.coherence_threshold:
                    return True
                # Check both echo directions (0-32 ms) in case wall reflection preceded direct wave
                for lag in range(1, max_frame_lag + 1):
                    if num_frames - lag < 2:
                        break
                    if (
                        self._spectral_coherence(prev_beam[: num_frames - lag], cand_beam[lag:]) >= self.coherence_threshold
                        or self._spectral_coherence(cand_beam[: num_frames - lag], prev_beam[lag:]) >= self.coherence_threshold
                    ):
                        return True
        return False

    def localize(self, audio_chunk: np.ndarray) -> Tuple[List[float], np.ndarray]:
        """
        Localizes active sound sources using pure frequency-domain SRP-CLEAN deflation.
        Args:
            audio_chunk: Multi-channel audio array of shape (num_mics, num_samples)
        Returns:
            detected_angles: List of resolved speaker azimuth angles in degrees
            pass1_power: Initial spatial power map (0° - 359°) for visualization
        """
        if audio_chunk.ndim != 2 or audio_chunk.shape[0] != self.geometry.num_mics:
            raise ValueError(
                f"Expected audio_chunk of shape ({self.geometry.num_mics}, num_samples), "
                f"got {audio_chunk.shape}"
            )

        if audio_chunk.shape[1] < self.framing.frame_size:
            return [], np.zeros(len(self.angles_deg), dtype=np.float32)

        # Compute multi-channel STFT exactly ONCE
        X = self._compute_stft_tensor(audio_chunk)

        detected_angles: List[float] = []
        detected_beams: List[np.ndarray] = []
        pass1_power: Optional[np.ndarray] = None
        pass1_max = 0.0
        # Hard-cap total deflation passes to protect real-time Pi 4 latency budgets
        max_passes = self.max_sources + 1

        # Dynamic Spatial Deflation Loop
        for _ in range(max_passes):
            if len(detected_angles) >= self.max_sources:
                break
            norm_power, par, max_p = self._srp_from_stft(X)

            if pass1_power is None:
                pass1_power = norm_power.copy()
                pass1_max = max_p

                # Stop if residual field is flat (diffuse noise / reverberant echo)
                if par < self.par_threshold:
                    break
            else:
                # Stop if residual power drops below 25% of Pass 1 or PAR is flat
                if max_p < 0.25 * pass1_max or par < self.par_threshold + 0.15:
                    break

            # Find the dominant direction in the current sound field
            dom_idx = int(np.argmax(norm_power))
            dom_angle = float(self.angles_deg[dom_idx])

            # Collision Check: If the strongest signal falls into an already
            #    detected speaker (< tolerance_deg), all genuine sources are resolved!
            if any(self._circular_dist_deg(dom_angle, a) < self.tolerance_deg for a in detected_angles):
                break

            if pass1_power[dom_idx] < 0.35:
                break

            steer_dom = self.steering_phase[dom_idx]
            beam = np.mean(steer_dom[None, :, :] * X, axis=1)

            # Spatial Nulling via Empirical Relative Transfer Function (RTF) projection.
            # Eliminates capsule gain mismatch and multipath sidelobes; falls back to
            # fixed plane-wave steering when < 4 frames are available.
            if X.shape[0] >= 4:
                beam_energy = np.sum(np.abs(beam) ** 2, axis=0)[None, :] + 1e-12
                spatial_coupling = np.sum(X * np.conj(beam)[:, None, :], axis=0) / beam_energy
                X = X - beam[:, None, :] * spatial_coupling[None, :, :]
            else:
                X = X - beam[:, None, :] * np.conj(steer_dom)[None, :, :]

            # Reject coherent 180-deg mirror lobes without blocking independent opposite talkers
            if self._is_mirror_ghost(dom_angle, beam, detected_angles, detected_beams):
                continue

            detected_angles.append(round(dom_angle, 1))
            detected_beams.append(beam)

        return detected_angles, pass1_power if pass1_power is not None else np.zeros(len(self.angles_deg), dtype=np.float32)
    


            



        