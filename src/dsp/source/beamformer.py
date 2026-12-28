from typing import Dict, Optional, List, Union
import numpy as np

from .circuit_framing_config import CircularMicrophoneArray, AudioFramingConfig


class DASBeamformer:
    """
    Delay-and-Sum (DAS) Beamformer with Competitive Spatial Masking.
    Module 3 in the DSP pipeline:
    - Single speaker (K=1): Steers constructive interference toward target angle and
      applies a phase-aligned variance Soft Wiener post-filter against diffuse noise.
    - Multiple speakers (K>=2): Applies Soft Wiener Masking in the STFT domain
      to eliminate acoustic cross-talk between overlapping talkers.
    - Inter-chunk state: Smooths mask gains continuously across chunk boundaries.
    """
    def __init__(
        self,
        geometry: Optional[CircularMicrophoneArray] = None,
        framing: Optional[AudioFramingConfig] = None,
        single_alpha: float = 1.0,
        single_alpha_high: float = 0.25,
        single_taper_low_hz: float = 2500.0,
        single_taper_high_hz: float = 4000.0,
        gain_smoothing_alpha: float = 0.30,
        track_tolerance_deg: float = 15.0,
    ):
        self.geometry = geometry or CircularMicrophoneArray()
        self.framing = framing or AudioFramingConfig()
        self.single_alpha = single_alpha
        self.single_alpha_high = single_alpha_high
        self.single_taper_low_hz = single_taper_low_hz
        self.single_taper_high_hz = single_taper_high_hz
        self.gain_smoothing_alpha = gain_smoothing_alpha
        self.track_tolerance_deg = track_tolerance_deg
        self._prev_gains: Dict[float, np.ndarray] = {}

        # -------------------------------------------------------------
        # 1. Full-Band Frequency Grid (0 Hz to Nyquist 8000 Hz)
        # 512 frame_size -> 257 frequency bins
        # -------------------------------------------------------------
        self.freqs = np.fft.rfftfreq(self.framing.frame_size, 1.0 / self.framing.sample_rate)
        self.num_freqs = len(self.freqs)
        self._single_alpha_curve = self._build_single_alpha_curve()

        # 360-degree discrete grid [0°, 1°, ..., 359°]
        self.grid_angles_deg = np.arange(0, 360, 1)

        # -------------------------------------------------------------
        # 2. Precompute Full-Band Steering Weights Tensor
        # Shape: (360, num_mics, num_freqs) complex64 
        # -----------------------------------------------------------------
        steering = self.geometry.compute_steering_phases(self.grid_angles_deg, self.freqs)

        # Complex weights with 1/M normalization
        self.steering_weights_360 = ((1.0 / self.geometry.num_mics) * steering).astype(np.complex64)

        # -----------------------------------------------------------------
        # 3. Hann Window for STFT analysis and iSTFT overlap-add synthesis
        # -----------------------------------------------------------------
        self.window = np.hanning(self.framing.frame_size).astype(np.float32)

    def _build_single_alpha_curve(self) -> np.ndarray:
        """Builds a smooth cosine taper protecting high-frequency consonants at K=1."""
        if self.single_taper_high_hz <= self.single_taper_low_hz:
            return np.full((1, self.num_freqs, 1), self.single_alpha, dtype=np.float32)

        curve = np.full(self.num_freqs, self.single_alpha_high, dtype=np.float32)
        curve[self.freqs <= self.single_taper_low_hz] = self.single_alpha
        trans = (self.freqs > self.single_taper_low_hz) & (self.freqs < self.single_taper_high_hz)
        if np.any(trans):
            phase = (self.freqs[trans] - self.single_taper_low_hz) / (
                self.single_taper_high_hz - self.single_taper_low_hz
            )
            curve[trans] = self.single_alpha_high + (
                self.single_alpha - self.single_alpha_high
            ) * 0.5 * (1.0 + np.cos(np.pi * phase))
        return curve[None, :, None]

    def reset_state(self) -> None:
        """Clears cached inter-chunk Wiener gain history."""
        self._prev_gains.clear()

    def beamform_detached(self, audio_chunk: np.ndarray, target_angle: float) -> np.ndarray:
        """Steer one beam at an out-of-order chunk (e.g. pre-roll of an earlier frame)
        without touching the live inter-chunk gain history of the running tracks."""
        saved = {a: g.copy() for a, g in self._prev_gains.items()}
        try:
            return self.beamform(audio_chunk, target_angles=float(target_angle))
        finally:
            self._prev_gains = saved

    @staticmethod
    def _circular_dist_deg(angle_a: float, angle_b: float) -> float:
        diff = abs(angle_a - angle_b)
        return min(diff, 360.0 - diff)

    @staticmethod
    def _compute_multi_target_gain(
        Y_stft: np.ndarray,
        alpha: float = 1.3,
        floor: float = 0.10,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """Computes Soft Wiener gain tensor (num_targets, num_freqs, num_frames) for K >= 2."""
        num_targets = Y_stft.shape[0]
        beam_power = np.abs(Y_stft) ** 2
        total_power = np.sum(beam_power, axis=0, keepdims=True)
        p_interf = total_power - beam_power
        alpha_eff = alpha / max(1, num_targets - 1)
        wiener_gain = beam_power / (beam_power + alpha_eff * p_interf + eps)
        return np.clip(wiener_gain, floor, 1.0).astype(np.float32)

    def _compute_single_target_gain(
        self,
        Y_stft: np.ndarray,
        input_power: np.ndarray,
        floor: float = 0.10,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """Computes diffuse-noise Soft Wiener gain for K = 1 from per-mic vs DAS power."""
        beam_power = np.abs(Y_stft) ** 2
        num_mics = self.geometry.num_mics
        if num_mics <= 1:
            return np.ones_like(beam_power, dtype=np.float32)
        p_noise = np.maximum(0.0, (num_mics / (num_mics - 1.0)) * (input_power - beam_power))
        wiener_gain = beam_power / (beam_power + self._single_alpha_curve * p_noise + eps)
        return np.clip(wiener_gain, floor, 1.0).astype(np.float32)

    def _smooth_gains(
        self,
        raw_gains: np.ndarray,
        angles_list: List[float],
        floor: float = 0.10,
    ) -> np.ndarray:
        """Applies cross-chunk frame-by-frame EMA smoothing and prunes inactive tracks."""
        beta = float(self.gain_smoothing_alpha)
        next_prev_gains: Dict[float, np.ndarray] = {}

        if beta >= 1.0 or raw_gains.shape[2] == 0:
            if raw_gains.shape[2] > 0:
                for k, ang in enumerate(angles_list):
                    next_prev_gains[ang] = raw_gains[k, :, -1].copy()
            self._prev_gains = next_prev_gains
            return raw_gains

        smoothed = np.empty_like(raw_gains, dtype=np.float32)
        for k, ang in enumerate(angles_list):
            matched_key = min(
                (a for a in self._prev_gains if self._circular_dist_deg(ang, a) <= self.track_tolerance_deg),
                key=lambda a: self._circular_dist_deg(ang, a),
                default=None,
            )
            cur = self._prev_gains.pop(matched_key) if matched_key is not None else raw_gains[k, :, 0].copy()
            for frame_idx in range(raw_gains.shape[2]):
                cur = (1.0 - beta) * cur + beta * raw_gains[k, :, frame_idx]
                smoothed[k, :, frame_idx] = cur
            smoothed[k] = np.clip(smoothed[k], floor, 1.0)
            next_prev_gains[ang] = smoothed[k, :, -1].copy()

        self._prev_gains = next_prev_gains
        return smoothed

    def wiener_mask(
        self,
        Y_stft: np.ndarray,
        alpha: float = 1.3,
        floor: float = 0.10,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """
        Applies Multi-Beam Soft Wiener Masking to eliminate cross-talk between multiple speakers.
        Args:
            Y_stft: Complex STFT tensor of shape (num_targets, num_freqs, num_frames)
            alpha: Over-subtraction aggressiveness (1.0 to 1.5)
            floor: Safety attenuation floor (0.10 = max -20 dB suppression)
            eps: Epsilon to prevent division by zero
        Returns:
            Masked complex STFT tensor of shape (num_targets, num_freqs, num_frames)
        """
        wiener_gain = self._compute_multi_target_gain(Y_stft, alpha=alpha, floor=floor, eps=eps)
        Y_stft *= wiener_gain
        return Y_stft

    def beamform(
        self, 
        audio_chunk: np.ndarray, 
        target_angles: Union[float, List[float]],
        apply_wiener_mask: bool = True,
        ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Steers beam(s) towards one or more target angles.
        - If target_angles is a float (e.g. 180.0): returns 1D array of shape (num_samples,).
        - If target_angles is a list (e.g. [60.0, 180.0]): returns List[1D array] with
          Soft Wiener cross-talk suppression applied between competing talkers
        """
        # 1. Normalize input to list and remember if input was single float
        is_single = isinstance(target_angles, (int, float))
        if is_single:
            angles_list = [float(target_angles)]
        else:
            angles_list = [float(a) for a in target_angles]
        if not angles_list:
            return []
        
        # 2. Input Validation
        if audio_chunk.ndim != 2 or audio_chunk.shape[0] != self.geometry.num_mics:
            raise ValueError(
                f"Expected audio_chunk of shape ({self.geometry.num_mics}, num_samples), "
                f"got {audio_chunk.shape}"                
            )       

        num_targets = len(angles_list)
        num_samples = audio_chunk.shape[1]

        if num_samples < self.framing.frame_size:
            zeros = np.zeros(num_samples, dtype=np.float32)
            return zeros if is_single else [zeros for _ in range(num_targets)]

        # -------------------------------------------------------------
        # Center-Padding: Symmetrically pad boundaries (similar to PyTorch center=True)
        # Guarantees all original samples fall inside the flat COLA reconstruction zone,
        # eliminating the 64-sample silence gap and boundary fading.
        # -------------------------------------------------------------
        pad_left = self.framing.frame_size // 2  # 256 samples
        rem = (pad_left + num_samples - self.framing.frame_size) % self.framing.hop_size
        pad_right = (self.framing.hop_size - rem) % self.framing.hop_size + (self.framing.frame_size // 2)
        padded_chunk = np.pad(audio_chunk, ((0, 0), (pad_left, pad_right)), mode="reflect")
        num_frames = 1 + (padded_chunk.shape[1] - self.framing.frame_size) // self.framing.hop_size

        # 3. Steering weights Retrieval for target angle (num_targets, num_mics, num_freqs)
        target_indices = [int(round(ang)) % 360 for ang in angles_list]
        weights = self.steering_weights_360[target_indices]      # Shape: (num_targets, 6, 257)

        # 4. Multi-Beam STFT Tensor: Shape (num_targets, num_freqs, num_frames)
        Y_stft = np.zeros((num_targets, self.num_freqs, num_frames), dtype=np.complex64)
        input_power = np.zeros((1, self.num_freqs, num_frames), dtype=np.float32) if num_targets == 1 else None

        for frame_idx in range(num_frames):
            start = frame_idx * self.framing.hop_size
            frame = padded_chunk[:, start : start + self.framing.frame_size] * self.window

            # Multi-channel FFT: Shape (num_mics, num_freqs)
            X = np.fft.rfft(frame, axis=1)

            # Delay-and-Sum across microphones for all targets simultaneously
            # weights: (K, 6, 257), X: (1, 6, 257) -> sum over mic axis (axis=1) -> (K, 257)
            Y_stft[:, :, frame_idx] = np.sum(weights * X[None, :, :], axis=1)
            if input_power is not None:
                input_power[0, :, frame_idx] = np.mean(np.abs(X) ** 2, axis=0)

        # -------------------------------------------------------------
        # 5. Soft Wiener Masking + Inter-Chunk Gain Smoothing
        # Runs for both K=1 (diffuse post-filter) and K>=2 (cross-talk mask)
        # -------------------------------------------------------------
        if apply_wiener_mask:
            if num_targets == 1 and input_power is not None:
                raw_gains = self._compute_single_target_gain(Y_stft, input_power)
            else:
                raw_gains = self._compute_multi_target_gain(Y_stft)
            smoothed_gains = self._smooth_gains(raw_gains, angles_list)
            Y_stft *= smoothed_gains

        # -------------------------------------------------------------
        # 6. Overlap-Add (OLA) Synthesis via iSTFT
        # -------------------------------------------------------------
        output_len = (num_frames - 1) * self.framing.hop_size + self.framing.frame_size
        separated_audio = np.zeros((num_targets, output_len), dtype=np.float32)
        window_sum = np.zeros(output_len, dtype=np.float32)

        for frame_idx in range(num_frames):
            start = frame_idx * self.framing.hop_size

            # iSTFT across all targets: Shape (num_targets, frame_size)
            time_frames = np.fft.irfft(Y_stft[:, :, frame_idx], n=self.framing.frame_size, axis=1)
            separated_audio[:, start : start + self.framing.frame_size] += time_frames * self.window[None, :]
            window_sum[start : start + self.framing.frame_size] += self.window ** 2

        # Safe window normalization
        safe_window_sum = np.maximum(window_sum, 0.1 * np.max(window_sum))
        separated_audio /= safe_window_sum[None, :]

        # 7. Extract exact original chunk (guaranteed 100% non-zero, COLA preserved)
        out = separated_audio[:, pad_left : pad_left + num_samples]
    
        # If user passed a single float, return a single array; else return the list
        return out[0] if is_single else list(out)
 

