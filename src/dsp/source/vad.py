import numpy as np
import torch
import os

class SileroVAD:
    # Gate 1: Voice Activity Detection
    # Evaluates whether an incoming multi-channel chunk contains human speech
    def __init__(self, sample_rate=16000, threshold=0.5):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.window_size_samples = 512

        # Load lightweight Silero VAD pre-trained model (offline-first from local cache)
        cache_dir = os.path.expanduser('~/.cache/torch/hub/snakers4_silero-vad_master')
        if os.path.exists(cache_dir):
            self.model, _ = torch.hub.load(
                repo_or_dir=cache_dir,
                model='silero_vad',
                source='local',
                trust_repo=True,
            )
        else:
            self.model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-vad:master',
                model='silero_vad',
                force_reload=False,
                onnx=False,
                trust_repo=True,
                skip_validation=True,
            )
        self.model.eval()

    @staticmethod
    def select_reference_channel(audio_chunk: np.ndarray) -> np.ndarray:
        """
        Selects a healthy single-microphone reference channel from a multi-channel chunk.
        Picks the second-loudest channel by RMS (falling back to loudest if only 1 is active),
        preventing both dead-channel silence on Mic 0 and single-capsule touch spikes without
        introducing unaligned high-frequency phase cancellation.
        """
        if audio_chunk.ndim == 1:
            return audio_chunk
        if audio_chunk.shape[0] <= 1:
            return audio_chunk[0]

        channel_rms = np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2, axis=1))
        order = np.argsort(channel_rms)
        second_idx = int(order[-2])
        top_idx = int(order[-1])
        chosen_idx = second_idx if channel_rms[second_idx] > 1e-6 else top_idx
        return audio_chunk[chosen_idx]

    def is_speech_active(self, audio_chunk: np.ndarray) -> bool:
        # Gate 1 decision
        # audio_chunk: (num_mics, num_samples), float32 normalized [-1.0, 1.0]
        # Returns True if speech is active and False otherwise
        ref_audio = self.select_reference_channel(audio_chunk)

        # Convert to PyTorch tensor for Silero Model
        tensor_audio = torch.from_numpy(ref_audio).float()
        num_samples = len(tensor_audio)

        speech_probs = []
        for start in range(0, num_samples - self.window_size_samples + 1, self.window_size_samples):
            window = tensor_audio[start : start + self.window_size_samples]
            with torch.no_grad():
                speech_prob = self.model(window, self.sample_rate).item()
            speech_probs.append(speech_prob)

        if not speech_probs:
            return False

        # Consider chunk active if at least 3 windows (~96ms) exceed threshold,
        # or average speech probability across the chunk exceeds threshold.
        active_windows = sum(1 for p in speech_probs if p >= self.threshold)
        is_active = (active_windows >= 3) or (float(np.mean(speech_probs)) >= self.threshold)

        if not is_active:
            try:
                self.model.reset_states()
            except Exception:
                pass

        return is_active
