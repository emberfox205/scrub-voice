"""Standalone live TSE runner (Pi 4): VAD -> SRP-CLEAN -> DAS -> ECAPA doctor gate.

Prints per-chunk telemetry and, on Ctrl+C, saves the raw reference channel and
the audio verified as the enrolled doctor. It does not feed ASR; the
supervisor path (`run_dsp.py --doctor-gate`) uses the same gate for that.

Recordings are staged in RAM (/dev/shm on Linux) and copied to
data/dsp/output/ once at shutdown, as 16-bit PCM.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# Dynamic path resolution
SOURCE_DIR = Path(__file__).resolve().parent
DSP_DIR = SOURCE_DIR.parent
SRC_DIR = DSP_DIR.parent
REPO_ROOT = SRC_DIR.parent

if str(DSP_DIR) not in sys.path:
    sys.path.insert(0, str(DSP_DIR))

from source.audio_streamer import AudioStreamer
from source.beamformer import DASBeamformer
from source.circuit_framing_config import AudioFramingConfig, CircularMicrophoneArray
from source.enroll_doctor import DoctorEnroller
from source.localizer import SRPLocalizer
from source.speaker_verifier import SpeakerVerifier
from source.target_speaker_gate import TargetSpeakerGate
from source.vad import SileroVAD

# Hardware & Pipeline Constants
DEVICE = "plughw:seeed8micvoicec,0"  # ReSpeaker 6-Mic array on Raspberry Pi
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5                 # 500ms chunks (8000 samples)
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)

MAX_TTL_FRAMES = 4      # a track survives 4 chunks (2 s) without a matching DOA
TOLERANCE_DEG = 15.0    # DOA estimates closer than this belong to the same track
MAX_SOURCES = 3         # cap SRP-CLEAN / beamformer / ECAPA load per chunk
MAX_ECAPA_PER_FRAME = 1 # 2 ECAPA runs in one chunk overrun the 500 ms ALSA budget

VERIFICATION_WINDOW_SEC = 1.5
VERIFICATION_CHUNKS = int(VERIFICATION_WINDOW_SEC / CHUNK_DURATION)  # 3 chunks

DOCTOR_PROFILE_PATH = DSP_DIR / "models" / "ecapa_tdnn" / "doctor_profile.npy"
OUTPUT_DIR = REPO_ROOT / "data" / "dsp" / "output"
RAM_STAGING_ROOT = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())


def initialize_system():
    """Load and warm every DSP model before ALSA opens, so the first chunk is not slow."""
    print("=" * 70)
    dummy_multi = np.zeros((6, CHUNK_SAMPLES), dtype=np.float32)

    print("[1/4] Initializing Silero VAD (Gate 1)...")
    vad = SileroVAD(sample_rate=SAMPLE_RATE, threshold=0.50)
    _ = vad.is_speech_active(dummy_multi)
    print("   ✓ Silero VAD ready & warmed up.")

    geometry = CircularMicrophoneArray()
    framing = AudioFramingConfig(sample_rate=SAMPLE_RATE)

    print("[2/4] Initializing SRP-CLEAN Localizer (Gate 2)...")
    localizer = SRPLocalizer(
        geometry=geometry,
        framing=framing,
        par_threshold=1.15,
        tolerance_deg=TOLERANCE_DEG,
        max_sources=MAX_SOURCES,
    )
    _ = localizer.localize(dummy_multi)
    print(f"   ✓ SRP-CLEAN Localizer ready (max {MAX_SOURCES} sources, mirror guard on).")

    print("[3/4] Initializing DAS Beamformer + post-filter (Module 3)...")
    beamformer = DASBeamformer(geometry=geometry, framing=framing, track_tolerance_deg=TOLERANCE_DEG)
    _ = beamformer.beamform(dummy_multi, target_angles=0.0)
    beamformer.reset_state()
    print("   ✓ DAS Beamformer ready (single-target diffuse post-filter, gain smoothing).")

    print("[4/4] Warming up ECAPA-TDNN Speaker Verifier (Gate 4)...")
    verifier = SpeakerVerifier(sample_rate=SAMPLE_RATE, similarity_threshold=0.40)
    _ = verifier.extract_embedding(np.zeros(CHUNK_SAMPLES, dtype=np.float32))
    print("   ✓ Speaker Verifier ready (ONNX CPU session warm).")

    print("=" * 70)
    print("All 4 DSP stages hot in RAM. Ready for audio stream.")
    print("=" * 70)
    return vad, localizer, beamformer, verifier


def get_or_enroll_doctor(streamer: AudioStreamer, vad: SileroVAD, verifier: SpeakerVerifier) -> np.ndarray:
    """Load doctor_profile.npy, or enroll on the open stream if it is missing."""
    if DOCTOR_PROFILE_PATH.exists():
        print(f"Loading Doctor profile from: {DOCTOR_PROFILE_PATH}")
        doctor_embedding = DoctorEnroller.load_profile(DOCTOR_PROFILE_PATH)
        print("   ✓ Doctor profile loaded into RAM successfully.")
        return doctor_embedding

    print("\nNo Doctor profile found on disk!")
    print("Starting live enrollment on active audio stream...")
    enroller = DoctorEnroller(verifier=verifier, vad=vad, sample_rate=SAMPLE_RATE, target_speech_sec=3.5)
    doctor_embedding = enroller.enroll_from_stream(streamer)
    DoctorEnroller.save_profile(doctor_embedding, DOCTOR_PROFILE_PATH)
    print("   ✓ Doctor enrolled and profile persisted to disk.\n")
    return doctor_embedding


class _RamWavWriter:
    """Append 16-bit PCM to a WAV in RAM; copy it to persistent storage on close."""

    def __init__(self, name: str, staging_dir: Path):
        self.ram_path = staging_dir / name
        self._file = sf.SoundFile(
            str(self.ram_path), mode="w", samplerate=SAMPLE_RATE, channels=1, subtype="PCM_16"
        )
        self.samples = 0

    def write(self, audio: np.ndarray) -> None:
        self._file.write(np.clip(audio, -1.0, 1.0).astype(np.float32))
        self.samples += len(audio)

    def finalize(self, dest_dir: Path) -> Path | None:
        self._file.close()
        if self.samples == 0:
            self.ram_path.unlink(missing_ok=True)
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / self.ram_path.name
        shutil.move(str(self.ram_path), str(dest))
        return dest


def run_live_pipeline():
    vad, localizer, beamformer, verifier = initialize_system()

    staging_dir = Path(tempfile.mkdtemp(prefix="scrub_tse_", dir=RAM_STAGING_ROOT))
    raw_wav = _RamWavWriter("live_raw.wav", staging_dir)
    doctor_wav = _RamWavWriter("live_target_doctor.wav", staging_dir)

    print("\n" + "=" * 80)
    print("TARGET SPEAKER EXTRACTION (TSE) PIPELINE ACTIVE (0.5s Chunks)")
    print(f"Recording staged in RAM: {staging_dir}")
    print("=" * 80 + "\n")

    frame_count = 0
    try:
        with AudioStreamer(device=DEVICE, sample_rate=SAMPLE_RATE, chunk_duration=CHUNK_DURATION) as streamer:
            _ = streamer.read_chunk()  # discard ADC power-on transient

            doctor_embedding = get_or_enroll_doctor(streamer, vad, verifier)
            gate = TargetSpeakerGate(
                verifier=verifier,
                doctor_embedding=doctor_embedding,
                max_tracks=MAX_SOURCES,
                max_ttl_frames=MAX_TTL_FRAMES,
                tolerance_deg=TOLERANCE_DEG,
                verification_chunks=VERIFICATION_CHUNKS,
                max_ecapa_per_frame=MAX_ECAPA_PER_FRAME,
            )
            beamformer.reset_state()
            last_written_frame = 0  # a reflection track can verify the same speech again

            while True:
                chunk = streamer.read_chunk()
                frame_count += 1
                timestamp = time.strftime("%H:%M:%S")

                peak_amp = int(np.max(np.abs(chunk)) * 32768)
                bars = min(int(peak_amp / 600), 12)
                meter = "█" * bars + "░" * (12 - bars)

                # Gate 1: VAD
                t0 = time.perf_counter()
                is_speech = vad.is_speech_active(chunk)
                vad_ms = (time.perf_counter() - t0) * 1000

                if not is_speech:
                    gate.decay()
                    print(
                        f"[{timestamp}] #{frame_count:04d} | Peak: {peak_amp:5d} [{meter}] | "
                        f"VAD: SILENCE ({vad_ms:4.1f}ms) ──► Gate 1 ABORT"
                    )
                    continue

                # Gate 2: SRP-CLEAN DOA + track association
                t0 = time.perf_counter()
                detected_angles, _ = localizer.localize(chunk)
                loc_ms = (time.perf_counter() - t0) * 1000
                angles = gate.update(detected_angles)
                if not angles:
                    continue

                # Module 3: DAS + post-filter, one stream per track
                t0 = time.perf_counter()
                streams = beamformer.beamform(chunk, target_angles=angles)
                beam_ms = (time.perf_counter() - t0) * 1000

                raw_wav.write(vad.select_reference_channel(chunk))

                # Gate 4: ECAPA (1.5 s windows, at most MAX_ECAPA_PER_FRAME per chunk)
                t0 = time.perf_counter()
                results = gate.push(angles, streams)
                veri_ms = (time.perf_counter() - t0) * 1000 if results else 0.0
                for r in results:
                    if r.is_doctor:
                        for frame, block in zip(r.frames, r.audio):
                            if frame > last_written_frame:
                                doctor_wav.write(block)
                        last_written_frame = max(last_written_frame, r.frames[-1])
                        print(
                            f"[{timestamp}] DOCTOR at {r.angle:.0f}° "
                            f"(Score: {r.score:.3f} >= {verifier.threshold}) ──► 1.5s Audio Extracted"
                        )
                    else:
                        print(
                            f"[{timestamp}] AUXILIARY at {r.angle:.0f}° "
                            f"(Score: {r.score:.3f} < {verifier.threshold}) ──► Suppressed"
                        )

                doc_angle = gate.doctor_angle
                doc_status = f"{doc_angle:.0f}°" if doc_angle is not None else "Listening..."
                total_ms = vad_ms + loc_ms + beam_ms + veri_ms
                angles_str = ", ".join(f"{a:.0f}°" for a in angles)
                print(
                    f"[{timestamp}] #{frame_count:04d} | Peak: {peak_amp:5d} [{meter}] | "
                    f"LOC: [{angles_str}] ({loc_ms:4.1f}ms) | "
                    f"BEAM: {len(streams)} stream(s) ({beam_ms:4.1f}ms) | "
                    f"DOCTOR: {doc_status} | Latency: {total_ms:4.1f}ms"
                )

    except KeyboardInterrupt:
        print("\n🛑 Stopping live pipeline (Ctrl+C caught)...")
    except Exception as e:
        print(f"\n❌ Pipeline runtime error: {e}")
    finally:
        print("\n" + "=" * 70)
        print("PIPELINE SHUTDOWN — SAVING DIAGNOSTIC AUDIO")
        print("=" * 70)
        for label, writer in (("Raw Reference:      ", raw_wav), ("Target Doctor Audio:", doctor_wav)):
            dest = writer.finalize(OUTPUT_DIR)
            if dest:
                print(f"   ✓ {label} {dest} ({writer.samples / SAMPLE_RATE:.1f}s)")
            else:
                print(f"   ⚠️ {label.strip()} nothing captured.")
        shutil.rmtree(staging_dir, ignore_errors=True)
        print("=" * 70 + "\n")


if __name__ == "__main__":
    run_live_pipeline()
