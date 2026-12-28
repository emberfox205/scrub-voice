"""Run the DSP stage: Microphone array or WAV stream in, cleaned speech chunks out.

Streams 0.5s mono float32 chunks (16 kHz, 8000 samples) to the ASR stage via ZeroMQ PUSH socket.

Two-Thread Decoupled Architecture (Week 13):
  Thread 1 — Real-Time Spatial Loop (hard < 500 ms ALSA budget):
    Gate 1: Silero VAD (voice activity detection)
    Gate 2: SRP-PHAT + CLEAN localizer (up to max_sources=4 simultaneous speakers)
    Mod 3:  DAS beamformer + Soft Wiener masking
    -> Pushes lightweight StagePacket into a bounded FIFO queue (maxsize=10, <= 1.3 MB RAM).

  Thread 2 — Async Fail-Closed Biometric & Output Worker:
    Gate 4: ECAPA-TDNN TargetSpeakerGate (optional, --doctor-gate): fail-closed
            initial verification (1.5 s), rolling sliding-window re-verification (2.5 s),
            early flush on silence for short commands, and fail-closed reset on utterance end.
    Mod 4:  Neural denoiser (DuoFilter stateful ONNX by default, Doctor stream only)
    Output: ZeroMQ PUSH socket to ASR (exclusively owned by Thread 2).

Address:
  SCRUB_AUDIO_ADDR: ZeroMQ socket where ASR binds PULL and DSP connects PUSH.
                    (default ipc:///tmp/scrub_audio.ipc)
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import orjson
import zmq

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "src" / "dsp") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "dsp"))

from src.dsp.denoise.sota_onnx.deepfilternet_denoiser import DeepFilterDenoiser
from src.dsp.denoise.sota_onnx.gtcrn_denoiser import GTCRNDenoiser
try:
    from src.dsp.denoise.stateless_onnx.stateless_duofilter_denoiser import DuoFilterDenoiser
except ImportError:
    DuoFilterDenoiser = None  # type: ignore
from src.dsp.denoise.stateful_onnx.duofilter_streaming_denoiser import DuoFilterStreamingDenoiser
from dsp.source.async_worker import AsyncOutputWorker, StagePacket, enqueue_bounded
from dsp.source.audio_streamer import AudioStreamer
from dsp.source.beamformer import DASBeamformer
from dsp.source.circuit_framing_config import AudioFramingConfig, CircularMicrophoneArray
from dsp.source.enroll_doctor import DoctorEnroller
from dsp.source.localizer import SRPLocalizer
from dsp.source.speaker_verifier import SpeakerVerifier
from dsp.source.target_speaker_gate import TargetSpeakerGate
from dsp.source.vad import SileroVAD

DEFAULT_AUDIO_ADDR = os.getenv("SCRUB_AUDIO_ADDR", "ipc:///tmp/scrub_audio.ipc")
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5
DOCTOR_PROFILE_PATH = REPO_ROOT / "src" / "dsp" / "models" / "ecapa_tdnn" / "doctor_profile.npy"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [DSP] %(message)s")
logger = logging.getLogger("dsp")


def connect_push_socket(addr: str, max_retries: int = 10, retry_delay: float = 0.5) -> tuple[zmq.Context, zmq.Socket]:
    """Connect PUSH socket to ASR with retry for IPC endpoint existence."""
    context = zmq.Context.instance()
    push = context.socket(zmq.PUSH)
    push.setsockopt(zmq.SNDHWM, 50)
    push.setsockopt(zmq.LINGER, 500)

    for attempt in range(max_retries):
        try:
            push.connect(addr)
            logger.info(f"Connected PUSH socket to {addr}")
            return context, push
        except zmq.ZMQError as e:
            if attempt < max_retries - 1:
                logger.warning(f"Failed to connect to {addr} ({e}), retrying in {retry_delay}s...")
                time.sleep(retry_delay)
            else:
                raise
    return context, push


def run_dsp_service(
    audio_addr: str = DEFAULT_AUDIO_ADDR,
    wav_path: Optional[Path] = None,
    device: str = "plughw:seeed8micvoicec,0",
    use_denoiser: bool = True,
    denoiser_type: str = "duofilter",
    use_spatial: bool = True,
    vad_threshold: float = 0.5,
    realtime: bool = True,
    loop: bool = False,
    atten_lim_db: Optional[float] = None,
    split_band_hz: Optional[float] = None,
    silence_hangover_sec: float = 1.5,
    continuous_slope: bool = False,
    f_low: float = 1000.0,
    f_high: float = 3000.0,
    atten_low_db: float = 12.0,
    atten_high_db: float = 0.0,
    dither_dbfs: Optional[float] = None,
    enable_snr_blend: bool = False,
    snr_low_db: float = 8.0,
    snr_high_db: float = 18.0,
    doctor_gate: bool = False,
    doctor_threshold: float = 0.40,
    doctor_profile: Path = DOCTOR_PROFILE_PATH,
    re_enroll: bool = False,
    max_sources: int = 4,
    sliding_window_chunks: int = 5,
    queue_maxsize: int = 10,
    frame_budget_ms: float = 400.0,
    preroll: bool = True,
) -> None:
    """Run the 2-thread decoupled DSP streaming service."""
    logger.info("Initializing DSP subsystems...")
    vad = SileroVAD(sample_rate=SAMPLE_RATE, threshold=vad_threshold)

    # Warmup VAD
    dummy_multichannel = np.zeros((6, 8000), dtype=np.float32)
    _ = vad.is_speech_active(dummy_multichannel)
    logger.info("Silero VAD initialized and warmed up.")

    localizer = None
    beamformer = None
    preroll_beamformer = None
    if use_spatial:
        geometry = CircularMicrophoneArray(radius=0.04625)
        framing = AudioFramingConfig(sample_rate=SAMPLE_RATE)
        localizer = SRPLocalizer(
            geometry=geometry,
            framing=framing,
            par_threshold=1.15,
            max_sources=max_sources,
        )
        _ = localizer.localize(dummy_multichannel)
        beamformer = DASBeamformer(geometry=geometry, framing=framing)
        _ = beamformer.beamform(dummy_multichannel, target_angles=0.0)
        beamformer.reset_state()
        # Dedicated beamformer instance for Thread 2 pre-roll steering (zero shared state with Thread 1)
        preroll_beamformer = DASBeamformer(geometry=geometry, framing=framing)
        logger.info(f"Spatial localizer (max_sources={max_sources}) and DAS beamformer initialized.")

    gate = None
    verifier = None
    if doctor_gate:
        if localizer is None or beamformer is None:
            raise ValueError("--doctor-gate needs the spatial stages; drop --no-spatial.")
        if (not Path(doctor_profile).exists() or re_enroll) and wav_path is not None:
            raise FileNotFoundError(
                f"Doctor profile missing or --re-enroll requested in offline WAV mode: {doctor_profile}."
            )
        verifier = SpeakerVerifier(sample_rate=SAMPLE_RATE, similarity_threshold=doctor_threshold)
        _ = verifier.extract_embedding(dummy_multichannel[0])
        if Path(doctor_profile).exists() and not re_enroll:
            gate = TargetSpeakerGate(
                verifier=verifier,
                doctor_embedding=DoctorEnroller.load_profile(doctor_profile),
                max_tracks=max_sources,
                max_ttl_frames=4,
                tolerance_deg=15.0,
                verification_chunks=3,
                sliding_window_chunks=sliding_window_chunks,
                max_ecapa_per_frame=1,
            )
            logger.info(
                f"Doctor gate ON (ECAPA threshold {doctor_threshold}, max_tracks={max_sources}, "
                f"sliding_window={sliding_window_chunks * CHUNK_DURATION:.1f}s, profile={doctor_profile})."
            )
        else:
            reason = "--re-enroll requested" if re_enroll else f"no profile at {doctor_profile}"
            logger.info(f"Doctor gate pending ({reason}); will run live zero-restart enrollment once ALSA opens.")

    denoiser = None
    if use_denoiser:
        dtype = denoiser_type.lower()
        if dtype in ["duofilter", "duofilter_stateful"]:
            denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "duofilter_stateful.onnx"
            denoiser = DuoFilterStreamingDenoiser(
                model_path=denoiser_model,
                threads=1,
                atten_lim_db=atten_lim_db,
                split_band_hz=split_band_hz,
                continuous_slope=continuous_slope,
                f_low=f_low,
                f_high=f_high,
                atten_low_db=atten_low_db,
                atten_high_db=atten_high_db,
                dither_dbfs=dither_dbfs,
                enable_snr_blend=enable_snr_blend,
                snr_low_db=snr_low_db,
                snr_high_db=snr_high_db,
            )
            _ = denoiser.enhance_chunk(dummy_multichannel[0])
            denoiser.reset_states()
            logger.info(
                f"Stateful DuoFilter ONNX denoiser initialized (continuous_slope={continuous_slope}, "
                f"atten_low_db={atten_low_db} dB, dither={dither_dbfs} dBFS, snr_blend={enable_snr_blend})."
            )
        elif dtype == "duofilter_stateless":
            denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "duofilter.onnx"
            if DuoFilterDenoiser is None:
                raise ImportError("DuoFilterDenoiser (stateless) is not available.")
            denoiser = DuoFilterDenoiser(
                model_path=denoiser_model,
                threads=1,
                atten_lim_db=atten_lim_db,
                split_band_hz=split_band_hz,
                continuous_slope=continuous_slope,
                f_low=f_low,
                f_high=f_high,
                atten_low_db=atten_low_db,
                atten_high_db=atten_high_db,
                dither_dbfs=dither_dbfs,
                enable_snr_blend=enable_snr_blend,
                snr_low_db=snr_low_db,
                snr_high_db=snr_high_db,
            )
            _ = denoiser.enhance(dummy_multichannel[0])
            logger.info(
                f"Stateless DuoFilter ONNX denoiser initialized (continuous_slope={continuous_slope}, "
                f"atten_low_db={atten_low_db} dB, dither={dither_dbfs} dBFS, snr_blend={enable_snr_blend})."
            )
        elif dtype == "gtcrn":
            denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "gtcrn_simple.onnx"
            denoiser = GTCRNDenoiser(model_path=denoiser_model, threads=1)
            _ = denoiser.enhance(dummy_multichannel[0])
            logger.info("GTCRN ONNX denoiser initialized.")
        elif dtype == "deepfilter":
            denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "deepfilternet.onnx"
            denoiser = DeepFilterDenoiser(
                model_path=denoiser_model,
                threads=1,
                atten_lim_db=atten_lim_db,
                split_band_hz=split_band_hz,
                continuous_slope=continuous_slope,
                f_low=f_low,
                f_high=f_high,
                atten_low_db=atten_low_db,
                atten_high_db=atten_high_db,
                dither_dbfs=dither_dbfs,
                enable_snr_blend=enable_snr_blend,
                snr_low_db=snr_low_db,
                snr_high_db=snr_high_db,
            )
            _ = denoiser.enhance(dummy_multichannel[0])
            logger.info(
                f"DeepFilterNet ONNX denoiser initialized (continuous_slope={continuous_slope}, "
                f"atten_low_db={atten_low_db} dB, dither={dither_dbfs} dBFS, snr_blend={enable_snr_blend})."
            )
        else:
            raise ValueError(
                f"Unknown denoiser type: {denoiser_type}. Supported: 'duofilter', 'duofilter_stateless', 'gtcrn', 'deepfilter'"
            )

    context, push = connect_push_socket(audio_addr)

    mode_desc = f"Simulating from WAV: {wav_path}" if wav_path else f"Live hardware: {device}"
    logger.info(f"DSP active (2-thread async, queue_maxsize={queue_maxsize}). {mode_desc} -> Streaming to {audio_addr}")

    streamer = AudioStreamer(
        device=device,
        sample_rate=SAMPLE_RATE,
        chunk_duration=CHUNK_DURATION,
        wav_path=wav_path,
        realtime=realtime,
        loop=loop,
    )

    def denoise(mono_audio: np.ndarray, is_speech: bool) -> np.ndarray:
        if denoiser is None:
            return mono_audio
        if hasattr(denoiser, "enhance_chunk"):
            try:
                return denoiser.enhance_chunk(mono_audio, is_speech=is_speech)
            except TypeError:
                return denoiser.enhance_chunk(mono_audio)
        return denoiser.enhance(mono_audio)

    def reset_denoiser() -> None:
        if denoiser is not None and hasattr(denoiser, "reset_states"):
            denoiser.reset_states()

    def send_chunk(clean_chunk: np.ndarray, capture_time: float) -> None:
        header = {"type": "chunk", "capture_time": capture_time}
        push.send_multipart([orjson.dumps(header), clean_chunk.astype(np.float32).tobytes()])

    def send_end() -> None:
        push.send_multipart([orjson.dumps({"type": "end"})])

    def beamform_preroll(raw_chunk: np.ndarray, angle: float) -> np.ndarray:
        assert preroll_beamformer is not None
        out = preroll_beamformer.beamform(raw_chunk, target_angles=float(angle))
        preroll_beamformer.reset_state()
        return out

    dropped_packets = 0
    pkt_queue: "queue.Queue[Optional[StagePacket]]" = queue.Queue(maxsize=max(1, queue_maxsize))
    hangover_silence_chunks = max(1, int(round(silence_hangover_sec / CHUNK_DURATION)))
    worker: Optional[AsyncOutputWorker] = None

    # Ungated mode state (owned exclusively by Thread 1)
    ungated_in_speech = False
    ungated_silence_chunks = 0
    preroll_raw: Optional[tuple[np.ndarray, float]] = None
    chunk_index = 0

    def push_packet(packet: StagePacket) -> None:
        nonlocal dropped_packets
        if enqueue_bounded(pkt_queue, packet):
            dropped_packets += 1
            logger.warning(
                f"Stage 1->2 FIFO queue full (maxsize={queue_maxsize}); dropped oldest packet "
                f"(total_dropped={dropped_packets})."
            )

    try:
        with streamer:
            if doctor_gate and gate is None:
                logger.info("Starting live Doctor enrollment on active stream (speak ~3.5s)...")
                doctor_embedding = DoctorEnroller.load_or_enroll(
                    streamer=streamer,
                    verifier=verifier,
                    vad=vad,
                    path=doctor_profile,
                    sample_rate=SAMPLE_RATE,
                    overwrite=re_enroll,
                )
                gate = TargetSpeakerGate(
                    verifier=verifier,
                    doctor_embedding=doctor_embedding,
                    max_tracks=max_sources,
                    max_ttl_frames=4,
                    tolerance_deg=15.0,
                    verification_chunks=3,
                    sliding_window_chunks=sliding_window_chunks,
                    max_ecapa_per_frame=1,
                )
                logger.info(
                    f"Doctor enrolled & gate ON (ECAPA threshold {doctor_threshold}, "
                    f"max_tracks={max_sources}, sliding_window={sliding_window_chunks * CHUNK_DURATION:.1f}s)."
                )

            worker = AsyncOutputWorker(
                pkt_queue=pkt_queue,
                send_chunk_fn=send_chunk,
                send_end_fn=send_end,
                denoise_fn=denoise,
                reset_denoiser_fn=reset_denoiser,
                gate=gate,
                preroll_beamform_fn=beamform_preroll if preroll_beamformer is not None else None,
                hangover_silence_chunks=hangover_silence_chunks,
            )
            worker.start()

            while True:
                if worker.exception is not None:
                    raise worker.exception

                try:
                    chunk = streamer.read_chunk()
                except EOFError:
                    logger.info("Stream source reached EOF.")
                    if gate is not None:
                        pkt_queue.put(StagePacket(kind="flush_eof", chunk_index=chunk_index, capture_time=time.time()))
                    elif ungated_in_speech:
                        pkt_queue.put(StagePacket(kind="end", chunk_index=chunk_index, capture_time=time.time()))
                        ungated_in_speech = False
                    break

                chunk_index += 1
                capture_time = time.time()

                # Gate 1: Voice Activity Detection
                is_speech = vad.is_speech_active(chunk)

                if gate is not None:
                    # ----------------------------------------------------------
                    # Doctor-gated Stage 1: Real-Time Spatial Loop (< 500 ms)
                    # ----------------------------------------------------------
                    if not is_speech:
                        pre = (chunk, capture_time) if preroll else None
                        if preroll:
                            preroll_raw = pre
                        push_packet(
                            StagePacket(
                                kind="silence",
                                chunk_index=chunk_index,
                                capture_time=capture_time,
                                preroll_raw=pre,
                            )
                        )
                        continue

                    assert localizer is not None and beamformer is not None
                    detected_angles, _ = localizer.localize(chunk)
                    if detected_angles:
                        streams = beamformer.beamform(chunk, target_angles=detected_angles)
                        pre = preroll_raw
                        preroll_raw = None
                        push_packet(
                            StagePacket(
                                kind="speech",
                                chunk_index=chunk_index,
                                capture_time=capture_time,
                                angles=list(detected_angles),
                                streams=list(streams),
                                preroll_raw=pre,
                            )
                        )
                    else:
                        preroll_raw = None
                        push_packet(
                            StagePacket(
                                kind="silence",
                                chunk_index=chunk_index,
                                capture_time=capture_time,
                            )
                        )
                    continue

                # --------------------------------------------------------------
                # Ungated Stage 1: VAD + Spatial -> Async DuoFilter + ZMQ Worker
                # --------------------------------------------------------------
                onset = False
                if not is_speech:
                    if not ungated_in_speech:
                        if preroll:
                            preroll_raw = (chunk, capture_time)
                        continue
                    if ungated_silence_chunks + 1 > hangover_silence_chunks:
                        ungated_in_speech = False
                        ungated_silence_chunks = 0
                        if preroll:
                            preroll_raw = (chunk, capture_time)
                        push_packet(
                            StagePacket(
                                kind="end",
                                chunk_index=chunk_index,
                                capture_time=capture_time,
                            )
                        )
                        continue
                    ungated_silence_chunks += 1
                else:
                    onset = not ungated_in_speech
                    ungated_in_speech = True
                    ungated_silence_chunks = 0

                pre = preroll_raw if onset else None
                preroll_raw = None

                steer = None
                if use_spatial and localizer is not None and beamformer is not None:
                    detected_angles, _ = localizer.localize(chunk)
                    if detected_angles:
                        steer = detected_angles[0]

                if pre is not None:
                    pre_audio = (
                        beamformer.beamform(pre[0], target_angles=steer)
                        if (steer is not None and beamformer is not None)
                        else vad.select_reference_channel(pre[0])
                    )
                    push_packet(
                        StagePacket(
                            kind="direct_chunk",
                            chunk_index=chunk_index,
                            capture_time=pre[1],
                            mono_audio=pre_audio,
                            is_speech=True,
                        )
                    )

                mono_audio = (
                    beamformer.beamform(chunk, target_angles=steer)
                    if (steer is not None and beamformer is not None)
                    else vad.select_reference_channel(chunk)
                )
                push_packet(
                    StagePacket(
                        kind="direct_chunk",
                        chunk_index=chunk_index,
                        capture_time=capture_time,
                        mono_audio=mono_audio,
                        is_speech=is_speech,
                    )
                )

    except KeyboardInterrupt:
        logger.info("DSP service interrupted by user.")
    finally:
        if worker is not None:
            # Signal clean worker shutdown via sentinel None
            while True:
                try:
                    pkt_queue.put(None, timeout=0.5)
                    break
                except queue.Full:
                    try:
                        pkt_queue.get_nowait()
                    except queue.Empty:
                        pass
            worker.join(timeout=10.0)
        push.close(linger=500)
        context.term()
        logger.info(f"DSP service stopped (dropped_packets={dropped_packets}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="DSP stage: Multi-mic/WAV in, cleaned speech chunks out")
    parser.add_argument("--wav", type=Path, default=None, help="Simulate audio stream from WAV file")
    parser.add_argument("--device", type=str, default="plughw:seeed8micvoicec,0", help="ALSA device name")
    parser.add_argument("--audio-addr", type=str, default=DEFAULT_AUDIO_ADDR, help="ZeroMQ audio address")
    parser.add_argument(
        "--denoiser-type",
        choices=["duofilter", "duofilter_stateful", "duofilter_stateless", "gtcrn", "deepfilter"],
        default="duofilter",
        help="Select denoiser model: 'duofilter' (stateful, default), 'duofilter_stateless', 'gtcrn', or 'deepfilter'",
    )
    parser.add_argument("--no-denoise", dest="denoise", action="store_false", help="Bypass AI neural denoiser")
    parser.add_argument("--no-spatial", dest="spatial", action="store_false", help="Bypass localizer and beamformer")
    parser.add_argument("--vad-threshold", type=float, default=0.5, help="Silero VAD threshold")
    parser.add_argument("--fast", dest="realtime", action="store_false", help="Simulate faster than real time")
    parser.add_argument("--loop", action="store_true", help="Loop WAV file continuously")
    parser.add_argument(
        "--atten-lim-db",
        type=float,
        default=None,
        help="Optional attenuation limit in dB (default: None to use raw model output)",
    )
    parser.add_argument(
        "--split-band-hz",
        type=float,
        default=None,
        help="Optional split-band frequency in Hz (default: None to disable)",
    )
    parser.add_argument(
        "--silence-hangover-sec",
        type=float,
        default=1.5,
        help="Sustained silence duration (seconds) before DSP signals utterance end to ASR (default: 1.5s)",
    )
    parser.add_argument(
        "--f-low",
        type=float,
        default=1000.0,
        help="Low frequency transition boundary (Hz) for continuous psychoacoustic slope (default: 1000.0 Hz)",
    )
    parser.add_argument(
        "--f-high",
        type=float,
        default=3000.0,
        help="High frequency pass-through boundary (Hz) for consonant preservation (default: 3000.0 Hz)",
    )
    parser.add_argument(
        "--atten-low-db",
        type=float,
        default=12.0,
        help="Low-frequency attenuation limit in dB for rumble cleanup (default: 12.0 dB)",
    )
    parser.add_argument(
        "--atten-high-db",
        type=float,
        default=0.0,
        help="High-frequency attenuation limit in dB (default: 0.0 dB for 100%% pass-through)",
    )
    parser.add_argument(
        "--dither-dbfs",
        type=float,
        default=None,
        help="Optional micro-dither floor in dBFS for Kaldi CMVN stabilization (default: None to disable)",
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
    parser.add_argument(
        "--doctor-gate",
        action="store_true",
        help="Only forward audio verified as the enrolled doctor (ECAPA-TDNN). Adds ~1.5 s before the first chunk of each utterance.",
    )
    parser.add_argument("--doctor-threshold", type=float, default=0.40, help="ECAPA cosine threshold for the doctor gate")
    parser.add_argument("--doctor-profile", type=Path, default=DOCTOR_PROFILE_PATH, help="Doctor embedding (.npy)")
    parser.add_argument(
        "--re-enroll",
        action="store_true",
        help="Force live Lead Surgeon re-enrollment on startup, overwriting the existing doctor profile.",
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=4,
        help="Maximum simultaneous speakers tracked by SRP-CLEAN and TargetSpeakerGate (default: 4)",
    )
    parser.add_argument(
        "--sliding-window-chunks",
        type=int,
        default=5,
        help="Rolling re-verification window length in 0.5s chunks for latched Doctor tracks (default: 5 = 2.5s)",
    )
    parser.add_argument(
        "--queue-maxsize",
        type=int,
        default=10,
        help="Bounded FIFO queue capacity between Stage 1 and Stage 2 threads (default: 10 chunks = 5.0s)",
    )
    parser.add_argument(
        "--frame-budget-ms",
        type=float,
        default=400.0,
        help="Retained for CLI compatibility (Stage 1/2 are now decoupled across threads).",
    )
    parser.add_argument(
        "--no-preroll",
        dest="preroll",
        action="store_false",
        help="Do not send the silent chunk before speech onset (the onset of the first word is often in it)",
    )
    parser.set_defaults(denoise=True, spatial=True, realtime=True, continuous_slope=False, snr_blend=False)

    args = parser.parse_args()
    run_dsp_service(
        audio_addr=args.audio_addr,
        wav_path=args.wav,
        device=args.device,
        use_denoiser=args.denoise,
        denoiser_type=args.denoiser_type,
        use_spatial=args.spatial,
        vad_threshold=args.vad_threshold,
        realtime=args.realtime,
        loop=args.loop,
        atten_lim_db=args.atten_lim_db,
        split_band_hz=args.split_band_hz,
        silence_hangover_sec=args.silence_hangover_sec,
        continuous_slope=args.continuous_slope,
        f_low=args.f_low,
        f_high=args.f_high,
        atten_low_db=args.atten_low_db,
        atten_high_db=args.atten_high_db,
        dither_dbfs=args.dither_dbfs,
        enable_snr_blend=args.snr_blend,
        doctor_gate=args.doctor_gate,
        doctor_threshold=args.doctor_threshold,
        doctor_profile=args.doctor_profile,
        re_enroll=args.re_enroll,
        max_sources=args.max_sources,
        sliding_window_chunks=args.sliding_window_chunks,
        queue_maxsize=args.queue_maxsize,
        frame_budget_ms=args.frame_budget_ms,
        preroll=args.preroll,
    )


if __name__ == "__main__":
    main()
