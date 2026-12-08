"""Run the DSP stage: Microphone array or WAV stream in, cleaned speech chunks out.

Streams 0.5s mono float32 chunks (16 kHz, 8000 samples) to the ASR stage via ZeroMQ PUSH socket.

Architecture:
  Gate 1: Silero VAD (voice activity detection)
  Gate 2: SRP-PHAT localizer (speaker direction of arrival)
  Mod 3:  DAS beamformer (constructive spatial filtering)
  Gate 4: ECAPA-TDNN doctor gate (optional, --doctor-gate): only audio verified
          as the enrolled Lead Surgeon reaches ASR (source/target_speaker_gate.py)
  Mod 4:  Neural denoiser (DuoFilter stateful ONNX by default)

Address:
  SCRUB_AUDIO_ADDR: ZeroMQ socket where ASR binds PULL and DSP connects PUSH.
                    (default ipc:///tmp/scrub_audio.ipc)
"""

import argparse
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import orjson
import soundfile as sf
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
    frame_budget_ms: float = 400.0,
    preroll: bool = True,
) -> None:
    """Run the DSP streaming loop."""
    logger.info("Initializing DSP subsystems...")
    vad = SileroVAD(sample_rate=SAMPLE_RATE, threshold=vad_threshold)

    # Warmup VAD
    dummy_multichannel = np.zeros((6, 8000), dtype=np.float32)
    _ = vad.is_speech_active(dummy_multichannel)
    logger.info("Silero VAD initialized and warmed up.")

    localizer = None
    beamformer = None
    if use_spatial:
        geometry = CircularMicrophoneArray(radius=0.04625)
        framing = AudioFramingConfig(sample_rate=SAMPLE_RATE)
        localizer = SRPLocalizer(geometry=geometry, framing=framing, par_threshold=1.15, max_sources=3)
        _ = localizer.localize(dummy_multichannel)
        beamformer = DASBeamformer(geometry=geometry, framing=framing)
        _ = beamformer.beamform(dummy_multichannel, target_angles=0.0)
        beamformer.reset_state()
        logger.info("Spatial localizer and DAS beamformer initialized.")

    gate = None
    if doctor_gate:
        if localizer is None or beamformer is None:
            raise ValueError("--doctor-gate needs the spatial stages; drop --no-spatial.")
        if not Path(doctor_profile).exists():
            raise FileNotFoundError(
                f"Doctor profile not found: {doctor_profile}. Enroll first with "
                "`python src/dsp/source/run_pipeline.py` (it enrolls when no profile exists)."
            )
        verifier = SpeakerVerifier(sample_rate=SAMPLE_RATE, similarity_threshold=doctor_threshold)
        _ = verifier.extract_embedding(dummy_multichannel[0])
        gate = TargetSpeakerGate(
            verifier=verifier,
            doctor_embedding=DoctorEnroller.load_profile(doctor_profile),
            max_tracks=3,
            max_ttl_frames=4,
            tolerance_deg=15.0,
            verification_chunks=3,
            max_ecapa_per_frame=1,
        )
        logger.info(f"Doctor gate ON (ECAPA threshold {doctor_threshold}, profile {doctor_profile}).")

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
            # Warmup denoiser
            _ = denoiser.enhance_chunk(dummy_multichannel[0])
            denoiser.reset_states()
            logger.info(
                f"Stateful DuoFilter ONNX denoiser initialized (continuous_slope={continuous_slope}, atten_low_db={atten_low_db} dB, dither={dither_dbfs} dBFS, snr_blend={enable_snr_blend})."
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
            # Warmup denoiser
            _ = denoiser.enhance(dummy_multichannel[0])
            logger.info(
                f"Stateless DuoFilter ONNX denoiser initialized (continuous_slope={continuous_slope}, atten_low_db={atten_low_db} dB, dither={dither_dbfs} dBFS, snr_blend={enable_snr_blend})."
            )
        elif dtype == "gtcrn":
            denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "gtcrn_simple.onnx"
            denoiser = GTCRNDenoiser(model_path=denoiser_model, threads=1)
            # Warmup denoiser
            _ = denoiser.enhance(dummy_multichannel[0])
            logger.info("GTCRN ONNX denoiser initialized.")
        elif dtype == "deepfilter":
            denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "deepfilternet.onnx"
            if not denoiser_model.exists():
                denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "deepfilternet.onnx"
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
            # Warmup denoiser
            _ = denoiser.enhance(dummy_multichannel[0])
            logger.info(
                f"DeepFilterNet ONNX denoiser initialized (continuous_slope={continuous_slope}, atten_low_db={atten_low_db} dB, dither={dither_dbfs} dBFS, snr_blend={enable_snr_blend})."
            )
        else:
            raise ValueError(f"Unknown denoiser type: {denoiser_type}. Supported: 'duofilter', 'duofilter_stateless', 'gtcrn', 'deepfilter'")

    context, push = connect_push_socket(audio_addr)

    mode_desc = f"Simulating from WAV: {wav_path}" if wav_path else f"Live hardware: {device}"
    logger.info(f"DSP active. {mode_desc} -> Streaming to {audio_addr}")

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

    # Output stage: an ordered queue of ("chunk", audio, is_speech, capture_time)
    # and ("end",) items. Every frame denoises at least one queued chunk, then
    # more while the frame stays inside frame_budget_ms. The doctor gate can
    # release a 1.5 s backlog (3 chunks) at once; denoising all of it in one
    # frame next to ECAPA would overrun the 500 ms ALSA period on a Pi 4.
    pending: deque = deque()
    denoise_est_ms = 0.0
    stats: dict[str, list[float]] = {"vad": [], "spatial": [], "ecapa": [], "denoise": [], "total": []}

    def drain(frame_start: float) -> tuple[int, float, float]:
        """Process queued output under the frame budget. Returns (chunks pushed, denoise ms, last dB)."""
        nonlocal denoise_est_ms
        pushed, spent, last_db = 0, 0.0, 0.0
        while pending:
            if pending[0][0] == "end":
                pending.popleft()
                push.send_multipart([orjson.dumps({"type": "end"})])
                continue
            elapsed = (time.perf_counter() - frame_start) * 1000
            if pushed and elapsed + denoise_est_ms > frame_budget_ms:
                break
            _, mono_audio, speech, capture_time = pending.popleft()
            t0 = time.perf_counter()
            clean_chunk = denoise(mono_audio, speech)
            ms = (time.perf_counter() - t0) * 1000
            denoise_est_ms = ms if denoise_est_ms == 0.0 else 0.8 * denoise_est_ms + 0.2 * ms
            spent += ms
            rms_in = float(np.sqrt(np.mean(mono_audio**2)))
            rms_out = float(np.sqrt(np.mean(clean_chunk**2)))
            last_db = 20 * np.log10((rms_out + 1e-9) / (rms_in + 1e-9))
            header = {"type": "chunk", "capture_time": capture_time}
            push.send_multipart([orjson.dumps(header), clean_chunk.astype(np.float32).tobytes()])
            pushed += 1
        return pushed, spent, last_db

    last_sent_frame = 0  # gate frame id of the newest chunk already queued for ASR

    # Pre-roll: VAD flags a chunk as speech only once most of it is voiced, so the
    # start of the first word usually sits in the chunk before, which used to be
    # dropped ("hand me the scalpel" -> "me the scalpel"; ASR measured 18 of 60 dev
    # commands losing their first word). Keep the last unsent silent chunk and
    # send it, steered like the speech, in front of the onset.
    preroll_raw: Optional[tuple[np.ndarray, float]] = None  # (raw multichannel chunk, capture time)
    preroll_frame: Optional[int] = None  # gate frame id of the first speech chunk after it

    def doctor_preroll(sent_frames: list[int], angle: float) -> list[np.ndarray]:
        """Pre-roll for a doctor release that starts at the onset frame; [] otherwise."""
        nonlocal preroll_raw, preroll_frame
        if preroll_raw is None or preroll_frame is None or not sent_frames:
            return []
        out = []
        if sent_frames[0] == preroll_frame:
            out = [beamformer.beamform_detached(preroll_raw[0], angle)]
        if sent_frames[-1] >= preroll_frame:
            preroll_raw, preroll_frame = None, None  # onset passed: used or no longer adjacent
        return out

    def doctor_audio(chunk: np.ndarray) -> tuple[list[np.ndarray], str, float, float]:
        """Gates 2-4 with the doctor gate. Returns (doctor chunks, status, spatial ms, ECAPA ms).

        Every chunk carries the gate's frame id, and a frame id is sent to ASR at most once.
        Two tracks can hold the same speech (the talker and a wall reflection both verify as
        the doctor), so without this a second track's window would resend audio already sent.
        """
        nonlocal last_sent_frame, preroll_raw, preroll_frame
        t0 = time.perf_counter()
        detected_angles, _ = localizer.localize(chunk)
        angles = gate.update(detected_angles)
        if not angles:
            if preroll_frame is None:
                preroll_raw = None  # the onset chunk was not tracked, so no window can start right after it
            return [], "diffuse", (time.perf_counter() - t0) * 1000, 0.0
        streams = beamformer.beamform(chunk, target_angles=angles)
        t1 = time.perf_counter()
        results = gate.push(angles, streams)
        if preroll_raw is not None and preroll_frame is None:
            preroll_frame = gate.frame
        t2 = time.perf_counter()
        spatial_ms, ecapa_ms = (t1 - t0) * 1000, ((t2 - t1) * 1000 if results else 0.0)

        newly = [r for r in results if r.newly_latched]
        if newly:
            # First verification of a track: release the part of its 1.5 s window not yet sent.
            best = max(newly, key=lambda r: r.score)
            sent = [(f, a) for f, a in zip(best.frames, best.audio) if f > last_sent_frame]
            out = doctor_preroll([f for f, _ in sent], best.angle) + [a for _, a in sent]
            last_sent_frame = max(last_sent_frame, best.frames[-1])
            return out, f"DOCTOR {best.angle:.0f}° verified ({best.score:.2f})", spatial_ms, ecapa_ms
        doc = gate.doctor_angle
        if doc is not None and doc in angles and gate.frame > last_sent_frame:
            last_sent_frame = gate.frame
            return doctor_preroll([gate.frame], doc) + [streams[angles.index(doc)]], f"DOCTOR {doc:.0f}°", spatial_ms, ecapa_ms
        status = "verifying [" + ", ".join(f"{a:.0f}°" for a in angles) + "]"
        if results:
            status += " " + " ".join(f"{r.angle:.0f}°:{r.score:.2f}" for r in results)
        return [], status, spatial_ms, ecapa_ms

    in_speech = False
    silence_chunks = 0
    hangover_silence_chunks = max(1, int(round(silence_hangover_sec / CHUNK_DURATION)))
    chunk_index = 0

    def end_utterance_if_due() -> bool:
        """Count one non-speech chunk; after the hangover, queue END for ASR. Returns True if queued."""
        nonlocal in_speech, silence_chunks
        if not in_speech:
            return False
        silence_chunks += 1
        if silence_chunks > hangover_silence_chunks:
            pending.append(("end",))
            in_speech = False
            silence_chunks = 0
            return True
        return False

    def log_frame(frame_start: float, t_vad: float, spatial_ms: float, ecapa_ms: float, desc: str) -> None:
        pushed, denoise_ms, last_db = drain(frame_start)
        total_ms = (time.perf_counter() - frame_start) * 1000
        if not desc and not pushed:
            return  # idle silence: VAD only, kept out of the stats and the log
        stats["vad"].append(t_vad)
        stats["total"].append(total_ms)
        if spatial_ms:
            stats["spatial"].append(spatial_ms)
        if ecapa_ms:
            stats["ecapa"].append(ecapa_ms)
        if pushed:
            stats["denoise"].append(denoise_ms)
        out = f"Pushed {pushed} chunk(s), {last_db:+.1f}dB" if pushed else "nothing pushed"
        backlog = sum(1 for item in pending if item[0] == "chunk")
        logger.info(
            f"Chunk #{chunk_index:04d} | {desc} | VAD {t_vad:.0f} | SPATIAL {spatial_ms:.0f} | "
            f"ECAPA {ecapa_ms:.0f} | DENOISE {denoise_ms:.0f} | TOTAL {total_ms:.0f}ms"
            f"{' OVER' if total_ms > CHUNK_DURATION * 1000 else ''} -> {out}"
            f"{f' (backlog {backlog})' if backlog else ''}"
        )

    try:
        with streamer:
            while True:
                try:
                    chunk = streamer.read_chunk()
                except EOFError:
                    logger.info("Stream source reached EOF.")
                    if in_speech:
                        pending.append(("end",))
                        in_speech = False
                    while pending:
                        drain(time.perf_counter())
                    break

                chunk_index += 1
                capture_time = time.time()
                frame_start = time.perf_counter()

                # Gate 1: Voice Activity Detection
                is_speech = vad.is_speech_active(chunk)
                t_vad = (time.perf_counter() - frame_start) * 1000

                if gate is not None:
                    # Doctor-gated path: only audio verified as the enrolled doctor reaches ASR.
                    if not is_speech:
                        if preroll:
                            preroll_raw, preroll_frame = (chunk, capture_time), None
                        gate.decay()
                        ended = end_utterance_if_due()
                        log_frame(frame_start, t_vad, 0.0, 0.0, "VAD: SILENCE -> END queued" if ended else "")
                        continue
                    outputs, gate_desc, spatial_ms, ecapa_ms = doctor_audio(chunk)
                    if outputs:
                        in_speech = True
                        silence_chunks = 0
                        pending.extend(("chunk", mono, True, capture_time) for mono in outputs)
                    elif end_utterance_if_due():
                        gate_desc += " -> END queued"
                    log_frame(frame_start, t_vad, spatial_ms, ecapa_ms, f"Gate: {gate_desc}")
                    continue

                vad_status_desc = "SPEECH"
                onset = False
                if not is_speech:
                    if not in_speech:
                        if preroll:
                            preroll_raw = (chunk, capture_time)
                        log_frame(frame_start, t_vad, 0.0, 0.0, "")
                        continue
                    if silence_chunks + 1 > hangover_silence_chunks:
                        end_utterance_if_due()
                        if preroll:
                            preroll_raw = (chunk, capture_time)  # not sent: the next onset's pre-roll
                        log_frame(frame_start, t_vad, 0.0, 0.0, f"VAD: SILENCE -> END queued (silence >= {silence_hangover_sec:.1f}s)")
                        continue
                    # Within silence hangover window: keep utterance alive and stream audio chunk
                    silence_chunks += 1
                    vad_status_desc = f"SILENCE-HANGOVER ({silence_chunks}/{hangover_silence_chunks})"
                else:
                    onset = not in_speech
                    in_speech = True
                    silence_chunks = 0
                pre = preroll_raw if onset else None
                preroll_raw = None

                # Gate 2 & Mod 3: Spatial Localizer & DAS Beamformer (pre-roll steered at the onset's angle, in time order)
                t0 = time.perf_counter()
                angle_desc = "omni"
                steer = None
                if use_spatial and localizer is not None and beamformer is not None:
                    detected_angles, _ = localizer.localize(chunk)
                    if detected_angles:
                        angle_desc = f"{detected_angles[0]:.1f}°"
                        steer = detected_angles[0]
                    else:
                        angle_desc = "diffuse"
                if pre is not None:
                    pre_audio = beamformer.beamform(pre[0], target_angles=steer) if steer is not None else vad.select_reference_channel(pre[0])
                    pending.append(("chunk", pre_audio, True, pre[1]))
                    vad_status_desc += " +pre-roll"
                mono_audio = beamformer.beamform(chunk, target_angles=steer) if steer is not None else vad.select_reference_channel(chunk)
                spatial_ms = (time.perf_counter() - t0) * 1000 if use_spatial else 0.0

                # Mod 4: Neural Denoiser (in drain)
                pending.append(("chunk", mono_audio, is_speech, capture_time))
                log_frame(frame_start, t_vad, spatial_ms, 0.0, f"VAD: {vad_status_desc} | Angle: {angle_desc}")

    except KeyboardInterrupt:
        logger.info("DSP service interrupted by user.")
    finally:
        if in_speech:
            try:
                push.send_multipart([orjson.dumps({"type": "end"})], flags=zmq.NOBLOCK)
            except Exception:
                pass
        push.close(linger=500)
        context.term()
        _log_latency_summary(stats, frame_budget_ms)
        logger.info("DSP service stopped.")


def _log_latency_summary(stats: dict[str, list[float]], frame_budget_ms: float) -> None:
    """One table of per-stage latency at shutdown, for dry runs on the Pi."""
    if not stats["total"]:
        return
    deadline = CHUNK_DURATION * 1000
    logger.info(f"Latency summary over {len(stats['total'])} active frames (budget {frame_budget_ms:.0f} ms, deadline {deadline:.0f} ms):")
    for name, values in stats.items():
        if not values:
            continue
        arr = np.asarray(values)
        logger.info(
            f"  {name:<8} n={arr.size:<5} mean={arr.mean():6.1f}  p50={np.percentile(arr, 50):6.1f}  "
            f"p95={np.percentile(arr, 95):6.1f}  max={arr.max():6.1f} ms"
        )
    misses = int(np.sum(np.asarray(stats["total"]) > deadline))
    logger.info(f"  frames over {deadline:.0f} ms: {misses}/{len(stats['total'])}")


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
        "--frame-budget-ms",
        type=float,
        default=400.0,
        help="Per-frame processing budget; queued denoising beyond it is deferred to later frames (default 400)",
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
        frame_budget_ms=args.frame_budget_ms,
        preroll=args.preroll,
    )


if __name__ == "__main__":
    main()

