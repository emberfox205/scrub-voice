#!/usr/bin/env python3
"""
Two-Thread Async DSP Latency Diagnostic Tool (Raspberry Pi 4 / Workstation).

Benchmarks the production Week 13 decoupled 2-thread architecture directly using
the canonical components in `src/dsp/source/`:
  Thread 1 (Stage 1 — Real-Time Spatial Loop, < 500 ms hard ALSA budget):
    - AudioStreamer (live ReSpeaker ALSA capture or WAV replay)
    - SileroVAD (Gate 1)
    - SRPLocalizer / SRP-CLEAN (Gate 2, configurable --max-sources, default 4)
    - DASBeamformer + Soft Wiener (Module 3)
    -> Pushes StagePacket into bounded `queue.Queue(maxsize=10)` via `enqueue_bounded()`.

  Thread 2 (Stage 2 — Async Fail-Closed Biometric & Output Worker, < 1,500 ms budget):
    - TargetSpeakerGate (Gate 4: 1.5 s initial, sliding-window re-verify, early flush)
    - AsyncOutputWorker (exclusively owns gate, pre-roll beamformer, optional DuoFilter)
    -> Instrumented strictly via callback wrappers (zero profiling code in core modules).

Exports paper-ready JSON + CSV telemetry and a 2-panel latency figure (staging through
`/dev/shm` first on Linux/Pi 4 to protect microSD flash per AGENTS.md Rule 6).

Usage:
  # Live hardware benchmark on Raspberry Pi 4 (30 s = 60 frames, max 4 sources):
  python3 src/dsp/test/live_latency_diagnostic.py --frames 60 --max-sources 4

  # Compare 3 vs 4 simultaneous sources with DuoFilter enabled:
  python3 src/dsp/test/live_latency_diagnostic.py --frames 60 --max-sources 3 --denoise

  # Offline WAV benchmark on laptop/Pi:
  python3 src/dsp/test/live_latency_diagnostic.py --wav data/dsp/test_mix.wav --frames 40
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Dynamic path resolution
TEST_DIR = Path(__file__).resolve().parent
DSP_DIR = TEST_DIR.parent
SRC_DIR = DSP_DIR.parent
REPO_ROOT = SRC_DIR.parent

for p in (REPO_ROOT, SRC_DIR, DSP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from source.async_worker import AsyncOutputWorker, StagePacket, enqueue_bounded
from source.audio_streamer import AudioStreamer
from source.beamformer import DASBeamformer
from source.circuit_framing_config import AudioFramingConfig, CircularMicrophoneArray
from source.enroll_doctor import DEFAULT_PROFILE_PATH as DOCTOR_PROFILE_PATH, DoctorEnroller
from source.localizer import SRPLocalizer
from source.speaker_verifier import SpeakerVerifier
from source.target_speaker_gate import TargetSpeakerGate
from source.vad import SileroVAD

DEVICE = "plughw:seeed8micvoicec,0"
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
TOLERANCE_DEG = 15.0
MAX_TTL_FRAMES = 4
VERIFICATION_CHUNKS = 3
OUTPUT_DIR = REPO_ROOT / "data" / "dsp" / "output"


class _TimedVerifier:
    """Dependency-injection wrapper around SpeakerVerifier to record exact ECAPA latency."""

    def __init__(self, inner: SpeakerVerifier) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []

    def verify(self, audio: np.ndarray, doctor_embedding: np.ndarray) -> Tuple[bool, float]:
        t0 = time.perf_counter()
        is_doc, score = self._inner.verify(audio, doctor_embedding)
        ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.records.append({
                "ecapa_ms": round(ms, 2),
                "audio_sec": round(len(audio) / float(SAMPLE_RATE), 2),
                "is_doctor": bool(is_doc),
                "score": round(float(score), 4),
            })
        return is_doc, score

    def extract_embedding(self, audio: np.ndarray) -> np.ndarray:
        return self._inner.extract_embedding(audio)


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _stage_and_persist(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)


def _initialize_stages(
    max_sources: int,
    doctor_threshold: float,
    use_denoiser: bool,
):
    """Load and warm all DSP stages in RAM before opening ALSA."""
    dummy_multi = np.zeros((6, CHUNK_SAMPLES), dtype=np.float32)
    vad = SileroVAD(sample_rate=SAMPLE_RATE, threshold=0.50)
    _ = vad.is_speech_active(dummy_multi)

    geometry = CircularMicrophoneArray()
    framing = AudioFramingConfig(sample_rate=SAMPLE_RATE)
    localizer = SRPLocalizer(
        geometry=geometry,
        framing=framing,
        par_threshold=1.15,
        tolerance_deg=TOLERANCE_DEG,
        max_sources=max_sources,
    )
    _ = localizer.localize(dummy_multi)

    beamformer = DASBeamformer(geometry=geometry, framing=framing, track_tolerance_deg=TOLERANCE_DEG)
    _ = beamformer.beamform(dummy_multi, target_angles=0.0)
    beamformer.reset_state()

    preroll_beamformer = DASBeamformer(geometry=geometry, framing=framing, track_tolerance_deg=TOLERANCE_DEG)

    verifier = SpeakerVerifier(sample_rate=SAMPLE_RATE, similarity_threshold=doctor_threshold)
    _ = verifier.extract_embedding(np.zeros(CHUNK_SAMPLES, dtype=np.float32))

    denoiser = None
    if use_denoiser:
        from src.dsp.denoise.stateful_onnx.duofilter_streaming_denoiser import DuoFilterStreamingDenoiser

        denoiser_model = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "duofilter_stateful.onnx"
        denoiser = DuoFilterStreamingDenoiser(model_path=denoiser_model, threads=1)
        _ = denoiser.enhance_chunk(dummy_multi[0])
        denoiser.reset_states()

    return vad, localizer, beamformer, preroll_beamformer, verifier, denoiser


def _save_chart(summary: Dict[str, Any], png_path: Path) -> None:
    try:
        import os
        if not os.environ.get("MPLCONFIGDIR"):
            os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"   ⚠️ Skipping chart generation (matplotlib unavailable: {exc})")
        return

    s1 = summary["stage1"]
    s2 = summary["stage2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Stage 1 (Real-Time Spatial Loop vs 500 ms deadline)
    s1_rows = []
    for key, label in [("silent", "Silent / Diffuse\n(VAD Abort)"), ("active", "Active Speech\n(Spatial Loop)")]:
        if s1[key]["total"]["count"] > 0:
            s1_rows.append((label, s1[key]))
    if s1_rows:
        y = np.arange(len(s1_rows))
        vad_v = np.array([r[1]["vad"]["mean"] for r in s1_rows])
        loc_v = np.array([r[1]["loc"]["mean"] for r in s1_rows])
        beam_v = np.array([r[1]["beam"]["mean"] for r in s1_rows])
        totals = vad_v + loc_v + beam_v

        ax1.barh(y, vad_v, height=0.45, color="#93c5fd", edgecolor="#2563eb", lw=1.5, label="Silero VAD")
        ax1.barh(y, loc_v, left=vad_v, height=0.45, color="#fcd34d", edgecolor="#d97706", lw=1.5, label="SRP-CLEAN")
        ax1.barh(y, beam_v, left=vad_v + loc_v, height=0.45, color="#6ee7b7", edgecolor="#059669", lw=1.5, label="DAS + Wiener")
        for yi, tot, (_, b) in zip(y, totals, s1_rows):
            ax1.text(
                tot + 8, yi,
                f"{tot:.1f} ms\n(p95: {b['total']['p95']:.1f} ms, n={b['total']['count']})",
                va="center", ha="left", fontsize=10, fontweight="bold", color="#0f172a",
            )
        ax1.axvline(500.0, color="#dc2626", linestyle="--", lw=2.2)
        ax1.text(506, len(s1_rows) - 0.55, "500 ms\nALSA Budget", color="#dc2626", fontsize=9.5, fontweight="bold")
        ax1.set_yticks(y)
        ax1.set_yticklabels([r[0] for r in s1_rows], fontsize=10.5, fontweight="bold")
        ax1.set_xlim(0, max(620.0, float(np.max(totals)) + 180.0))
        ax1.set_xlabel("Mean Stage 1 Latency [ms]", fontsize=10.5, fontweight="bold")
        ax1.set_title(
            f"Stage 1: Real-Time Spatial Loop\n(max_sources={summary['config']['max_sources']}, misses={s1['all']['deadline_misses_500ms']})",
            fontsize=11.5, fontweight="bold",
        )
        ax1.legend(loc="lower right", fontsize=9, frameon=True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.grid(axis="x", linestyle=":", alpha=0.55)

    # Panel 2: Stage 2 (Async Worker: ECAPA-TDNN + DuoFilter)
    s2_labels, s2_means, s2_p95s, s2_colors = [], [], [], []
    if s2["ecapa"]["count"] > 0:
        s2_labels.append(f"ECAPA-TDNN\n(n={s2['ecapa']['count']})")
        s2_means.append(s2["ecapa"]["mean"])
        s2_p95s.append(s2["ecapa"]["p95"])
        s2_colors.append("#fca5a5")
    if s2["denoise"]["count"] > 0:
        s2_labels.append(f"DuoFilter\n(n={s2['denoise']['count']})")
        s2_means.append(s2["denoise"]["mean"])
        s2_p95s.append(s2["denoise"]["p95"])
        s2_colors.append("#c4b5fd")
    if s2_labels:
        x = np.arange(len(s2_labels))
        ax2.bar(x, s2_means, width=0.45, color=s2_colors, edgecolor="#334155", lw=1.5, label="Mean")
        ax2.scatter(x, s2_p95s, color="#dc2626", zorder=5, s=55, label="P95")
        for xi, m, p95 in zip(x, s2_means, s2_p95s):
            ax2.text(xi, max(m, p95) + 8, f"mean {m:.1f} ms\np95 {p95:.1f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(s2_labels, fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0, max(250.0, max(s2_p95s) * 1.35))
        ax2.set_ylabel("Latency per Invocation [ms]", fontsize=10.5, fontweight="bold")
        ax2.set_title(
            f"Stage 2: Async Fail-Closed Worker\n(max_q={s1['queue']['max_depth']}/{summary['config']['queue_maxsize']}, dropped={s1['queue']['dropped_packets']})",
            fontsize=11.5, fontweight="bold",
        )
        ax2.legend(loc="upper right", fontsize=9, frameon=True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.grid(axis="y", linestyle=":", alpha=0.55)
    else:
        ax2.text(0.5, 0.5, "No Stage 2 ECAPA / Denoise\ninvocations recorded", ha="center", va="center", fontsize=11)
        ax2.set_axis_off()

    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_diagnostic(
    num_frames: int,
    wav_path: Optional[Path],
    device: str,
    max_sources: int,
    sliding_window_chunks: int,
    queue_maxsize: int,
    doctor_threshold: float,
    silence_hangover_sec: float,
    use_denoiser: bool,
    realtime: bool,
    save_plot: bool,
    out_prefix: str,
    re_enroll: bool = False,
) -> Dict[str, Any]:
    vad, localizer, beamformer, preroll_beamformer, raw_verifier, denoiser = _initialize_stages(
        max_sources=max_sources,
        doctor_threshold=doctor_threshold,
        use_denoiser=use_denoiser,
    )
    timed_verifier = _TimedVerifier(raw_verifier)

    if wav_path is not None and not DOCTOR_PROFILE_PATH.exists():
        print("⚠️ No doctor_profile.npy found; using deterministic unit reference for WAV diagnostic.")
        doctor_embedding: Optional[np.ndarray] = np.ones(192, dtype=np.float32)
        doctor_embedding /= np.linalg.norm(doctor_embedding)
    else:
        doctor_embedding = None

    # Stage 2 callback telemetry (owned by Thread 2, read after worker.join())
    denoise_ms_list: List[float] = []
    e2e_ms_list: List[float] = []
    emitted_chunks = [0]
    emitted_ends = [0]

    def timed_denoise(mono_audio: np.ndarray, is_speech: bool) -> np.ndarray:
        if denoiser is None:
            return mono_audio
        t0 = time.perf_counter()
        out = denoiser.enhance_chunk(mono_audio, is_speech=is_speech)
        denoise_ms_list.append((time.perf_counter() - t0) * 1000.0)
        return out

    def reset_denoiser() -> None:
        if denoiser is not None:
            denoiser.reset_states()

    def timed_send_chunk(clean_chunk: np.ndarray, capture_time: float) -> None:
        emitted_chunks[0] += 1
        e2e_ms_list.append((time.time() - capture_time) * 1000.0)

    def timed_send_end() -> None:
        emitted_ends[0] += 1

    def beamform_preroll(raw_chunk: np.ndarray, angle: float) -> np.ndarray:
        out = preroll_beamformer.beamform(raw_chunk, target_angles=float(angle))
        preroll_beamformer.reset_state()
        return out

    s1_records: List[Dict[str, Any]] = []
    queue_depths: List[int] = []
    dropped_packets = 0
    pkt_queue: "queue.Queue[Optional[StagePacket]]" = queue.Queue(maxsize=max(1, queue_maxsize))
    hangover_chunks = max(1, int(round(silence_hangover_sec / CHUNK_DURATION)))
    preroll_raw: Optional[Tuple[np.ndarray, float]] = None
    frame_count = 0
    worker: Optional[AsyncOutputWorker] = None

    print("\n" + "=" * 84)
    mode = f"WAV ({wav_path}, realtime={realtime})" if wav_path else f"LIVE ALSA ({device})"
    print(
        f"2-THREAD ASYNC DSP DIAGNOSTIC | Source: {mode}\n"
        f"Frames: {num_frames} | max_sources={max_sources} | sliding_window={sliding_window_chunks * CHUNK_DURATION:.1f}s | "
        f"queue_maxsize={queue_maxsize} | denoiser={'DuoFilter' if use_denoiser else 'OFF'}"
    )
    print("=" * 84 + "\n")

    streamer = AudioStreamer(
        device=device,
        sample_rate=SAMPLE_RATE,
        chunk_duration=CHUNK_DURATION,
        wav_path=wav_path,
        realtime=realtime,
        loop=wav_path is not None,
    )

    try:
        with streamer:
            if wav_path is None:
                _ = streamer.read_chunk()  # Discard ADC startup transient
            if doctor_embedding is None:
                doctor_embedding = DoctorEnroller.load_or_enroll(
                    streamer=streamer,
                    verifier=raw_verifier,
                    vad=vad,
                    path=DOCTOR_PROFILE_PATH,
                    sample_rate=SAMPLE_RATE,
                    overwrite=re_enroll,
                )

            gate = TargetSpeakerGate(
                verifier=timed_verifier,  # type: ignore[arg-type]
                doctor_embedding=doctor_embedding,
                max_tracks=max_sources,
                max_ttl_frames=MAX_TTL_FRAMES,
                tolerance_deg=TOLERANCE_DEG,
                verification_chunks=VERIFICATION_CHUNKS,
                sliding_window_chunks=sliding_window_chunks,
                max_ecapa_per_frame=1,
            )
            worker = AsyncOutputWorker(
                pkt_queue=pkt_queue,
                send_chunk_fn=timed_send_chunk,
                send_end_fn=timed_send_end,
                denoise_fn=timed_denoise,
                reset_denoiser_fn=reset_denoiser,
                gate=gate,
                preroll_beamform_fn=beamform_preroll,
                hangover_silence_chunks=hangover_chunks,
            )
            worker.start()

            while frame_count < num_frames:
                if worker.exception is not None:
                    raise worker.exception

                chunk = streamer.read_chunk()
                frame_count += 1
                capture_time = time.time()
                t_frame_start = time.perf_counter()

                # Gate 1: Silero VAD
                t0 = time.perf_counter()
                is_speech = vad.is_speech_active(chunk)
                vad_ms = (time.perf_counter() - t0) * 1000.0

                if not is_speech:
                    pre = (chunk, capture_time)
                    preroll_raw = pre
                    if enqueue_bounded(
                        pkt_queue,
                        StagePacket(
                            kind="silence",
                            chunk_index=frame_count,
                            capture_time=capture_time,
                            preroll_raw=pre,
                        ),
                    ):
                        dropped_packets += 1
                    qdepth = pkt_queue.qsize()
                    queue_depths.append(qdepth)
                    s1_total = (time.perf_counter() - t_frame_start) * 1000.0
                    s1_records.append({
                        "frame": frame_count,
                        "path": "silent",
                        "sources": 0,
                        "vad_ms": round(vad_ms, 2),
                        "loc_ms": 0.0,
                        "beam_ms": 0.0,
                        "stage1_total_ms": round(s1_total, 2),
                        "queue_depth": qdepth,
                    })
                    print(f"#{frame_count:03d} | SILENCE | S1: {s1_total:5.1f} ms (VAD {vad_ms:4.1f}) | q={qdepth}")
                    continue

                # Gate 2: SRP-CLEAN
                t0 = time.perf_counter()
                detected_angles, _ = localizer.localize(chunk)
                loc_ms = (time.perf_counter() - t0) * 1000.0

                if not detected_angles:
                    preroll_raw = None
                    if enqueue_bounded(
                        pkt_queue,
                        StagePacket(kind="silence", chunk_index=frame_count, capture_time=capture_time),
                    ):
                        dropped_packets += 1
                    qdepth = pkt_queue.qsize()
                    queue_depths.append(qdepth)
                    s1_total = (time.perf_counter() - t_frame_start) * 1000.0
                    s1_records.append({
                        "frame": frame_count,
                        "path": "silent",
                        "sources": 0,
                        "vad_ms": round(vad_ms, 2),
                        "loc_ms": round(loc_ms, 2),
                        "beam_ms": 0.0,
                        "stage1_total_ms": round(s1_total, 2),
                        "queue_depth": qdepth,
                    })
                    print(
                        f"#{frame_count:03d} | DIFFUSE | S1: {s1_total:5.1f} ms "
                        f"(VAD {vad_ms:4.1f}, LOC {loc_ms:5.1f}) | q={qdepth}"
                    )
                    continue

                # Module 3: DAS + Soft Wiener
                t0 = time.perf_counter()
                streams = beamformer.beamform(chunk, target_angles=detected_angles)
                beam_ms = (time.perf_counter() - t0) * 1000.0

                pre = preroll_raw
                preroll_raw = None
                if enqueue_bounded(
                    pkt_queue,
                    StagePacket(
                        kind="speech",
                        chunk_index=frame_count,
                        capture_time=capture_time,
                        angles=list(detected_angles),
                        streams=list(streams),
                        preroll_raw=pre,
                    ),
                ):
                    dropped_packets += 1
                qdepth = pkt_queue.qsize()
                queue_depths.append(qdepth)
                s1_total = (time.perf_counter() - t_frame_start) * 1000.0

                s1_records.append({
                    "frame": frame_count,
                    "path": "active",
                    "sources": len(detected_angles),
                    "vad_ms": round(vad_ms, 2),
                    "loc_ms": round(loc_ms, 2),
                    "beam_ms": round(beam_ms, 2),
                    "stage1_total_ms": round(s1_total, 2),
                    "queue_depth": qdepth,
                })
                ang_str = ", ".join(f"{a:.0f}°" for a in detected_angles)
                over = " OVER!" if s1_total > 500.0 else ""
                print(
                    f"#{frame_count:03d} | LOC [{ang_str}] | S1: {s1_total:5.1f} ms{over} "
                    f"(VAD {vad_ms:4.1f}, LOC {loc_ms:5.1f}, BEAM {beam_ms:4.1f}) | q={qdepth}"
                )

            # Flush final utterance and cleanly drain Thread 2
            pkt_queue.put(StagePacket(kind="flush_eof", chunk_index=frame_count, capture_time=time.time()))

    except (KeyboardInterrupt, EOFError) as exc:
        if isinstance(exc, EOFError):
            print(f"\n⚠️ Stream ended early ({exc}). Summarizing {len(s1_records)} collected frames...")
        else:
            print("\n🛑 Diagnostic stopped early by user (Ctrl+C). Summarizing collected frames...")
    finally:
        if worker is not None:
            while True:
                try:
                    pkt_queue.put(None, timeout=0.5)
                    break
                except queue.Full:
                    try:
                        pkt_queue.get_nowait()
                    except queue.Empty:
                        pass
            worker.join(timeout=15.0)

    def _s1_bucket(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        tot_vals = [r["stage1_total_ms"] for r in rows]
        misses = sum(1 for v in tot_vals if v > 500.0)
        return {
            "vad": _stats([r["vad_ms"] for r in rows]),
            "loc": _stats([r["loc_ms"] for r in rows]),
            "beam": _stats([r["beam_ms"] for r in rows]),
            "total": _stats(tot_vals),
            "rtf_mean": round(float(np.mean(tot_vals)) / 500.0, 3) if tot_vals else 0.0,
            "deadline_misses_500ms": misses,
            "deadline_miss_rate_pct": round(100.0 * misses / len(rows), 2) if rows else 0.0,
        }

    silent_rows = [r for r in s1_records if r["path"] == "silent"]
    active_rows = [r for r in s1_records if r["path"] == "active"]
    ecapa_ms_all = [r["ecapa_ms"] for r in timed_verifier.records]
    ecapa_initial = [r["ecapa_ms"] for r in timed_verifier.records if r["audio_sec"] <= VERIFICATION_CHUNKS * CHUNK_DURATION + 0.01]
    ecapa_sliding = [r["ecapa_ms"] for r in timed_verifier.records if r["audio_sec"] > VERIFICATION_CHUNKS * CHUNK_DURATION + 0.01]

    mean_ecapa = float(np.mean(ecapa_ms_all)) if ecapa_ms_all else 0.0
    mean_denoise = float(np.mean(denoise_ms_list)) if denoise_ms_list else 0.0
    projected_s2_worst_ms = max_sources * mean_ecapa + VERIFICATION_CHUNKS * mean_denoise

    summary: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_commit_short(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "config": {
            "mode": "wav" if wav_path is not None else "live_alsa",
            "wav_path": str(wav_path) if wav_path is not None else None,
            "device": device,
            "frames_requested": num_frames,
            "frames_captured": len(s1_records),
            "max_sources": max_sources,
            "sliding_window_chunks": sliding_window_chunks,
            "queue_maxsize": queue_maxsize,
            "doctor_threshold": doctor_threshold,
            "silence_hangover_sec": silence_hangover_sec,
            "use_denoiser": use_denoiser,
            "realtime": realtime,
        },
        "stage1": {
            "silent": _s1_bucket(silent_rows),
            "active": _s1_bucket(active_rows),
            "all": _s1_bucket(s1_records),
            "queue": {
                "max_depth": int(max(queue_depths)) if queue_depths else 0,
                "p95_depth": round(float(np.percentile(queue_depths, 95)), 2) if queue_depths else 0.0,
                "dropped_packets": dropped_packets,
                "drop_rate_pct": round(100.0 * dropped_packets / len(s1_records), 2) if s1_records else 0.0,
            },
        },
        "stage2": {
            "ecapa": _stats(ecapa_ms_all),
            "ecapa_initial_window": _stats(ecapa_initial),
            "ecapa_sliding_window": _stats(ecapa_sliding),
            "denoise": _stats(denoise_ms_list),
            "end_to_end_chunk_ms": _stats(e2e_ms_list),
            "emitted_doctor_chunks": emitted_chunks[0],
            "emitted_utterance_ends": emitted_ends[0],
            "projected_worst_case_window_ms": round(projected_s2_worst_ms, 2),
            "projected_worst_case_rtf": round(projected_s2_worst_ms / 1500.0, 3),
        },
        "stage1_frames": s1_records,
        "stage2_ecapa_calls": timed_verifier.records,
    }

    # Print formatted terminal summary
    print("\n" + "=" * 84)
    print(f"2-THREAD ASYNC LATENCY SUMMARY ({len(s1_records)} frames | commit={summary['metadata']['git_commit']})")
    print("=" * 84)
    print("Stage 1 — Real-Time Spatial Loop (Hard 500 ms ALSA Budget):")
    print(f"  {'Category':<22} | {'N':>4} | {'Mean':>7} | {'P50':>7} | {'P95':>7} | {'P99':>7} | {'Max':>7} | {'>500ms':>6} | {'RTF':>5}")
    print("  " + "-" * 80)
    for key, label in [("silent", "Silent / Diffuse"), ("active", "Active Speech"), ("all", "ALL FRAMES")]:
        b = summary["stage1"][key]
        t = b["total"]
        print(
            f"  {label:<22} | {t['count']:>4d} | {t['mean']:>5.1f}ms | {t['p50']:>5.1f}ms | "
            f"{t['p95']:>5.1f}ms | {t['p99']:>5.1f}ms | {t['max']:>5.1f}ms | "
            f"{b['deadline_misses_500ms']:>6d} | {b['rtf_mean']:>5.3f}"
        )
    qinfo = summary["stage1"]["queue"]
    print(
        f"  FIFO Queue: max_depth={qinfo['max_depth']}/{queue_maxsize} (p95={qinfo['p95_depth']}), "
        f"dropped={qinfo['dropped_packets']} ({qinfo['drop_rate_pct']}%)"
    )

    print("\nStage 2 — Async Fail-Closed Biometric & Output Worker (1,500 ms Window Budget):")
    e = summary["stage2"]["ecapa"]
    d = summary["stage2"]["denoise"]
    print(f"  ECAPA-TDNN : n={e['count']:<4d} mean={e['mean']:>6.1f}ms  p50={e['p50']:>6.1f}ms  p95={e['p95']:>6.1f}ms  max={e['max']:>6.1f}ms")
    print(f"  DuoFilter  : n={d['count']:<4d} mean={d['mean']:>6.1f}ms  p50={d['p50']:>6.1f}ms  p95={d['p95']:>6.1f}ms  max={d['max']:>6.1f}ms")
    print(
        f"  Emitted    : {emitted_chunks[0]} verified Doctor chunks, {emitted_ends[0]} utterance ENDs | "
        f"Projected Worst-Case (K={max_sources}): {projected_s2_worst_ms:.1f} ms "
        f"(RTF={summary['stage2']['projected_worst_case_rtf']:.3f})"
    )
    print("=" * 84)

    # RAM-first staging on Linux/Pi (/dev/shm) before copying to data/dsp/output/
    stage_dir = Path("/dev/shm/scrub_dsp_diag") if Path("/dev/shm").is_dir() else OUTPUT_DIR
    stage_dir.mkdir(parents=True, exist_ok=True)

    json_stage = stage_dir / f"{out_prefix}.json"
    json_stage.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    json_dst = OUTPUT_DIR / f"{out_prefix}.json"
    _stage_and_persist(json_stage, json_dst)
    print(f"✓ Saved JSON report : {json_dst}")

    if s1_records:
        csv_stage = stage_dir / f"{out_prefix}_stage1.csv"
        with csv_stage.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(s1_records[0].keys()))
            writer.writeheader()
            writer.writerows(s1_records)
        csv_dst = OUTPUT_DIR / f"{out_prefix}_stage1.csv"
        _stage_and_persist(csv_stage, csv_dst)
        print(f"✓ Saved Stage 1 CSV : {csv_dst}")

    if save_plot and s1_records:
        png_stage = stage_dir / f"{out_prefix}.png"
        _save_chart(summary, png_stage)
        if png_stage.exists():
            png_dst = OUTPUT_DIR / f"{out_prefix}.png"
            _stage_and_persist(png_stage, png_dst)
            print(f"✓ Saved Latency Plot: {png_dst}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="2-Thread Async DSP Latency Diagnostic Tool")
    parser.add_argument("--frames", type=int, default=60, help="Number of 0.5s chunks to capture (default: 60)")
    parser.add_argument("--wav", type=Path, default=None, help="Optional multi-channel WAV path instead of live mic")
    parser.add_argument("--device", type=str, default=DEVICE, help="ALSA device name on Raspberry Pi")
    parser.add_argument("--max-sources", type=int, default=4, help="Max concurrent tracked speakers (default: 4)")
    parser.add_argument(
        "--sliding-window-chunks",
        type=int,
        default=5,
        help="Rolling re-verification window in 0.5s chunks (default: 5 = 2.5s)",
    )
    parser.add_argument(
        "--queue-maxsize",
        type=int,
        default=10,
        help="Bounded FIFO queue capacity between Stage 1 and Stage 2 (default: 10)",
    )
    parser.add_argument("--doctor-threshold", type=float, default=0.40, help="ECAPA cosine threshold (default: 0.40)")
    parser.add_argument("--re-enroll", action="store_true", help="Force live Doctor re-enrollment before benchmarking")
    parser.add_argument("--silence-hangover-sec", type=float, default=1.5, help="Utterance hangover seconds (default: 1.5)")
    parser.add_argument("--denoise", action="store_true", help="Include stateful DuoFilter ONNX in Stage 2")
    parser.add_argument("--fast", dest="realtime", action="store_false", help="Disable realtime pacing in WAV mode")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG latency chart")
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="live_latency_async_report",
        help="Output filename prefix under data/dsp/output/ (default: live_latency_async_report)",
    )
    parser.set_defaults(realtime=True)
    args = parser.parse_args()

    run_diagnostic(
        num_frames=args.frames,
        wav_path=args.wav,
        device=args.device,
        max_sources=args.max_sources,
        sliding_window_chunks=args.sliding_window_chunks,
        queue_maxsize=args.queue_maxsize,
        doctor_threshold=args.doctor_threshold,
        silence_hangover_sec=args.silence_hangover_sec,
        use_denoiser=args.denoise,
        realtime=args.realtime,
        save_plot=not args.no_plot,
        out_prefix=args.out_prefix,
        re_enroll=args.re_enroll,
    )


if __name__ == "__main__":
    main()
