#!/usr/bin/env python3
"""
Live & Offline 4-Gate DSP Latency Diagnostic Tool (Raspberry Pi 4 / Workstation).

Reuses the canonical TSE pipeline components from `src/dsp/source/`:
  - AudioStreamer (live ReSpeaker ALSA capture or WAV replay)
  - SileroVAD (Gate 1)
  - SRPLocalizer / SRP-CLEAN (Gate 2)
  - DASBeamformer + Soft Wiener (Module 3)
  - SpeakerVerifier / ECAPA-TDNN (Gate 4)

Collects per-stage latencies across frames, prints Mean / P50 / P95 / Max
summaries grouped by frame path (Silence Abort vs. Buffering vs. ECAPA Check),
and saves a JSON telemetry report + stacked bar chart to `data/dsp/output/`
(staging through `/dev/shm` first on Linux/Pi 4 to protect microSD flash).

Usage:
  # Live hardware test on Raspberry Pi 4 (30s = 60 frames, or Ctrl+C anytime):
  python3 src/dsp/test/live_latency_diagnostic.py --frames 60

  # Offline WAV test on laptop/Pi:
  python3 src/dsp/test/live_latency_diagnostic.py --wav data/dsp/test_mix.wav --frames 40
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Dynamic path resolution
TEST_DIR = Path(__file__).resolve().parent
DSP_DIR = TEST_DIR.parent
SRC_DIR = DSP_DIR.parent
REPO_ROOT = SRC_DIR.parent

if str(DSP_DIR) not in sys.path:
    sys.path.insert(0, str(DSP_DIR))

from source.audio_streamer import AudioStreamer
from source.circuit_framing_config import AudioFramingConfig, CircularMicrophoneArray
from source.enroll_doctor import DoctorEnroller
from source.localizer import SRPLocalizer
from source.run_pipeline import (
    CHUNK_DURATION,
    CHUNK_SAMPLES,
    DEVICE,
    DOCTOR_PROFILE_PATH,
    MAX_TTL_FRAMES,
    OUTPUT_DIR,
    SAMPLE_RATE,
    TOLERANCE_DEG,
    VERIFICATION_CHUNKS,
    get_or_enroll_doctor,
    initialize_system,
)


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _stage_and_persist(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)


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

    buckets = summary["buckets"]
    order = [
        ("silent", "Silent Frame\n(Gate 1 Abort)"),
        ("active_no_ecapa", "Speech Buffering\n(No ECAPA)"),
        ("active_with_ecapa", "Speech + ECAPA\n(Every 1.5s)"),
    ]
    rows = [(key, label, buckets[key]) for key, label in order if buckets[key]["total"]["count"] > 0]
    if not rows:
        return

    labels = [r[1] for r in rows]
    vad_v = np.array([r[2]["vad"]["mean"] for r in rows])
    loc_v = np.array([r[2]["loc"]["mean"] for r in rows])
    beam_v = np.array([r[2]["beam"]["mean"] for r in rows])
    ecapa_v = np.array([r[2]["ecapa"]["mean"] for r in rows])
    totals = vad_v + loc_v + beam_v + ecapa_v

    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 1.35 * len(rows) + 1.4)), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    y = np.arange(len(labels))
    h = 0.50
    ax.barh(y, vad_v, height=h, color="#93c5fd", edgecolor="#2563eb", lw=1.6, label="Silero VAD")
    ax.barh(y, loc_v, left=vad_v, height=h, color="#fcd34d", edgecolor="#d97706", lw=1.6, label="SRP-CLEAN")
    ax.barh(y, beam_v, left=vad_v + loc_v, height=h, color="#6ee7b7", edgecolor="#059669", lw=1.6, label="DAS + Wiener")
    ax.barh(y, ecapa_v, left=vad_v + loc_v + beam_v, height=h, color="#fca5a5", edgecolor="#dc2626", lw=1.6, label="ECAPA-TDNN")

    for yi, tot, (_, _, b) in zip(y, totals, rows):
        n = b["total"]["count"]
        p95 = b["total"]["p95"]
        ax.text(tot + 10, yi, f"{tot:.1f} ms\n(p95: {p95:.1f} ms, n={n})",
                va="center", ha="left", fontsize=11.5, fontweight="bold", color="#0f172a", linespacing=1.25)

    ax.axvline(500.0, color="#dc2626", linestyle="--", lw=2.6, zorder=5)
    ax.text(508, len(rows) - 0.58, "500 ms\nReal-Time\nBudget", color="#dc2626",
            fontsize=11.5, fontweight="bold", va="center", ha="left")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12.5, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, max(640.0, float(np.max(totals)) + 230.0))
    ax.set_ylim(-0.55, len(rows) - 0.35)
    ax.set_xlabel("Mean Stage Latency per 0.5s Audio Chunk [ms]", fontsize=12.5, fontweight="bold", labelpad=8)
    ax.set_title("Live 4-Gate DSP Latency Diagnostic (Raspberry Pi 4)",
                 fontsize=15.5, fontweight="bold", pad=38)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.14), ncol=4, fontsize=11.5, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.55)

    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_diagnostic(
    num_frames: int,
    wav_path: Optional[Path],
    device: str,
    max_sources: int,
    max_ecapa_per_frame: int,
    save_plot: bool,
) -> Dict[str, Any]:
    vad, localizer, beamformer, verifier = initialize_system()

    # Cap max_sources cleanly so multi-reflection noise does not stall real-time execution
    geometry = CircularMicrophoneArray()
    framing = AudioFramingConfig(sample_rate=SAMPLE_RATE)
    localizer = SRPLocalizer(
        geometry=geometry,
        framing=framing,
        par_threshold=1.15,
        tolerance_deg=TOLERANCE_DEG,
        max_sources=max_sources,
    )
    _ = localizer.localize(np.zeros((6, CHUNK_SAMPLES), dtype=np.float32))

    # Resolve Doctor biometric embedding
    if wav_path is not None and not DOCTOR_PROFILE_PATH.exists():
        print("⚠️ No doctor_profile.npy found; using deterministic unit reference for WAV diagnostic.")
        doctor_embedding = np.ones(192, dtype=np.float32)
        doctor_embedding /= np.linalg.norm(doctor_embedding)
    else:
        doctor_embedding = None  # Resolved inside active AudioStreamer context

    records: List[Dict[str, Any]] = []
    active_speakers: Dict[float, int] = {}
    candidate_buffers: Dict[float, List[np.ndarray]] = {}
    frame_count = 0

    print("\n" + "=" * 78)
    mode = f"WAV ({wav_path})" if wav_path else f"LIVE ALSA ({device})"
    print(f"DSP LATENCY DIAGNOSTIC | Source: {mode} | Target Frames: {num_frames} | Max Sources: {max_sources}")
    print("=" * 78 + "\n")

    streamer = AudioStreamer(
        device=device,
        sample_rate=SAMPLE_RATE,
        chunk_duration=CHUNK_DURATION,
        wav_path=wav_path,
        realtime=True,
        loop=wav_path is not None,
    )

    try:
        with streamer:
            if wav_path is None:
                _ = streamer.read_chunk()  # Discard ADC startup transient
            if doctor_embedding is None:
                doctor_embedding = get_or_enroll_doctor(streamer, vad, verifier)

            while frame_count < num_frames:
                chunk = streamer.read_chunk()
                frame_count += 1
                t_frame_start = time.perf_counter()

                # Gate 1: Silero VAD
                t0 = time.perf_counter()
                is_speech = vad.is_speech_active(chunk)
                vad_ms = (time.perf_counter() - t0) * 1000.0

                if not is_speech:
                    for tracked_ang in list(active_speakers.keys()):
                        active_speakers[tracked_ang] -= 1
                        if active_speakers[tracked_ang] <= 0:
                            del active_speakers[tracked_ang]
                            candidate_buffers.pop(tracked_ang, None)

                    total_ms = (time.perf_counter() - t_frame_start) * 1000.0
                    records.append({
                        "frame": frame_count,
                        "path": "silent",
                        "sources": 0,
                        "ecapa_calls": 0,
                        "vad_ms": vad_ms,
                        "loc_ms": 0.0,
                        "beam_ms": 0.0,
                        "ecapa_ms": 0.0,
                        "total_ms": total_ms,
                    })
                    print(f"#{frame_count:03d} | SILENCE | VAD: {vad_ms:5.1f} ms | Total: {total_ms:5.1f} ms")
                    continue

                # Gate 2: SRP-CLEAN
                t0 = time.perf_counter()
                detected_angles, _ = localizer.localize(chunk)
                loc_ms = (time.perf_counter() - t0) * 1000.0

                matched_tracks = set()
                for ang in detected_angles:
                    matched_track = None
                    for tracked_ang in active_speakers:
                        circ_diff = min(abs(ang - tracked_ang), 360.0 - abs(ang - tracked_ang))
                        if circ_diff <= TOLERANCE_DEG:
                            matched_track = tracked_ang
                            break
                    if matched_track is not None:
                        active_speakers[matched_track] = MAX_TTL_FRAMES
                        matched_tracks.add(matched_track)
                    elif len(active_speakers) < max_sources:
                        active_speakers[ang] = MAX_TTL_FRAMES
                        candidate_buffers[ang] = []
                        matched_tracks.add(ang)

                for tracked_ang in list(active_speakers.keys()):
                    if tracked_ang not in matched_tracks:
                        active_speakers[tracked_ang] -= 1
                        if active_speakers[tracked_ang] <= 0:
                            del active_speakers[tracked_ang]
                            candidate_buffers.pop(tracked_ang, None)

                if not active_speakers:
                    total_ms = (time.perf_counter() - t_frame_start) * 1000.0
                    records.append({
                        "frame": frame_count,
                        "path": "silent",
                        "sources": 0,
                        "ecapa_calls": 0,
                        "vad_ms": vad_ms,
                        "loc_ms": loc_ms,
                        "beam_ms": 0.0,
                        "ecapa_ms": 0.0,
                        "total_ms": total_ms,
                    })
                    print(f"#{frame_count:03d} | DIFFUSE | VAD: {vad_ms:5.1f} | LOC: {loc_ms:5.1f} | Total: {total_ms:5.1f} ms")
                    continue

                # Module 3: DAS + Soft Wiener
                t0 = time.perf_counter()
                target_angles = list(active_speakers.keys())
                enhanced_streams = beamformer.beamform(chunk, target_angles=target_angles)
                beam_ms = (time.perf_counter() - t0) * 1000.0

                # Gate 4: ECAPA-TDNN (1.5s tumbling window, staggered by max_ecapa_per_frame)
                t0 = time.perf_counter()
                ecapa_calls = 0
                scores_info = []
                for angle, stream in zip(target_angles, enhanced_streams):
                    candidate_buffers.setdefault(angle, []).append(stream.copy())
                    if (
                        len(candidate_buffers[angle]) >= VERIFICATION_CHUNKS
                        and ecapa_calls < max_ecapa_per_frame
                    ):
                        cand_audio = np.concatenate(candidate_buffers[angle][-VERIFICATION_CHUNKS:])
                        is_doc, score = verifier.verify(cand_audio, doctor_embedding)
                        ecapa_calls += 1
                        tag = "DOC" if is_doc else "AUX"
                        scores_info.append(f"{angle:.0f}°:{tag}({score:.2f})")
                        candidate_buffers[angle] = []
                ecapa_ms = (time.perf_counter() - t0) * 1000.0 if ecapa_calls > 0 else 0.0

                total_ms = (time.perf_counter() - t_frame_start) * 1000.0
                path_type = "active_with_ecapa" if ecapa_calls > 0 else "active_no_ecapa"
                records.append({
                    "frame": frame_count,
                    "path": path_type,
                    "sources": len(target_angles),
                    "ecapa_calls": ecapa_calls,
                    "vad_ms": vad_ms,
                    "loc_ms": loc_ms,
                    "beam_ms": beam_ms,
                    "ecapa_ms": ecapa_ms,
                    "total_ms": total_ms,
                })

                ang_str = ", ".join(f"{a:.0f}°" for a in target_angles)
                extra = f" | ECAPA({ecapa_calls}): {ecapa_ms:5.1f} ms [{' '.join(scores_info)}]" if ecapa_calls else " | Buffering"
                print(
                    f"#{frame_count:03d} | LOC [{ang_str}] ({loc_ms:5.1f}ms) | "
                    f"BEAM ({beam_ms:4.1f}ms){extra} | Total: {total_ms:5.1f} ms"
                )
    except (KeyboardInterrupt, EOFError) as exc:
        if isinstance(exc, EOFError):
            print(f"\n⚠️ Stream ended early ({exc}). Summarizing {len(records)} collected frames...")
        else:
            print("\n🛑 Diagnostic stopped early by user (Ctrl+C). Summarizing collected frames...")

    # Aggregate statistics
    def _bucket_stats(bucket_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "vad": _stats([r["vad_ms"] for r in bucket_rows]),
            "loc": _stats([r["loc_ms"] for r in bucket_rows]),
            "beam": _stats([r["beam_ms"] for r in bucket_rows]),
            "ecapa": _stats([r["ecapa_ms"] for r in bucket_rows]),
            "total": _stats([r["total_ms"] for r in bucket_rows]),
            "deadline_misses_500ms": sum(1 for r in bucket_rows if r["total_ms"] > 500.0),
        }

    silent_rows = [r for r in records if r["path"] == "silent"]
    buf_rows = [r for r in records if r["path"] == "active_no_ecapa"]
    ecapa_rows = [r for r in records if r["path"] == "active_with_ecapa"]

    summary: Dict[str, Any] = {
        "total_frames": len(records),
        "max_sources": max_sources,
        "buckets": {
            "silent": _bucket_stats(silent_rows),
            "active_no_ecapa": _bucket_stats(buf_rows),
            "active_with_ecapa": _bucket_stats(ecapa_rows),
            "all_frames": _bucket_stats(records),
        },
        "frames": records,
    }

    # Print formatted terminal summary
    print("\n" + "=" * 78)
    print(f"LATENCY DIAGNOSTIC SUMMARY ({len(records)} frames)")
    print("=" * 78)
    print(f"{'Frame Category':<26} | {'Count':>5} | {'Mean':>8} | {'P50':>8} | {'P95':>8} | {'Max':>8} | {'>500ms':>6}")
    print("-" * 78)
    for key, title in [
        ("silent", "Silent / Diffuse Abort"),
        ("active_no_ecapa", "Speech Buffering (No ECAPA)"),
        ("active_with_ecapa", "Speech + ECAPA (1.5s)"),
        ("all_frames", "ALL FRAMES OVERALL"),
    ]:
        b = summary["buckets"][key]
        t = b["total"]
        print(
            f"{title:<26} | {t['count']:>5d} | {t['mean']:>6.1f}ms | {t['p50']:>6.1f}ms | "
            f"{t['p95']:>6.1f}ms | {t['max']:>6.1f}ms | {b['deadline_misses_500ms']:>6d}"
        )

    if ecapa_rows:
        print("\nPer-Stage Mean Breakdown on ECAPA-Triggered Frames:")
        eb = summary["buckets"]["active_with_ecapa"]
        print(
            f"  VAD: {eb['vad']['mean']:.1f} ms | SRP-CLEAN: {eb['loc']['mean']:.1f} ms | "
            f"DAS+Wiener: {eb['beam']['mean']:.1f} ms | ECAPA-TDNN: {eb['ecapa']['mean']:.1f} ms"
        )
    print("=" * 78)

    # RAM-first staging on Linux/Pi (/dev/shm) before copying to data/dsp/output/
    stage_dir = Path("/dev/shm/scrub_dsp_diag") if Path("/dev/shm").is_dir() else OUTPUT_DIR
    stage_dir.mkdir(parents=True, exist_ok=True)

    json_stage = stage_dir / "live_latency_report.json"
    json_stage.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    json_dst = OUTPUT_DIR / "live_latency_report.json"
    _stage_and_persist(json_stage, json_dst)
    print(f"✓ Saved JSON report: {json_dst}")

    if save_plot and records:
        png_stage = stage_dir / "live_latency_diagnostic.png"
        _save_chart(summary, png_stage)
        if png_stage.exists():
            png_dst = OUTPUT_DIR / "live_latency_diagnostic.png"
            _stage_and_persist(png_stage, png_dst)
            print(f"✓ Saved Latency Chart: {png_dst}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 4-Gate DSP Latency Diagnostic Tool")
    parser.add_argument("--frames", type=int, default=60, help="Number of 0.5s chunks to capture (default: 60)")
    parser.add_argument("--wav", type=Path, default=None, help="Optional multi-channel WAV path instead of live mic")
    parser.add_argument("--device", type=str, default=DEVICE, help="ALSA device name on Raspberry Pi")
    parser.add_argument("--max-sources", type=int, default=3, help="Max concurrent tracked speakers (default: 3)")
    parser.add_argument(
        "--max-ecapa-per-frame",
        type=int,
        default=1,
        help="Max ECAPA verifications per 0.5s frame to prevent >500ms ALSA XRUNs (default: 1)",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG latency chart")
    args = parser.parse_args()

    run_diagnostic(
        num_frames=args.frames,
        wav_path=args.wav,
        device=args.device,
        max_sources=args.max_sources,
        max_ecapa_per_frame=args.max_ecapa_per_frame,
        save_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
