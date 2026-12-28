#!/usr/bin/env python3
# ==============================================================================
# HELPER / RUN COMMANDS:
#   # 1. 2-Hour soak test on synthetic speech at 10 dB SNR:
#   python bench/bench_soak.py --soak-minutes 120 --synthetic 10 --out results/soak_120m
#
#   # 2. 15-Minute rapid burn-in check:
#   python bench/bench_soak.py --soak-minutes 15 --synthetic 5
# ==============================================================================
"""Extended Soak & Burn-In Benchmark (Memory Leaks & Latency Drift).

Evaluates edge runtime stability under sustained load:
1. Continuous streaming execution across hours of synthetic or real speech.
2. Tracks process memory (RSS) and calculates leak rate (MB/h) via linear regression.
3. Detects latency degradation and pipeline drift over time (ms/h).
4. Monitors Raspberry Pi SoC thermal throttling flags and CPU temperature.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter as pc
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from bench.bench_e2e import make_variants, run_utterance
from src.common import audio_config
from bench.common.acoustics import (
    NoiseSource,
    build_items,
    circular_array,
    make_sample,
    safe_ram_first_save,
)
from bench.common.registry import BUDGETS, Registry, RepoNLU
from bench.common.reporting import _jd, save_json_report
from bench.common.rig import DispatcherRig
from bench.common.telemetry import ResourceSampler, get_rss_mb, hw_info


def _read_pi_thermal() -> tuple[Optional[float], Optional[str]]:
    """Read Raspberry Pi CPU temperature (C) and vcgencmd throttling flags if available."""
    temp_c: Optional[float] = None
    throttled: Optional[str] = None
    tz = Path("/sys/class/thermal/thermal_zone0/temp")
    if tz.exists():
        try:
            temp_c = round(float(tz.read_text().strip()) / 1000.0, 1)
        except Exception:
            pass
    try:
        out = subprocess.check_output(["vcgencmd", "get_throttled"], stderr=subprocess.DEVNULL, text=True)
        throttled = out.strip()
    except Exception:
        pass
    return temp_c, throttled


def bench_soak_async_dsp(args, items, mic_xy: np.ndarray, noise: NoiseSource) -> Dict[str, Any]:
    """Extended soak test of the Week 14 two-thread fail-closed async DSP pipeline.

    Runs Thread 1 (SileroVAD -> SRPLocalizer -> DASBeamformer -> bounded FIFO queue)
    and Thread 2 (AsyncOutputWorker -> TargetSpeakerGate -> stateful DuoFilter)
    continuously for `--soak-minutes` to verify zero memory leak, zero Stage 1 >500ms
    overruns, bounded queue depth, and thermal stability on Raspberry Pi 4.
    """
    from src.dsp.denoise.stateful_onnx.duofilter_streaming_denoiser import DuoFilterStreamingDenoiser
    from src.dsp.source.async_worker import AsyncOutputWorker, StagePacket, enqueue_bounded
    from src.dsp.source.beamformer import DASBeamformer
    from src.dsp.source.circuit_framing_config import AudioFramingConfig, CircularMicrophoneArray
    from src.dsp.source.localizer import SRPLocalizer
    from src.dsp.source.speaker_verifier import SpeakerVerifier
    from src.dsp.source.target_speaker_gate import TargetSpeakerGate
    from src.dsp.source.vad import SileroVAD

    sr = args.sr
    chunk_samples = int(round(sr * args.chunk_s))
    dummy = np.zeros((6, chunk_samples), dtype=np.float32)

    vad = SileroVAD(sample_rate=sr, threshold=audio_config.VAD_THRESHOLD)
    _ = vad.is_speech_active(dummy)

    geom = CircularMicrophoneArray(radius=args.mic_radius)
    framing = AudioFramingConfig(sample_rate=sr)
    localizer = SRPLocalizer(geometry=geom, framing=framing, par_threshold=audio_config.SRP_PAR_THRESHOLD, max_sources=args.max_sources)
    _ = localizer.localize(dummy)
    beamformer = DASBeamformer(geometry=geom, framing=framing)
    _ = beamformer.beamform(dummy, target_angles=0.0)
    beamformer.reset_state()
    preroll_bf = DASBeamformer(geometry=geom, framing=framing)

    verifier = SpeakerVerifier(sample_rate=sr, similarity_threshold=audio_config.SPEAKER_SIM_THRESHOLD)
    _ = verifier.extract_embedding(dummy[0])
    doctor_profile = REPO_ROOT / "src" / "dsp" / "models" / "ecapa_tdnn" / "doctor_profile.npy"
    if getattr(args, "doctor_wav", None):
        import wave as _wave
        with _wave.open(args.doctor_wav, "rb") as _w:
            _ch, _nf = _w.getnchannels(), _w.getnframes()
            _raw = np.frombuffer(_w.readframes(_nf), dtype=np.int16).reshape(-1, _ch).astype(np.float32) / 32768.0
        doctor_emb = verifier.extract_embedding(_raw[: int(sr * 5.0), 0])
    elif doctor_profile.exists():
        doctor_emb = np.load(doctor_profile).astype(np.float32)
    else:
        doctor_emb = np.ones(192, dtype=np.float32)
        doctor_emb /= np.linalg.norm(doctor_emb)

    denoiser = None
    if not args.no_denoise:
        model_path = REPO_ROOT / "src" / "dsp" / "denoise" / "onnx" / "duofilter_stateful.onnx"
        denoiser = DuoFilterStreamingDenoiser(model_path=model_path, threads=1)
        _ = denoiser.enhance_chunk(dummy[0])
        denoiser.reset_states()

    gate = TargetSpeakerGate(
        verifier=verifier,
        doctor_embedding=doctor_emb,
        max_tracks=args.max_sources,
        max_ttl_frames=audio_config.MAX_TTL_FRAMES,
        tolerance_deg=15.0,
        verification_chunks=3,
        sliding_window_chunks=args.sliding_window_chunks,
        max_ecapa_per_frame=1,
    )

    emitted_chunks = [0]
    emitted_ends = [0]

    def _denoise(mono: np.ndarray, is_speech: bool) -> np.ndarray:
        if denoiser is None:
            return mono
        return denoiser.enhance_chunk(mono, is_speech=is_speech)

    def _reset_dn() -> None:
        if denoiser is not None:
            denoiser.reset_states()

    def _preroll_bf(raw: np.ndarray, angle: float) -> np.ndarray:
        out = preroll_bf.beamform(raw, target_angles=float(angle))
        preroll_bf.reset_state()
        return out

    pkt_queue: "queue.Queue[Optional[StagePacket]]" = queue.Queue(maxsize=max(1, args.queue_maxsize))
    worker = AsyncOutputWorker(
        pkt_queue=pkt_queue,
        send_chunk_fn=lambda _a, _t: emitted_chunks.__setitem__(0, emitted_chunks[0] + 1),
        send_end_fn=lambda: emitted_ends.__setitem__(0, emitted_ends[0] + 1),
        denoise_fn=_denoise,
        reset_denoiser_fn=_reset_dn,
        gate=gate,
        preroll_beamform_fn=_preroll_bf,
        hangover_silence_chunks=3,
    )
    worker.start()

    rng = np.random.default_rng(7)
    duration_s = args.soak_minutes * 60.0
    t_start = pc()
    end_time = t_start + duration_s
    # series rows: (elapsed_h, rss_mb, stage1_ms, queue_depth, cpu_temp_c)
    series: List[tuple] = []
    dropped_packets = 0
    max_qdepth = 0
    deadline_misses = 0
    chunk_idx = 0
    preroll_raw: Optional[tuple[np.ndarray, float]] = None
    throttled_flags: List[str] = []

    print(
        f"\n" + "=" * 76
        + f"\n [SOAK-ASYNC-DSP] 2-Thread Async Burn-In ({args.soak_minutes:g} min | "
        f"max_sources={args.max_sources} | sliding={args.sliding_window_chunks * args.chunk_s:.1f}s | "
        f"queue={args.queue_maxsize} | denoise={not args.no_denoise})\n"
        + "=" * 76
    )

    try:
        while pc() < end_time:
            for it in items:
                if pc() >= end_time:
                    break
                mc, _, _ = make_sample(it, 10.0, args, mic_xy, noise, rng)
                for c in range(0, mc.shape[1] - chunk_samples + 1, chunk_samples):
                    if pc() >= end_time:
                        break
                    if worker.exception is not None:
                        raise worker.exception
                    chunk = mc[:, c : c + chunk_samples].astype(np.float32)
                    chunk_idx += 1
                    cap_ts = time.time()
                    t0 = pc()

                    is_speech = vad.is_speech_active(chunk)
                    if not is_speech:
                        pre = (chunk, cap_ts)
                        preroll_raw = pre
                        pkt = StagePacket(kind="silence", chunk_index=chunk_idx, capture_time=cap_ts, preroll_raw=pre)
                    else:
                        angles, _ = localizer.localize(chunk)
                        if angles:
                            streams = beamformer.beamform(chunk, target_angles=angles)
                            pre = preroll_raw
                            preroll_raw = None
                            pkt = StagePacket(
                                kind="speech",
                                chunk_index=chunk_idx,
                                capture_time=cap_ts,
                                angles=list(angles),
                                streams=list(streams),
                                preroll_raw=pre,
                            )
                        else:
                            preroll_raw = None
                            pkt = StagePacket(kind="silence", chunk_index=chunk_idx, capture_time=cap_ts)

                    if enqueue_bounded(pkt_queue, pkt):
                        dropped_packets += 1
                    qdepth = pkt_queue.qsize()
                    if qdepth > max_qdepth:
                        max_qdepth = qdepth

                    s1_ms = (pc() - t0) * 1000.0
                    if s1_ms > args.chunk_s * 1000.0:
                        deadline_misses += 1

                    # Pace to real-time 0.5 s cadence so Pi 4 thermal/queue behavior matches live operation
                    sleep_s = args.chunk_s - (pc() - t0)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

                    elapsed_h = (pc() - t_start) / 3600.0
                    curr_rss = get_rss_mb()
                    temp_c, thr = _read_pi_thermal() if chunk_idx % 20 == 0 else (None, None)
                    if thr and thr not in throttled_flags:
                        throttled_flags.append(thr)
                    series.append((elapsed_h, curr_rss, s1_ms, qdepth, temp_c if temp_c is not None else -1.0))

                    if chunk_idx % 60 == 0:
                        t_str = f"{temp_c:.1f}C" if temp_c is not None else "n/a"
                        print(
                            f"  [{chunk_idx:5d} chunks] elapsed: {(pc() - t_start):.0f}s | "
                            f"S1: {s1_ms:5.1f}ms (misses={deadline_misses}) | q={qdepth} (max={max_qdepth}, drop={dropped_packets}) | "
                            f"doc_out={emitted_chunks[0]} ends={emitted_ends[0]} | RSS: {curr_rss:.1f} MB | Temp: {t_str}"
                        )
    except KeyboardInterrupt:
        print("\n  [!] Async DSP soak interrupted by user. Summarizing completed chunks...")
    finally:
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

    if not series:
        return {"status": "ERROR", "reason": "No chunks completed"}

    a = np.asarray(series, dtype=np.float64)
    hours, rss, s1_lat = a[:, 0], a[:, 1], a[:, 2]
    temps = a[a[:, 4] >= 0.0, 4]

    rss_slope = float(np.polyfit(hours, rss, 1)[0]) if len(a) > 2 and hours[-1] > 0 else 0.0
    lat_slope = float(np.polyfit(hours, s1_lat, 1)[0]) if len(a) > 2 and hours[-1] > 0 else 0.0
    peak_rss = float(rss.max())
    miss_rate = 100.0 * deadline_misses / len(a)

    passed = (rss_slope < 5.0) and (peak_rss <= BUDGETS["rss_total_mb_max"]) and (deadline_misses == 0) and (dropped_packets == 0)
    status = "PASS" if passed else "FAIL"

    res = {
        "status": status,
        "mode": "async_dsp_2thread",
        "chunks": int(len(a)),
        "duration_minutes": round((pc() - t_start) / 60.0, 2),
        "max_sources": args.max_sources,
        "sliding_window_chunks": args.sliding_window_chunks,
        "queue_maxsize": args.queue_maxsize,
        "stage1_mean_ms": round(float(np.mean(s1_lat)), 2),
        "stage1_p50_ms": round(float(np.percentile(s1_lat, 50)), 2),
        "stage1_p95_ms": round(float(np.percentile(s1_lat, 95)), 2),
        "stage1_p99_ms": round(float(np.percentile(s1_lat, 99)), 2),
        "stage1_max_ms": round(float(np.max(s1_lat)), 2),
        "stage1_deadline_misses_500ms": int(deadline_misses),
        "stage1_deadline_miss_rate_pct": round(miss_rate, 3),
        "queue_max_depth": int(max_qdepth),
        "queue_dropped_packets": int(dropped_packets),
        "emitted_doctor_chunks": int(emitted_chunks[0]),
        "emitted_utterance_ends": int(emitted_ends[0]),
        "rss_leak_slope_mb_per_h": round(rss_slope, 3),
        "rss_peak_mb": round(peak_rss, 1),
        "latency_drift_ms_per_h": round(lat_slope, 2),
        "cpu_temp_max_c": round(float(temps.max()), 1) if temps.size else None,
        "throttled_flags": throttled_flags,
        "series_downsampled": a[:: max(1, len(a) // 600)].tolist(),
    }

    print(
        f"\n  Result: [{status}] across {len(a)} chunks in {(pc() - t_start):.1f}s\n"
        f"    Stage 1 : p50={res['stage1_p50_ms']}ms | p95={res['stage1_p95_ms']}ms | max={res['stage1_max_ms']}ms | misses(>500ms)={deadline_misses}\n"
        f"    Queue   : max_depth={max_qdepth}/{args.queue_maxsize} | dropped={dropped_packets}\n"
        f"    RSS     : peak={peak_rss:.1f} MB | leak_slope={rss_slope:+.2f} MB/h | lat_drift={lat_slope:+.2f} ms/h\n"
        f"    Thermal : max_temp={res['cpu_temp_max_c']}C | throttled={throttled_flags or 'n/a'}\n"
    )
    return res


def bench_soak(args, reg: Registry, nlu, rig, items, mic_xy: np.ndarray, noise: NoiseSource) -> Dict[str, Any]:
    variants = make_variants(args, reg)
    if not variants or nlu is None:
        return {"status": "SKIPPED", "reason": "No runnable variant or NLU unavailable"}

    var, rng = variants[0], np.random.default_rng(7)
    duration_s = args.soak_minutes * 60.0
    end_time = pc() + duration_s
    t_start = pc()
    series: List[tuple] = []

    print(f"\n" + "=" * 72 + f"\n [SOAK] Stress & Stability Burn-in ({args.soak_minutes:g} min on '{var.name}')\n" + "=" * 72)
    print("  Streaming continuous utterances... Press Ctrl+C to abort early.\n")

    iteration = 0
    try:
        while pc() < end_time:
            for it in items:
                if pc() >= end_time:
                    break
                mc, _, _ = make_sample(it, 10.0, args, mic_xy, noise, rng)
                r = run_utterance(reg, var, nlu, rig, mc, args.sr, args.chunk_s, 0.0)
                elapsed_h = (pc() - t_start) / 3600.0
                curr_rss = get_rss_mb()
                series.append((elapsed_h, curr_rss, r["e2e_ms"]))
                iteration += 1

                if iteration % 20 == 0:
                    print(
                        f"  [{iteration:4d} iters] elapsed: {(pc() - t_start):.1f}s | "
                        f"RSS: {curr_rss:.1f} MB | last e2e: {r['e2e_ms']:.1f} ms"
                    )
    except KeyboardInterrupt:
        print("\n  [!] Soak interrupted by user. Summarizing completed iterations...")

    if not series:
        return {"status": "ERROR", "reason": "No iterations completed"}

    a = np.asarray(series)
    hours = a[:, 0]
    rss = a[:, 1]
    e2e_lat = a[:, 2]

    # Linear regression slope (drift rate)
    rss_slope = float(np.polyfit(hours, rss, 1)[0]) if len(a) > 2 and hours[-1] > 0 else 0.0
    lat_slope = float(np.polyfit(hours, e2e_lat, 1)[0]) if len(a) > 2 and hours[-1] > 0 else 0.0
    peak_rss = float(rss.max())

    passed = (rss_slope < 5.0) and (peak_rss <= BUDGETS["rss_total_mb_max"])
    status = "PASS" if passed else "FAIL"

    res = {
        "status": status,
        "variant": var.name,
        "iterations": len(a),
        "duration_minutes": round((pc() - t_start) / 60.0, 2),
        "rss_leak_slope_mb_per_h": round(rss_slope, 3),
        "rss_peak_mb": round(peak_rss, 1),
        "latency_drift_ms_per_h": round(lat_slope, 2),
        "series_downsampled": a[:: max(1, len(a) // 300)].tolist(),
    }

    print(
        f"\n  Result: [{status}] across {len(a)} utterances in {(pc() - t_start):.1f}s\n"
        f"    RSS peak: {peak_rss:.1f} MB (budget: <= {BUDGETS['rss_total_mb_max']} MB)\n"
        f"    RSS leak slope: {rss_slope:+.2f} MB/h (budget: < 5.0 MB/h)\n"
        f"    Latency drift slope: {lat_slope:+.2f} ms/h\n"
    )
    return res


def parse_args():
    p = argparse.ArgumentParser(description="SCRUB-VOICE Soak and Memory Leak Benchmark")
    p.add_argument("--soak-minutes", type=float, default=2.0, help="Duration of stress soak (min)")
    p.add_argument("--synthetic", type=int, default=4, help="N synthetic speech clips")
    p.add_argument("--manifest", help="Optional labelled dataset")
    p.add_argument("--wav", help="Optional single audio WAV")
    p.add_argument("--noise-wav", help="Noise WAV for background injection")
    p.add_argument("--sr", type=int, default=audio_config.SAMPLE_RATE)
    p.add_argument("--chunk-s", type=float, default=audio_config.CHUNK_S)
    p.add_argument("--mic-channels", default="0,1,2,3,4,5")
    p.add_argument("--mic-radius", type=float, default=audio_config.MIC_RADIUS_M)
    p.add_argument("--diffuse-ratio", type=float, default=0.5)
    p.add_argument("--beamformers", default="repo_beamformer,ref_srp_das")
    p.add_argument("--denoisers", default="repo_denoiser,spectral_gate")
    p.add_argument("--asrs", default="vosk_grammar,repo_asr")
    p.add_argument("--plugin", action="append", default=[])
    default_vosk = REPO_ROOT / "src" / "asr" / "models" / "vosk-model-small-en-us-0.15"
    p.add_argument("--vosk-model", default=str(default_vosk) if default_vosk.exists() else None)
    p.add_argument("--grammar", help="Path to grammar file")
    p.add_argument("--whisper-model", default="tiny.en")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no-dispatcher", action="store_true")
    p.add_argument("--async-dsp", action="store_true", help="Run soak test on the Week 14 2-thread async DSP + TargetSpeakerGate pipeline")
    p.add_argument("--doctor-wav", default=None, help="Optional clean WAV of the Doctor to build the soak reference embedding")
    p.add_argument("--max-sources", type=int, default=4, help="Max concurrent tracked speakers in --async-dsp mode (default: 4)")
    p.add_argument("--sliding-window-chunks", type=int, default=5, help="Rolling re-verification window in chunks (default: 5 = 2.5s)")
    p.add_argument("--queue-maxsize", type=int, default=10, help="Bounded FIFO queue capacity (default: 10)")
    p.add_argument("--no-denoise", action="store_true", help="Bypass DuoFilter in --async-dsp soak mode")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "soak"), help="Output directory")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    a.mic_idx = [int(x) for x in a.mic_channels.split(",")]
    a.beamformers = [s for s in a.beamformers.split(",") if s]
    a.denoisers = [s for s in a.denoisers.split(",") if s]
    a.asrs = [s for s in a.asrs.split(",") if s]
    a.baselines = False
    a.max_items = 0
    return a


def main():
    args = parse_args()
    print("*" * 72 + "\n SCRUB-VOICE BENCHMARK | Operational: Soak & Memory Leak Test\n" + "*" * 72)
    rng = np.random.default_rng(42)
    mic_xy = circular_array(len(args.mic_idx), args.mic_radius)
    noise = NoiseSource(args.noise_wav, args.sr)
    items = build_items(args, rng)

    outdir = Path(args.out) / (f"soak_{time.strftime('%Y%m%d_%H%M%S')}" + (f"_{args.tag}" if args.tag else ""))
    outdir.mkdir(parents=True, exist_ok=True)

    if args.async_dsp:
        with ResourceSampler() as rs:
            res = bench_soak_async_dsp(args, items, mic_xy, noise)
        res["resources"] = rs.summary()
        report = {"timestamp": time.time(), "hardware": hw_info(), "soak": res}
        save_json_report(report, outdir / "report_soak.json")
        if res.get("series_downsampled"):
            def _write_async_ts(p):
                with open(p, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["elapsed_hours", "rss_mb", "stage1_ms", "queue_depth", "cpu_temp_c"])
                    w.writerows(res["series_downsampled"])
            safe_ram_first_save(outdir / "soak_timeseries.csv", _write_async_ts)
        print(f"\n Results saved to: {outdir}")
        return

    nlu = None
    try:
        nlu = RepoNLU(args.threads)
    except Exception as e:
        print(f"  [warn] Could not load RepoNLU ({e})")

    grammar = None
    if getattr(args, "grammar", None):
        t = Path(args.grammar).read_text()
        try:
            grammar = json.loads(t)
        except Exception:
            grammar = [ln.strip() for ln in t.splitlines() if ln.strip()]

    reg = Registry(args, mic_xy, grammar)

    rig = None
    if nlu is not None and not args.no_dispatcher:
        try:
            rig = DispatcherRig("soak")
        except Exception as e:
            print(f"  [warn] Dispatcher rig unavailable ({e})")

    with ResourceSampler() as rs:
        res = bench_soak(args, reg, nlu, rig, items, mic_xy, noise)
    res["resources"] = rs.summary()

    if rig:
        rig.close()

    report = {
        "timestamp": time.time(),
        "hardware": hw_info(),
        "soak": res,
    }
    save_json_report(report, outdir / "report_soak.json")

    if res.get("series_downsampled"):
        def _write_ts(p):
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["elapsed_hours", "rss_mb", "e2e_ms"])
                w.writerows(res["series_downsampled"])
        safe_ram_first_save(outdir / "soak_timeseries.csv", _write_ts)

    print(f"\n Results saved to: {outdir}")


if __name__ == "__main__":
    main()

