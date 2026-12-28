#!/usr/bin/env python3
# ==============================================================================
# HELPER / RUN COMMANDS:
#   # 1. Timing of every DSP stage + simulation sanity check (no data needed):
#   python bench/bench_dsp.py --synthetic 4 --out results/dsp
#
#   # 2. Timing on a real 6-channel capture (run on the Pi 4 for reportable numbers):
#   python bench/bench_dsp.py --wav data/dsp/capture_6ch.wav --synthetic 0 --reps 200
# ==============================================================================
"""DSP Subsystem Benchmark: stage timing + simulation sanity check.

1. Timing (reportable when run on the target hardware): latency and real-time
   factor (RTF) of every beamformer and denoiser per 0.5 s chunk, with p95/p99,
   CPU/wall ratio and deadline misses.
2. Simulation sanity check (NOT a result): one anechoic plane-wave scene per
   clip at one SNR. It checks that geometry, steering and sign conventions
   agree (beamformer DOA error <= 15 deg, beamformer SI-SDR gain > 0 dB). The
   simulator uses the same array model as the localizer, no reverberation and
   spatially white noise, so these numbers must not be reported as DSP quality.

DSP quality for the paper is measured on real recordings, through ASR and
command accuracy: bench/bench_e2e.py on a labelled manifest (ablation matrix),
and src/dsp/test/live_dsp_ab_benchmark.py for A/B runs on one real capture.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from time import perf_counter as pc
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.common import audio_config
from bench.common.acoustics import (
    NoiseSource,
    ang_err,
    build_items,
    build_stream,
    chunk_iter,
    circular_array,
    make_sample,
    quality,
)
from bench.common.registry import BUDGETS, Registry
from bench.common.reporting import save_json_report, write_csvs
from bench.common.stats import summarize
from bench.common.telemetry import ResourceSampler, hw_info

SIM_DOA_MAX_DEG = 15.0  # sanity threshold: a correctly wired beamformer finds an anechoic source


def _apply_chunked(fn, x: np.ndarray, n: int):
    """Run fn(chunk) over chunks; fn may return an array or (array, azimuth)."""
    outs, azs = [], []
    for c in chunk_iter(x, n):
        r = fn(c)
        if isinstance(r, tuple):
            r, az = r
            if az is not None:
                azs.append(az)
        outs.append(r)
    return np.concatenate(outs)[: x.shape[-1]], azs


def _reset(component) -> None:
    if hasattr(component, "reset"):
        component.reset()


def _timing(args, bfs, dns, chunks) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    def time_it(fn, label: str):
        for i in range(args.warmup):
            fn(chunks[i % len(chunks)])
        wall, cpu = [], []
        for i in range(args.reps):
            c = chunks[i % len(chunks)]
            t0, c0 = pc(), time.process_time()
            fn(c)
            wall.append(pc() - t0)
            cpu.append(time.process_time() - c0)
        rtf = np.asarray(wall) / args.chunk_s
        res = {
            "latency_ms": summarize(np.asarray(wall) * 1000),
            "rtf": summarize(rtf),
            "cpu_over_wall": float(np.sum(cpu) / np.sum(wall)) if np.sum(wall) > 0 else 0.0,
            "deadline_miss_rate": float(np.mean(rtf > 1.0)),
            "budget_miss_rate": float(np.mean(rtf > BUDGETS["dsp_rtf_max"])),
        }
        res["status"] = "PASS" if res["rtf"]["p95"] <= BUDGETS["dsp_rtf_max"] else "FAIL"
        out[label] = res
        print(
            f"  {label:<24} RTF mean {res['rtf']['mean']:.3f}  p95 {res['rtf']['p95']:.3f}  p99 {res['rtf']['p99']:.3f}  "
            f"lat p95 {res['latency_ms']['p95']:.1f} ms  [{res['status']}]"
        )

    for name, bf in bfs.items():
        time_it(lambda c, b=bf: b.process(c, args.sr), f"bf/{name}")
    for name, dn in dns.items():
        _reset(dn)
        time_it(lambda c, d=dn: d.process(c[0], args.sr), f"dn/{name}")
    return out


def _sim_check(args, bfs, dns, items, mic_xy, noise, n: int) -> Dict[str, Any]:
    """One simulated scene per clip at args.sim_snr dB; plumbing check only."""
    sim_items = [it for it in items if not it.real_array]
    if not sim_items:
        return {"note": "skipped: needs --synthetic N or mono clean clips in the manifest"}

    snr = float(getattr(args, "sim_snr", 10.0))
    rng = np.random.default_rng(1000)
    rows: Dict[str, List[dict]] = {}
    for it in sim_items:
        mc, clean, az = make_sample(it, snr, args, mic_xy, noise, rng)
        s_in = quality(clean, mc[0], args.sr)["si_sdr"]
        for name, bf in bfs.items():
            y, azs = _apply_chunked(lambda c, b=bf: b.process(c, args.sr), mc, n)
            rows.setdefault(f"bf/{name}", []).append(
                dict(d_si_sdr=quality(clean, y, args.sr)["si_sdr"] - s_in,
                     doa_err=ang_err(float(np.median(azs)), az) if azs else None)
            )
        for name, dn in dns.items():
            _reset(dn)  # no state carried over from the previous clip
            y, _ = _apply_chunked(lambda c, d=dn: d.process(c, args.sr), mc[0], n)
            rows.setdefault(f"dn/{name}", []).append(
                dict(d_si_sdr=quality(clean, y, args.sr)["si_sdr"] - s_in, doa_err=None)
            )

    out: Dict[str, Any] = {
        "note": "anechoic plane-wave simulation, same array model as the localizer, spatially white "
                "diffuse noise: a wiring check, not a quality result",
        "snr_db": snr,
        "n_clips": len(sim_items),
    }
    print(f"\n  simulation sanity check ({len(sim_items)} clips, {snr:g} dB; wiring check, not a result):")
    for label, rs in rows.items():
        d = summarize([r["d_si_sdr"] for r in rs])
        doa = [r["doa_err"] for r in rs if r["doa_err"] is not None]
        entry: Dict[str, Any] = {"delta_si_sdr": d}
        line = f"    {label:<26} dSI-SDR {d['mean']:+6.2f} dB"
        if label.startswith("bf/") and label != "bf/ref_channel":
            doa_med = float(np.median(doa)) if doa else None
            ok = doa_med is not None and doa_med <= SIM_DOA_MAX_DEG and d["mean"] > 0
            entry.update(doa_err_deg=summarize(doa) if doa else None, status="PASS" if ok else "FAIL")
            line += f"  DOA med {doa_med:.0f} deg" if doa_med is not None else "  DOA n/a"
            line += f"  [{entry['status']}]"
        out[label] = entry
        print(line)
    return out


def bench_dsp(args, reg: Registry, items, mic_xy: np.ndarray, noise: NoiseSource) -> Dict[str, Any]:
    print("\n" + "=" * 72 + "\n [DSP] Stage timing + simulation sanity check\n" + "=" * 72)
    rng = np.random.default_rng(args.seed)
    n = int(args.chunk_s * args.sr)
    chunks = list(chunk_iter(build_stream(items, args, mic_xy, noise, rng), n))

    def load(kind: str, names: List[str]) -> Dict[str, Any]:
        loaded = {}
        for name in names:
            obj = reg.get(kind, name)
            if obj is None:
                print(f"  [skip] {kind}:{name}: {reg.skipped.get(f'{kind}:{name}')}")
            else:
                loaded[name] = obj
        return loaded

    bfs, dns = load("bf", args.beamformers), load("dn", args.denoisers)
    return {
        "timing": _timing(args, bfs, dns, chunks),
        "sim_check": _sim_check(args, bfs, dns, items, mic_xy, noise, n),
    }


def parse_args():
    p = argparse.ArgumentParser(description="SCRUB-VOICE DSP benchmark (timing + sim sanity check)")
    p.add_argument("--wav", help="multichannel WAV used as the timing stream")
    p.add_argument("--manifest", help="JSONL dataset with audio paths")
    p.add_argument("--synthetic", type=int, default=4, help="N synthetic clips for the sanity check")
    p.add_argument("--noise-wav", help="noise WAV for the sanity check (default: synthetic noise)")
    p.add_argument("--sim-snr", type=float, default=10.0, help="SNR of the sanity-check scenes (dB)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--reps", type=int, default=30, help="timing repetitions per stage")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--sr", type=int, default=audio_config.SAMPLE_RATE)
    p.add_argument("--chunk-s", type=float, default=audio_config.CHUNK_S)
    p.add_argument("--mic-channels", default="0,1,2,3,4,5")
    p.add_argument("--mic-radius", type=float, default=audio_config.MIC_RADIUS_M)
    p.add_argument("--diffuse-ratio", type=float, default=0.5)
    p.add_argument("--beamformers", default="ref_channel,ref_srp_das,repo_beamformer")
    p.add_argument(
        "--denoisers",
        default="passthrough,duofilter_stateless,repo_denoiser,gtcrn,deepfilter_onnx,spectral_gate",
    )
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--out", default="", help="Output directory for reports")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    a.mic_idx = [int(x) for x in a.mic_channels.split(",")]
    a.beamformers = [s for s in a.beamformers.split(",") if s]
    a.denoisers = [s for s in a.denoisers.split(",") if s]
    a.asrs = []
    a.vosk_model = None
    a.threads = 2
    return a


def main():
    args = parse_args()
    print("*" * 72 + "\n SCRUB-VOICE BENCHMARK | Subsystem: DSP (Beamforming & Denoising)\n" + "*" * 72)
    rng = np.random.default_rng(args.seed)
    mic_xy = circular_array(len(args.mic_idx), args.mic_radius)
    noise = NoiseSource(args.noise_wav, args.sr)
    items = build_items(args, rng)
    reg = Registry(args, mic_xy, grammar=None)

    with ResourceSampler() as rs:
        res = bench_dsp(args, reg, items, mic_xy, noise)
    res["resources"] = rs.summary()
    res["skipped_components"] = reg.skipped

    if args.out:
        outdir = Path(args.out) / (f"bench_dsp_{time.strftime('%Y%m%d_%H%M%S')}" + (f"_{args.tag}" if args.tag else ""))
        outdir.mkdir(parents=True, exist_ok=True)
        report = {"timestamp": time.time(), "hardware": hw_info(), "stages": {"dsp": res}}
        save_json_report(report, outdir / "report_dsp.json")
        write_csvs(report, outdir)
        print(f"\n Results saved to: {outdir}")


if __name__ == "__main__":
    main()
