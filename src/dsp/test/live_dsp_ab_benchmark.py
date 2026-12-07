#!/usr/bin/env python3
"""
Live & Offline A/B Classical DSP Benchmark (with optional DuoFilter stage).

Captures 6-channel audio once via canonical AudioStreamer (live ReSpeaker ALSA
capture on Raspberry Pi 4 or offline WAV replay) into RAM staging (`/dev/shm`),
then deterministically evaluates every DSP variant on the identical recording:
  - V0_raw_mic0       : Raw Mic 0 reference channel
  - V1_legacy_dsp     : Pre-upgrade SRP (equal-frame, fixed subtraction, no 180 guard)
                        + pre-upgrade DAS (K=1 Wiener bypass, no EMA gain smoothing)
  - V2_new_loc_only   : Upgraded SRPLocalizer (ERTF + P90 + multi-lag 180 guard)
                        + legacy DAS behavior (isolates localization gains)
  - V3_new_classical  : Upgraded SRPLocalizer + upgraded DASBeamformer (K=1 taper + EMA)
  - V4_plus_duofilter : Optional V3 pipeline followed by DuoFilterStreamingDenoiser

Outputs:
  - Console Markdown comparison table
  - Academic LaTeX table (`tables.tex`), `report.json`, `summary.csv`, `raw_chunks.csv`
  - 16-bit PCM WAV captures (`capture_6ch.wav` + `out_<variant>.wav`) for listening/ASR WER

Usage:
  python3 src/dsp/test/live_dsp_ab_benchmark.py --live-seconds 20 --target-angles 60 --with-duofilter
  python3 src/dsp/test/live_dsp_ab_benchmark.py --wav capture_6ch.wav --target-angles 0,180 --tag S3_opposing
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

TEST_DIR = Path(__file__).resolve().parent
DSP_DIR = TEST_DIR.parent
SRC_DIR = DSP_DIR.parent
REPO_ROOT = SRC_DIR.parent

for path_entry in (DSP_DIR, SRC_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from source.audio_streamer import AudioStreamer
from source.beamformer import DASBeamformer
from source.circuit_framing_config import AudioFramingConfig, CircularMicrophoneArray
from source.localizer import SRPLocalizer
from source.vad import SileroVAD
from test.benchmarks.common.reporting import md_table, tex_table

SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
DEFAULT_DEVICE = "plughw:seeed8micvoicec,0"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "dsp" / "output"
TRACK_TTL_FRAMES = 4
TRACK_TOLERANCE_DEG = 15.0


def _circular_dist_deg(a: float, b: float) -> float:
    diff = abs(a - b)
    return min(diff, 360.0 - diff)


def _create_ram_stage_dir() -> Path:
    """Stages intermediate artifacts in RAM (/dev/shm on Linux/Pi 4) to protect microSD."""
    shm_root = Path("/dev/shm")
    if shm_root.is_dir():
        return Path(tempfile.mkdtemp(prefix="scrub_dsp_ab_", dir=str(shm_root)))
    return Path(tempfile.mkdtemp(prefix="scrub_dsp_ab_"))


def _save_pcm16_wav(audio: np.ndarray, target_path: Path, sample_rate: int = SAMPLE_RATE) -> None:
    """Writes normalized float audio as 16-bit signed PCM WAV (channels-last if 2D)."""
    clipped = np.clip(audio, -1.0, 1.0)
    if clipped.ndim == 2 and clipped.shape[0] < clipped.shape[1]:
        # Convert (channels, samples) -> (samples, channels) for soundfile
        clipped = clipped.T
    target_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(target_path), clipped, sample_rate, subtype="PCM_16")


class LegacySRPLocalizer(SRPLocalizer):
    """Benchmark-only reproduction of pre-upgrade SRP-CLEAN behavior."""

    def __init__(self, geometry: CircularMicrophoneArray, framing: AudioFramingConfig, max_sources: int = 3):
        super().__init__(
            geometry=geometry,
            framing=framing,
            coherence_threshold=1.01,  # Disables 180-deg guard
            max_sources=max_sources,
        )

    def _srp_from_stft(self, X: np.ndarray) -> Tuple[np.ndarray, float, float]:
        num_frames = X.shape[0]
        if num_frames == 0:
            return np.zeros(len(self.angles_deg), dtype=np.float32), 0.0, 0.0
        X_phat = X / (np.abs(X) + 1e-12)
        power_360 = np.zeros(len(self.angles_deg), dtype=np.float32)
        for t in range(num_frames):
            Y = np.sum(self.steering_phase * X_phat[t, None, :, :], axis=1)
            power_360 += np.sum(np.abs(Y) ** 2, axis=1)
        min_p, max_p, mean_p = float(np.min(power_360)), float(np.max(power_360)), float(np.mean(power_360))
        return (power_360 - min_p) / (max_p - min_p + 1e-12), max_p / (mean_p + 1e-12), max_p

    def localize(self, audio_chunk: np.ndarray) -> Tuple[List[float], np.ndarray]:
        if audio_chunk.shape[1] < self.framing.frame_size:
            return [], np.zeros(len(self.angles_deg), dtype=np.float32)
        X = self._compute_stft_tensor(audio_chunk)
        detected_angles: List[float] = []
        pass1_power: Optional[np.ndarray] = None
        pass1_max = 0.0

        for iteration in range(self.max_sources):
            norm_power, par, max_p = self._srp_from_stft(X)
            if iteration == 0:
                pass1_power = norm_power.copy()
                pass1_max = max_p
                if par < self.par_threshold:
                    break
            elif max_p < 0.25 * pass1_max or par < self.par_threshold + 0.15:
                break

            dom_idx = int(np.argmax(norm_power))
            dom_angle = float(self.angles_deg[dom_idx])
            if any(_circular_dist_deg(dom_angle, a) < self.tolerance_deg for a in detected_angles):
                break
            if pass1_power[dom_idx] < 0.35:
                break

            detected_angles.append(round(dom_angle, 1))
            steer_dom = self.steering_phase[dom_idx]
            beam = np.mean(steer_dom[None, :, :] * X, axis=1)
            X = X - beam[:, None, :] * np.conj(steer_dom)[None, :, :]

        return detected_angles, (pass1_power if pass1_power is not None else np.zeros(len(self.angles_deg), dtype=np.float32))


@dataclass
class DSPVariant:
    name: str
    description: str
    run_chunk: Callable[[np.ndarray, bool], Tuple[np.ndarray, List[float]]]
    reset: Callable[[], None]


class TrackedSpatialRunner:
    """Couples a localizer, beamformer, angle tracker, and optional denoiser."""

    def __init__(
        self,
        localizer: Optional[SRPLocalizer],
        beamformer: Optional[DASBeamformer],
        primary_target_deg: Optional[float] = None,
        legacy_wiener_bypass: bool = False,
        denoiser: Any = None,
    ):
        self.localizer = localizer
        self.beamformer = beamformer
        self.primary_target_deg = primary_target_deg
        self.legacy_wiener_bypass = legacy_wiener_bypass
        self.denoiser = denoiser
        self.active_speakers: Dict[float, int] = {}

    def reset(self) -> None:
        self.active_speakers.clear()
        if self.beamformer is not None:
            self.beamformer.reset_state()
        if self.denoiser is not None and hasattr(self.denoiser, "reset_states"):
            self.denoiser.reset_states()

    def _update_tracks(self, detected_angles: List[float], is_speech: bool) -> List[float]:
        if not is_speech:
            for ang in list(self.active_speakers.keys()):
                self.active_speakers[ang] -= 1
                if self.active_speakers[ang] <= 0:
                    del self.active_speakers[ang]
            return list(self.active_speakers.keys())

        matched_tracks = set()
        for ang in detected_angles:
            matched = next(
                (t for t in self.active_speakers if _circular_dist_deg(ang, t) <= TRACK_TOLERANCE_DEG),
                None,
            )
            if matched is not None:
                self.active_speakers[matched] = TRACK_TTL_FRAMES
                matched_tracks.add(matched)
            else:
                self.active_speakers[ang] = TRACK_TTL_FRAMES
                matched_tracks.add(ang)

        for ang in list(self.active_speakers.keys()):
            if ang not in matched_tracks:
                self.active_speakers[ang] -= 1
                if self.active_speakers[ang] <= 0:
                    del self.active_speakers[ang]
        return list(self.active_speakers.keys())

    def __call__(self, chunk: np.ndarray, is_speech: bool) -> Tuple[np.ndarray, List[float]]:
        if self.localizer is None or self.beamformer is None:
            return chunk[0].copy(), []

        detected_angles = self.localizer.localize(chunk)[0] if is_speech else []
        tracked = self._update_tracks(detected_angles, is_speech)
        steer_angles = tracked if tracked else ([self.primary_target_deg] if self.primary_target_deg is not None else [0.0])

        use_wiener = (len(steer_angles) > 1) if self.legacy_wiener_bypass else True
        streams = self.beamformer.beamform(chunk, target_angles=steer_angles, apply_wiener_mask=use_wiener)
        if not isinstance(streams, list):
            mono = streams
        elif self.primary_target_deg is not None and len(steer_angles) == len(streams):
            best_idx = min(range(len(steer_angles)), key=lambda i: _circular_dist_deg(steer_angles[i], self.primary_target_deg))
            mono = streams[best_idx]
        else:
            mono = streams[0]

        if self.denoiser is not None:
            mono = self.denoiser.enhance_chunk(mono, is_speech=is_speech)

        return mono.astype(np.float32, copy=False), detected_angles


def build_variants(
    geometry: CircularMicrophoneArray,
    framing: AudioFramingConfig,
    primary_target_deg: Optional[float],
    with_duofilter: bool,
    duofilter_model: Optional[Path],
) -> List[DSPVariant]:
    """Builds the ordered A/B ablation suite cleanly."""
    variants: List[DSPVariant] = []

    raw_runner = TrackedSpatialRunner(None, None)
    variants.append(DSPVariant("V0_raw_mic0", "Unprocessed reference Mic 0", raw_runner, raw_runner.reset))

    v1_runner = TrackedSpatialRunner(
        localizer=LegacySRPLocalizer(geometry=geometry, framing=framing, max_sources=3),
        beamformer=DASBeamformer(geometry=geometry, framing=framing, gain_smoothing_alpha=1.0),
        primary_target_deg=primary_target_deg,
        legacy_wiener_bypass=True,
    )
    variants.append(DSPVariant("V1_legacy_dsp", "Pre-fix SRP + K=1 Wiener bypass + no EMA", v1_runner, v1_runner.reset))

    v2_runner = TrackedSpatialRunner(
        localizer=SRPLocalizer(geometry=geometry, framing=framing, max_sources=3),
        beamformer=DASBeamformer(geometry=geometry, framing=framing, gain_smoothing_alpha=1.0),
        primary_target_deg=primary_target_deg,
        legacy_wiener_bypass=True,
    )
    variants.append(DSPVariant("V2_new_loc_only", "Upgraded SRP-CLEAN + legacy DAS", v2_runner, v2_runner.reset))

    v3_runner = TrackedSpatialRunner(
        localizer=SRPLocalizer(geometry=geometry, framing=framing, max_sources=3),
        beamformer=DASBeamformer(geometry=geometry, framing=framing),
        primary_target_deg=primary_target_deg,
        legacy_wiener_bypass=False,
    )
    variants.append(DSPVariant("V3_new_classical", "Upgraded SRP-CLEAN + K=1 Wiener + EMA", v3_runner, v3_runner.reset))

    if with_duofilter:
        from src.dsp.denoise.stateful_onnx.duofilter_streaming_denoiser import DuoFilterStreamingDenoiser

        denoiser = DuoFilterStreamingDenoiser(model_path=duofilter_model, threads=1)
        v4_runner = TrackedSpatialRunner(
            localizer=SRPLocalizer(geometry=geometry, framing=framing, max_sources=3),
            beamformer=DASBeamformer(geometry=geometry, framing=framing),
            primary_target_deg=primary_target_deg,
            legacy_wiener_bypass=False,
            denoiser=denoiser,
        )
        variants.append(DSPVariant("V4_plus_duofilter", "V3_new_classical + DuoFilter ONNX", v4_runner, v4_runner.reset))

    return variants


def capture_chunks(
    wav_path: Optional[Path],
    device: str,
    live_seconds: float,
    vad: SileroVAD,
    monitor_loc: SRPLocalizer,
) -> Tuple[List[np.ndarray], List[bool]]:
    """Captures or replays 6-channel 0.5s chunks and labels each via SileroVAD."""
    chunks: List[np.ndarray] = []
    vad_flags: List[bool] = []
    max_chunks = max(1, int(round(live_seconds / CHUNK_DURATION))) if wav_path is None else None

    streamer = AudioStreamer(
        device=device,
        sample_rate=SAMPLE_RATE,
        chunk_duration=CHUNK_DURATION,
        wav_path=wav_path,
        realtime=(wav_path is None),
        loop=False,
    )

    mode_label = f"Replaying WAV: {wav_path}" if wav_path else f"Live hardware ({device}, {live_seconds:g}s)"
    print(f"\n[Phase 1] Capturing 6-ch chunks via AudioStreamer — {mode_label}")
    if wav_path is None:
        print("          Speak scenarios now (keep 3-4s ambient pause first). Ctrl+C ends early.")

    try:
        with streamer:
            if wav_path is None:
                _ = streamer.read_chunk()  # Discard initial ADC click
            while max_chunks is None or len(chunks) < max_chunks:
                try:
                    chunk = streamer.read_chunk()
                except EOFError:
                    break
                is_speech = vad.is_speech_active(chunk)
                chunks.append(chunk)
                vad_flags.append(is_speech)

                if wav_path is None:
                    peak = int(np.max(np.abs(chunk)) * 32768)
                    doa_str = f"{monitor_loc.localize(chunk)[0]}" if is_speech else "[]"
                    tag = "SPEECH" if is_speech else "PAUSE "
                    print(f"  Chunk #{len(chunks):03d}/{max_chunks:03d} | Peak={peak:5d} | {tag} | DOA={doa_str}")
    except KeyboardInterrupt:
        print("\n  [Interrupted] Proceeding with captured chunks...")

    return chunks, vad_flags


def _high_band_ratio_db(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Computes log ratio (dB) of high consonant energy (3-7.5 kHz) to speech core (0.3-3 kHz)."""
    if signal.size < 512:
        return 0.0
    spec = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
    core_e = float(np.sum(spec[(freqs >= 300.0) & (freqs < 3000.0)])) + 1e-12
    high_e = float(np.sum(spec[(freqs >= 3000.0) & (freqs <= 7500.0)])) + 1e-12
    return 10.0 * float(np.log10(high_e / core_e))


def evaluate_variant(
    variant: DSPVariant,
    chunks: List[np.ndarray],
    vad_flags: List[bool],
    target_angles: List[float],
    warmup: int,
) -> Tuple[Dict[str, Any], np.ndarray, List[Dict[str, Any]]]:
    """Runs one variant deterministically over all captured chunks and summarizes metrics."""
    print(f"  Running {variant.name:<18} ({variant.description})...")
    variant.reset()

    warmup_idx = next((i for i, sp in enumerate(vad_flags) if sp), 0)
    for _ in range(warmup):
        _ = variant.run_chunk(chunks[warmup_idx], vad_flags[warmup_idx])
    variant.reset()

    outputs: List[np.ndarray] = []
    latencies_ms: List[float] = []
    speech_rms_list: List[float] = []
    noise_rms_list: List[float] = []
    hf_ratios_db: List[float] = []
    seam_steps_db: List[float] = []
    doa_errors_deg: List[float] = []
    ghost_flags: List[float] = []
    chunk_rows: List[Dict[str, Any]] = []

    prev_tail_rms: Optional[float] = None
    prev_was_speech = False

    for idx, (chunk, is_speech) in enumerate(zip(chunks, vad_flags)):
        t0 = time.perf_counter()
        out_chunk, det_angles = variant.run_chunk(chunk, is_speech)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(lat_ms)
        outputs.append(out_chunk)
        rms = float(np.sqrt(np.mean(out_chunk ** 2))) + 1e-12

        if is_speech:
            speech_rms_list.append(rms)
            hf_ratios_db.append(_high_band_ratio_db(out_chunk))
            head_rms = float(np.sqrt(np.mean(out_chunk[:512] ** 2))) + 1e-12
            if prev_was_speech and prev_tail_rms is not None:
                seam_steps_db.append(abs(20.0 * float(np.log10(head_rms / prev_tail_rms))))
            prev_tail_rms = float(np.sqrt(np.mean(out_chunk[-512:] ** 2))) + 1e-12
            prev_was_speech = True

            if target_angles and variant.name != "V0_raw_mic0":
                for true_ang in target_angles:
                    if det_angles:
                        err = min(_circular_dist_deg(true_ang, d) for d in det_angles)
                    else:
                        err = 180.0
                    doa_errors_deg.append(err)
                is_ghost = (len(det_angles) > len(target_angles)) or any(
                    min(_circular_dist_deg(d, t) for t in target_angles) > TRACK_TOLERANCE_DEG for d in det_angles
                )
                ghost_flags.append(1.0 if is_ghost else 0.0)
        else:
            noise_rms_list.append(rms)
            prev_was_speech = False
            prev_tail_rms = None

        chunk_rows.append(
            {
                "variant": variant.name,
                "chunk_idx": idx,
                "is_speech": int(is_speech),
                "latency_ms": round(lat_ms, 3),
                "rms_dbfs": round(20.0 * float(np.log10(rms)), 2),
                "detected_angles": ";".join(f"{a:.1f}" for a in det_angles),
            }
        )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    noise_db = 20.0 * float(np.log10(np.mean(noise_rms_list))) if noise_rms_list else None
    speech_db = 20.0 * float(np.log10(np.mean(speech_rms_list))) if speech_rms_list else None
    snr_db = (speech_db - noise_db) if (speech_db is not None and noise_db is not None) else None

    summary: Dict[str, Any] = {
        "variant": variant.name,
        "description": variant.description,
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "max_ms": round(float(np.max(lat_arr)), 2),
        "rtf": round(mean_ms / (CHUNK_DURATION * 1000.0), 3),
        "miss_pct": round(100.0 * float(np.mean(lat_arr > (CHUNK_DURATION * 1000.0))), 1),
        "noise_db": noise_db,
        "speech_db": speech_db,
        "snr_est_db": snr_db,
        "hf_ratio_db": float(np.mean(hf_ratios_db)) if hf_ratios_db else None,
        "seam_p95_db": round(float(np.percentile(seam_steps_db, 95)), 2) if seam_steps_db else None,
        "doa_mae_deg": round(float(np.mean(doa_errors_deg)), 1) if doa_errors_deg else None,
        "hit15_pct": round(100.0 * float(np.mean(np.asarray(doa_errors_deg) <= TRACK_TOLERANCE_DEG)), 1)
        if doa_errors_deg
        else None,
        "ghost_pct": round(100.0 * float(np.mean(ghost_flags)), 1) if ghost_flags else None,
    }
    return summary, np.concatenate(outputs).astype(np.float32), chunk_rows


def _fmt_opt(val: Optional[float], fmt: str = "+.2f", suffix: str = "") -> str:
    return "N/A" if val is None else f"{format(val, fmt)}{suffix}"


def format_comparison_tables(summaries: List[Dict[str, Any]]) -> Tuple[str, str]:
    """Builds relative deltas vs V0_raw_mic0 and returns Markdown and LaTeX tables."""
    ref = summaries[0]
    headers = [
        "Variant",
        "Mean (ms)",
        "P95 (ms)",
        "RTF",
        "dNoise (dB)",
        "dSNR (dB)",
        "dHF>3k (dB)",
        "Seam P95 (dB)",
        "DOA MAE (deg)",
        "Hit@15 (%)",
        "Ghost (%)",
    ]
    rows: List[List[str]] = []
    for s in summaries:
        d_noise = (ref["noise_db"] - s["noise_db"]) if (ref["noise_db"] is not None and s["noise_db"] is not None) else None
        d_snr = (s["snr_est_db"] - ref["snr_est_db"]) if (ref["snr_est_db"] is not None and s["snr_est_db"] is not None) else None
        d_hf = (s["hf_ratio_db"] - ref["hf_ratio_db"]) if (ref["hf_ratio_db"] is not None and s["hf_ratio_db"] is not None) else None

        s["delta_noise_db"] = None if d_noise is None else round(d_noise, 2)
        s["delta_snr_db"] = None if d_snr is None else round(d_snr, 2)
        s["delta_hf_db"] = None if d_hf is None else round(d_hf, 2)

        rows.append(
            [
                s["variant"],
                f"{s['mean_ms']:.2f}",
                f"{s['p95_ms']:.2f}",
                f"{s['rtf']:.3f}",
                _fmt_opt(s["delta_noise_db"], "+.2f"),
                _fmt_opt(s["delta_snr_db"], "+.2f"),
                _fmt_opt(s["delta_hf_db"], "+.2f"),
                _fmt_opt(s["seam_p95_db"], ".2f"),
                _fmt_opt(s["doa_mae_deg"], ".1f"),
                _fmt_opt(s["hit15_pct"], ".1f"),
                _fmt_opt(s["ghost_pct"], ".1f"),
            ]
        )

    md = md_table(headers, rows)
    tex = tex_table(headers, rows, "Live A/B DSP Ablation Comparison", "tab:live_dsp_ab")
    return md, tex


def persist_results(
    stage_dir: Path,
    out_dir: Path,
    chunks: List[np.ndarray],
    summaries: List[Dict[str, Any]],
    variant_audio: Dict[str, np.ndarray],
    chunk_rows: List[Dict[str, Any]],
    md_str: str,
    tex_str: str,
    save_wavs: bool,
    meta: Dict[str, Any],
) -> None:
    """Stages all artifacts in RAM first, then persists cleanly to out_dir."""
    if save_wavs:
        raw_6ch = np.concatenate(chunks, axis=1)
        _save_pcm16_wav(raw_6ch, stage_dir / "capture_6ch.wav")
        for vname, wav_mono in variant_audio.items():
            _save_pcm16_wav(wav_mono, stage_dir / f"out_{vname}.wav")

    (stage_dir / "table.md").write_text(md_str + "\n", encoding="utf-8")
    (stage_dir / "tables.tex").write_text(tex_str, encoding="utf-8")
    with open(stage_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "summary": summaries}, f, indent=2)

    if chunk_rows:
        with open(stage_dir / "raw_chunks.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(chunk_rows[0].keys()))
            writer.writeheader()
            writer.writerows(chunk_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in stage_dir.iterdir():
        shutil.copy2(item, out_dir / item.name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live & offline A/B Classical DSP benchmark tool")
    p.add_argument("--wav", type=Path, default=None, help="Existing 6-ch WAV to replay instead of live capture")
    p.add_argument("--live-seconds", type=float, default=20.0, help="Seconds to capture live from mic array")
    p.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="ALSA capture device name")
    p.add_argument("--target-angles", type=str, default="", help="True speaker azimuths e.g. '60' or '0,180'")
    p.add_argument("--with-duofilter", action="store_true", help="Include V4_plus_duofilter stage")
    p.add_argument("--duofilter-model", type=Path, default=None, help="Optional override path to duofilter_stateful.onnx")
    p.add_argument("--vad-threshold", type=float, default=0.50, help="Silero VAD speech probability threshold")
    p.add_argument("--warmup", type=int, default=2, help="Warmup passes per variant before timing")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="Parent output directory")
    p.add_argument("--tag", type=str, default="", help="Optional scenario label appended to output folder")
    p.add_argument("--no-save-wav", action="store_true", help="Skip saving 16-bit WAV audio outputs")
    p.add_argument("--no-save", action="store_true", help="Print table only without writing any files to disk")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target_angles = [float(x.strip()) for x in args.target_angles.split(",") if x.strip()]
    primary_target = target_angles[0] if target_angles else None

    geometry = CircularMicrophoneArray()
    framing = AudioFramingConfig(sample_rate=SAMPLE_RATE)
    vad = SileroVAD(sample_rate=SAMPLE_RATE, threshold=args.vad_threshold)
    _ = vad.is_speech_active(np.zeros((6, CHUNK_SAMPLES), dtype=np.float32))
    monitor_loc = SRPLocalizer(geometry=geometry, framing=framing, max_sources=3)

    chunks, vad_flags = capture_chunks(args.wav, args.device, args.live_seconds, vad, monitor_loc)
    if not chunks:
        print("No chunks captured; exiting.")
        return

    speech_cnt = sum(vad_flags)
    print(f"\n[Phase 2] Evaluating variants on {len(chunks)} chunks ({speech_cnt} speech, {len(chunks) - speech_cnt} pause)...")

    variants = build_variants(geometry, framing, primary_target, args.with_duofilter, args.duofilter_model)
    summaries: List[Dict[str, Any]] = []
    variant_audio: Dict[str, np.ndarray] = {}
    all_chunk_rows: List[Dict[str, Any]] = []

    for var in variants:
        summary, wav_mono, rows = evaluate_variant(var, chunks, vad_flags, target_angles, args.warmup)
        summaries.append(summary)
        variant_audio[var.name] = wav_mono
        all_chunk_rows.extend(rows)

    md_str, tex_str = format_comparison_tables(summaries)
    print("\n" + "=" * 88)
    print("LIVE DSP A/B BENCHMARK SUMMARY (deltas relative to V0_raw_mic0; +dNoise/+dSNR = cleaner)")
    print("=" * 88)
    print(md_str)
    print("=" * 88)

    if args.no_save:
        print("\n[--no-save] Skipped writing files to disk.\n")
        return

    stamp = time.strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    run_dir = args.out / f"live_ab_{stamp}"
    stage_dir = _create_ram_stage_dir()
    try:
        meta = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": str(args.wav) if args.wav else args.device,
            "num_chunks": len(chunks),
            "speech_chunks": speech_cnt,
            "pause_chunks": len(chunks) - speech_cnt,
            "target_angles": target_angles,
            "with_duofilter": args.with_duofilter,
        }
        persist_results(
            stage_dir=stage_dir,
            out_dir=run_dir,
            chunks=chunks,
            summaries=summaries,
            variant_audio=variant_audio,
            chunk_rows=all_chunk_rows,
            md_str=md_str,
            tex_str=tex_str,
            save_wavs=not args.no_save_wav,
            meta=meta,
        )
        print(f"\nSaved report, CSV, LaTeX, and PCM16 WAVs to: {run_dir}\n")
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
