#!/usr/bin/env python3
"""
Guided 6-Channel Real-Room Evaluation Corpus Recorder (Raspberry Pi 4).

Records the 5 frozen 6-channel PCM_16 WAV scenarios defined in
`docs/guides/PAPER_EVALUATION_PLAN.md` using the canonical `AudioStreamer`
(automatic 8->6 TDM slot alignment, DMA-aligned ALSA capture, RAM-first
staging in `/dev/shm`, and clean SIGINT teardown).

Automatically writes `data/dsp/eval_corpus/manifest.json` with ground-truth
metadata (azimuths, durations, peak/RMS diagnostics, and command prompts)
for downstream parameter-choosing sweeps and statistical evaluation.

Usage:
  # Guided full session (all 5 scenarios, ~15 min):
  python3 src/dsp/test/record_eval_corpus.py

  # Re-record a single scenario (e.g., if a take clipped or had a mistake):
  python3 src/dsp/test/record_eval_corpus.py --only same_azimuth_takeover

  # Customize doctor azimuth or output directory:
  python3 src/dsp/test/record_eval_corpus.py --doctor-angle 0 --out-dir data/dsp/eval_corpus
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

# Dynamic path resolution
TEST_DIR = Path(__file__).resolve().parent
DSP_DIR = TEST_DIR.parent
SRC_DIR = DSP_DIR.parent
REPO_ROOT = SRC_DIR.parent

for p in (REPO_ROOT, SRC_DIR, DSP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from source.audio_streamer import AudioStreamer

DEVICE = "plughw:seeed8micvoicec,0"
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.5
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "dsp" / "eval_corpus"


def _build_scenarios(doctor_angle: float) -> List[Dict[str, Any]]:
    a0 = doctor_angle % 360.0
    a90 = (doctor_angle + 90.0) % 360.0
    a180 = (doctor_angle + 180.0) % 360.0
    a270 = (doctor_angle + 270.0) % 360.0
    return [
        {
            "name": "enroll_doctor",
            "duration_sec": 10.0,
            "active_angles": [a0],
            "doctor_angle": a0,
            "impostor_angles": [],
            "setup": f"Doctor ONLY at {a0:.0f}° (~1.0 m). Turn OFF all side speakers.",
            "instructions": [
                "Speak naturally in English for 8-10 seconds (used ONLY for doctor_profile.npy).",
                "Example: 'Hello, I am the lead surgeon calibrating the intraoperative voice assistant.'",
            ],
            "prompts": [],
        },
        {
            "name": "doctor_solo",
            "duration_sec": 40.0,
            "active_angles": [a0],
            "doctor_angle": a0,
            "impostor_angles": [],
            "setup": f"Doctor ONLY at {a0:.0f}° (~1.0 m). Turn OFF all side speakers.",
            "instructions": [
                "Read 6 SHORT commands (~2.5s silence between each):",
                "  1) 'Scalpel'   2) 'Suction'   3) 'Forceps'   4) 'Clamp'   5) 'Zoom in'   6) 'Next slice'",
                "Then read 6 LONGER commands (~2.5s silence between each; pause ~0.7s at '...'):",
                "  7) 'Hand me the scalpel'      8) 'Open CT scan'            9) 'Zoom in two times'",
                " 10) 'Hand me ... the forceps' 11) 'Open ... the MRI scan'  12) 'Switch to ... axial view'",
            ],
            "prompts": [
                "scalpel",
                "suction",
                "forceps",
                "clamp",
                "zoom in",
                "next slice",
                "hand me the scalpel",
                "open ct scan",
                "zoom in two times",
                "hand me the forceps",
                "open the mri scan",
                "switch to axial view",
            ],
        },
        {
            "name": "doctor_masked",
            "duration_sec": 30.0,
            "active_angles": [a0],
            "doctor_angle": a0,
            "impostor_angles": [],
            "setup": f"[Optional] Doctor WEARING A SURGICAL MASK at {a0:.0f}° (~1.0 m). Side speakers OFF.",
            "instructions": [
                "Put on a surgical mask and read the surgical commands (~2s silence between each):",
                "  'Scalpel' · 'Suction' · 'Forceps' · 'Hand me the scalpel' · 'Open CT scan' · 'Zoom in two times'",
                "Measures real surgical-mask attenuation on ECAPA cosine similarity and Vosk WER.",
            ],
            "prompts": [
                "scalpel",
                "suction",
                "forceps",
                "hand me the scalpel",
                "open ct scan",
                "zoom in two times",
            ],
        },
        {
            "name": "impostor_solo",
            "duration_sec": 40.0,
            "active_angles": [a180],
            "doctor_angle": None,
            "impostor_angles": [a180],
            "setup": f"Impostor voice(s) ONLY at {a180:.0f}° (~1.0-1.2 m). Doctor stays SILENT.",
            "instructions": [
                "Play 1-2 different non-Doctor voices (e.g., ~20s each) speaking clear English / commands.",
                "Paired with doctor_solo.wav to compute ROC/DET curve, EER, FAR, and FRR.",
            ],
            "prompts": [],
        },
        {
            "name": "impostor_extra",
            "duration_sec": 30.0,
            "active_angles": [a90],
            "doctor_angle": None,
            "impostor_angles": [a90],
            "setup": f"[Optional] 1-2 MORE distinct impostor voices at {a90:.0f}° (~1.0-1.2 m). Doctor stays SILENT.",
            "instructions": [
                "Play 1-2 different voices (different gender/timbre from impostor_solo) to broaden ROC/EER coverage.",
            ],
            "prompts": [],
        },
        {
            "name": "multi_talker_overlap",
            "duration_sec": 45.0,
            "active_angles": [a0, a90, a180, a270],
            "doctor_angle": a0,
            "impostor_angles": [a90, a180, a270],
            "setup": (
                f"Doctor at {a0:.0f}° + 3 distinct side speakers at {a90:.0f}°, {a180:.0f}°, {a270:.0f}° "
                "(+ optional OR ambient noise)."
            ),
            "instructions": [
                "Unpause all 3 side speakers (3 distinct voices) before pressing Enter.",
                "Read surgical commands from 0° with ~2s gaps; optionally tap two metal utensils once or twice for clank stress.",
                "Used for paired Pi 4 Sync vs. Async (K=3 vs K=4) latency, multi-source recall, and noisy WER.",
            ],
            "prompts": [
                "scalpel",
                "hand me the scalpel",
                "open ct scan",
                "zoom in two times",
                "suction",
                "hand me the forceps",
                "open the mri scan",
                "switch to axial view",
            ],
        },
        {
            "name": "same_azimuth_takeover",
            "duration_sec": 25.0,
            "active_angles": [a0],
            "doctor_angle": a0,
            "impostor_angles": [a0],
            "setup": f"BOTH Doctor and an impostor speaker positioned at {a0:.0f}° (same azimuth!). Side speakers OFF.",
            "instructions": [
                "Follow the live on-screen cues during the 25s recording:",
                "  0-2s  : Stay SILENT",
                "  2-8s  : Doctor speaks continuously at 0° (latches track)",
                "  8-9s  : Doctor stops (< 1s gap so hangover does NOT reset latch)",
                "  9-23s : Impostor speaks continuously from the EXACT SAME 0° position!",
                "Used for sliding_window_chunks (1.5 / 2.0 / 2.5 / 3.0s) takeover-latency ablation.",
            ],
            "prompts": [],
            "cues": [
                (0.0, "SILENCE (wait 2s)..."),
                (2.0, ">>> DOCTOR SPEAK NOW at 0° (until 8s) <<<"),
                (8.0, "--- DOCTOR STOP! Switch to IMPOSTOR (<1s gap) ---"),
                (9.0, ">>> IMPOSTOR SPEAK NOW at 0° (until 23s) <<<"),
                (23.0, "SILENCE (finishing)..."),
            ],
        },
    ]


def _stage_and_persist(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)


def _record_one(
    scenario: Dict[str, Any],
    device: str,
    out_dir: Path,
    stage_dir: Path,
) -> Dict[str, Any]:
    name = scenario["name"]
    duration_sec = float(scenario["duration_sec"])
    num_chunks = int(round(duration_sec / CHUNK_DURATION))
    cues: List[tuple[float, str]] = scenario.get("cues", [])

    print("\n" + "=" * 82)
    print(f"SCENARIO: {name} ({duration_sec:.0f} s, 6-ch PCM_16 @ {SAMPLE_RATE} Hz)")
    print(f"SETUP   : {scenario['setup']}")
    print("-" * 82)
    for line in scenario["instructions"]:
        print(f"  {line}")
    print("=" * 82)

    resp = input("Press [Enter] to start 3-2-1 countdown (or type 's' to skip): ").strip().lower()
    if resp == "s":
        print(f"  -> Skipped {name}.")
        return {"skipped": True}

    for sec in (3, 2, 1):
        print(f"  Starting in {sec}...", flush=True)
        time.sleep(1.0)
    print("  ● RECORDING...", flush=True)

    chunks: List[np.ndarray] = []
    cue_idx = 0
    streamer = AudioStreamer(
        device=device,
        sample_rate=SAMPLE_RATE,
        chunk_duration=CHUNK_DURATION,
    )
    with streamer:
        _ = streamer.read_chunk()  # Discard initial ADC transient
        for i in range(num_chunks):
            elapsed = i * CHUNK_DURATION
            while cue_idx < len(cues) and elapsed >= cues[cue_idx][0]:
                print(f"\n  [{elapsed:4.1f}s] {cues[cue_idx][1]}", flush=True)
                cue_idx += 1
            chunk = streamer.read_chunk()
            chunks.append(chunk)
            if not cues and (i + 1) % 4 == 0:
                print(f"  ... {(i + 1) * CHUNK_DURATION:4.1f}s / {duration_sec:.0f}s", flush=True)

    audio_6ch = np.concatenate(chunks, axis=1)  # Shape: (6, N) float32
    peak = float(np.max(np.abs(audio_6ch)))
    rms_per_mic = [round(float(np.sqrt(np.mean(audio_6ch[m] ** 2))), 5) for m in range(audio_6ch.shape[0])]

    wav_stage = stage_dir / f"{name}.wav"
    wav_dst = out_dir / f"{name}.wav"
    # soundfile expects shape (num_samples, num_channels)
    sf.write(str(wav_stage), audio_6ch.T, SAMPLE_RATE, subtype="PCM_16")
    _stage_and_persist(wav_stage, wav_dst)

    print(f"  ✓ Saved {wav_dst} ({audio_6ch.shape[1] / SAMPLE_RATE:.1f}s, peak={peak:.3f}, mic_rms={rms_per_mic})")
    if peak >= 0.95:
        print("  ⚠️ WARNING: Peak >= 0.95 (possible clipping! Consider lowering alsamixer gain and re-recording with --only).")
    elif peak < 0.02:
        print("  ⚠️ WARNING: Peak < 0.02 (very quiet signal! Check microphone gain / speaker volume).")

    return {
        "file": f"{name}.wav",
        "duration_sec": round(audio_6ch.shape[1] / float(SAMPLE_RATE), 2),
        "sample_rate": SAMPLE_RATE,
        "channels": int(audio_6ch.shape[0]),
        "subtype": "PCM_16",
        "active_angles": scenario["active_angles"],
        "doctor_angle": scenario["doctor_angle"],
        "impostor_angles": scenario["impostor_angles"],
        "prompts": scenario["prompts"],
        "peak_amplitude": round(peak, 4),
        "mic_rms": rms_per_mic,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Guided 6-channel real-room evaluation corpus recorder (Pi 4)")
    parser.add_argument("--device", type=str, default=DEVICE, help="ALSA capture device (default: plughw:seeed8micvoicec,0)")
    parser.add_argument("--doctor-angle", type=float, default=0.0, help="Doctor azimuth in degrees (default: 0.0)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Persistent output directory")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        choices=[
            "enroll_doctor",
            "doctor_solo",
            "doctor_masked",
            "impostor_solo",
            "impostor_extra",
            "multi_talker_overlap",
            "same_azimuth_takeover",
        ],
        help="Record or re-record only one scenario",
    )
    parser.add_argument("--room-notes", type=str, default="", help="Optional room description (dimensions, distance, mask)")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path("/dev/shm/scrub_eval_corpus") if Path("/dev/shm").is_dir() else out_dir
    stage_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "sample_rate": SAMPLE_RATE,
            "channels": 6,
            "subtype": "PCM_16",
            "doctor_angle": args.doctor_angle,
            "room_notes": args.room_notes,
            "scenarios": {},
        }
    if args.room_notes:
        manifest["room_notes"] = args.room_notes

    scenarios = _build_scenarios(args.doctor_angle)
    if args.only:
        scenarios = [s for s in scenarios if s["name"] == args.only]

    print(f"\nEvaluation Corpus Recorder -> Output: {out_dir} (RAM staging: {stage_dir})")
    for sc in scenarios:
        meta = _record_one(sc, device=args.device, out_dir=out_dir, stage_dir=stage_dir)
        if not meta.get("skipped"):
            manifest["scenarios"][sc["name"]] = meta
            manifest_stage = stage_dir / "manifest.json"
            manifest_stage.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _stage_and_persist(manifest_stage, manifest_path)

    print(f"\n✓ Recording session complete. Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
