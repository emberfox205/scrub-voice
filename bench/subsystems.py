#!/usr/bin/env python3
# ==============================================================================
# HELPER / RUN COMMANDS:
#   python bench/subsystems.py                 # list every target
#   python bench/subsystems.py asr             # run the ASR benchmark
#   python bench/subsystems.py dsp-ab --wav capture_6ch.wav --target-angles 0,180
# ==============================================================================
"""One entry point for benchmarks and diagnostics that live inside subsystems.

Each subsystem keeps its own benchmark next to its code (src/asr/scripts/,
src/dsp/test/). This file only points at them, so everything can be started
from bench/ without moving or copying subsystem code: the target runs as its
own process from the repository root, and every argument after the target
name is passed through unchanged (`--help` included).

Unit tests need no pointer: `pytest` from the repository root already
collects test/ and every src/<subsystem>/test/ (see testpaths in pyproject.toml).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]


class Target(NamedTuple):
    script: str  # path relative to the repository root
    what: str


TARGETS: Dict[str, Target] = {
    "asr": Target("src/asr/scripts/benchmark.py",
                  "ASR accuracy: production Vosk config, clustered CIs, dev / non-command / noise-only sets"),
    "asr-compare": Target("src/asr/scripts/compare_configs.py",
                          "Paired cluster bootstrap between ASR configs (reads the asr results)"),
    "asr-per-intent": Target("src/asr/scripts/per_intent.py",
                             "Per-intent ASR breakdown of the last asr run"),
    "dsp-ab": Target("src/dsp/test/live_dsp_ab_benchmark.py",
                     "A/B of DSP variants on one live or WAV 6-channel capture (AudioStreamer)"),
    "dsp-ab-plot": Target("src/dsp/test/plot_ab_benchmark.py",
                          "Paper figures (PNG/PDF) from dsp-ab result folders: --input data/dsp/output"),
    "dsp-latency": Target("src/dsp/test/live_latency_diagnostic.py",
                          "2-thread async DSP latency diagnostic (Stage 1/2, queue, RTF), live or offline"),
    "dsp-record": Target("src/dsp/test/record_eval_corpus.py",
                         "Guided 6-channel real-room evaluation corpus recorder (PCM_16 + manifest.json)"),
    "dsp-spectrum": Target("src/dsp/test/plot_spatial_spectrum.py",
                           "SRP localizer spatial-spectrum plots"),
}


def run(name: str, args: List[str]) -> int:
    """Run one target from the repository root; returns its exit code."""
    target = TARGETS[name]
    script = REPO_ROOT / target.script
    if not script.exists():
        print(f"[!] {name}: {target.script} not found", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, str(script), *args], cwd=REPO_ROOT)


def print_targets() -> None:
    print("Subsystem benchmarks and diagnostics (python bench/subsystems.py <name> [args]):\n")
    for name, t in TARGETS.items():
        print(f"  {name:<16} {t.what}\n  {'':<16} -> {t.script}")


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "list"):
        print_targets()
        return 0
    name = sys.argv[1]
    if name not in TARGETS:
        print(f"[!] unknown target '{name}'\n", file=sys.stderr)
        print_targets()
        return 2
    return run(name, sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
