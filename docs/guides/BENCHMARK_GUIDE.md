# Benchmark Guide — Modular Suite & Master Orchestrator

> **Project:** `scrub-voice` — Offline Edge Intraoperative Surgical Voice Assistant  
> **Target Hardware:** Raspberry Pi 4 Model B (Quad-core ARM Cortex-A72 @ 1.5 GHz, 4 GB RAM)  
> **Document Role:** Practical operational manual for executing the modular benchmark suite, interpreting metrics, running sweeps, and generating publication artifacts.

---

## Quick CLI Reference

| Scope | Command |
| :--- | :--- |
| **Fast CI/CD Smoke (< 5s)** | `python bench/bench_smoke.py` |
| **Smoke + SetFit Weights** | `python bench/bench_smoke.py --with-nlu` |
| **IPC Microbenchmark** | `python bench/bench_ipc.py --reps-ipc 500 --out results/ipc` |
| **DSP Timing + Sim Sanity Check** | `python bench/bench_dsp.py --synthetic 4 --reps 50 --out results/dsp` |
| **Isolated NLU Sweep** | `python bench/bench_nlu.py --reps-nlu 5 --nlu-thread-sweep --out results/nlu` |
| **List subsystem benchmarks** | `python bench/subsystems.py` |
| **ASR Eval (owned by `src/asr`)** | `python bench/subsystems.py asr` |
| **E2E Pipeline Ablation** | `python bench/bench_e2e.py --synthetic 10 --snr-sweep 15,10,5,0 --out results/e2e` |
| **Live Capture A/B (Pi 4, owned by `src/dsp`)** | `python3 bench/subsystems.py dsp-ab --live-seconds 20 --target-angles 60` |
| **2-Hour Soak Test** | `python bench/bench_soak.py --soak-minutes 120 --synthetic 10 --out results/soak` |
| **Master Orchestrator** | `python bench/benchmark_suite.py --manifest data/asr/bench_manifest.jsonl --noise-wav data/bench/noise/<type>.wav --scope both --baselines --seeds 3 --tag paper_eval --out results/full_eval` |

---

> **What is a result and what is not:** the simulated array (`common/acoustics.py`) is anechoic, uses the same array model as the localizer, and adds spatially white noise. Use it only to check wiring (geometry, steering, signs) and for timing. DSP quality for a report or paper comes from real recordings, scored through WER and command accuracy in `bench_e2e.py` (see `docs/reports/` for the evaluation plan). Components labelled `repo_*` are always the repo code: if one cannot be built it is skipped and listed, never replaced by a baseline.

> **Data:** the labelled manifest in the repo is `data/asr/bench_manifest.jsonl`. Real OR noise beds (`data/bench/noise/`) are not recorded yet; without `--noise-wav` the SNR sweeps use synthetic OR-like noise. Mic geometry for simulated audio comes from the production `CircularMicrophoneArray` via `src/common/audio_config.py`, and real array clips get noise mixed in at each SNR of the sweep.

## 1. Suite Architecture & Runner Hierarchy

To allow rapid feedback during development, isolated stage profiling, and reproducible research benchmarks, the evaluation harness is partitioned into specialized modules:

```text
bench/
├── benchmark_suite.py           # Unified Master Orchestrator (100% CLI compatibility)
├── subsystems.py            # Pointers to benchmarks owned by subsystems (src/asr, src/dsp)
├── bench_denoiser_eval.py       # Denoiser variants -> Vosk -> NLU comparison
├── bench_smoke.py           # Fast CI/CD Smoke Test (< 5s runtime, synthetic audio)
├── bench_ipc.py             # ZeroMQ IPC Transport & Command Dispatcher microbenchmark
├── bench_dsp.py             # DSP stage timing (RTF) + simulation sanity check
├── bench_nlu.py             # Isolated NLU Runner (SetFit, Slots, Schema, Thread Scaling)
├── bench_e2e.py             # End-to-End Pipeline (Post-Speech Latency, Ablations, Paired Tests)
├── bench_soak.py            # Multi-hour Stress & Memory Leak Burn-in Test
└── common/
    ├── stats.py             # Bootstrapped CIs, Wilson score, Holm-Bonferroni, Wilcoxon
    ├── acoustics.py         # Plane-wave circular array simulation, synthetic audio, SI-SDR
    ├── telemetry.py         # Per-core CPU %, RSS tracking, SoC temp, throttle flags
    ├── registry.py          # Lazy component factory with load-time and RSS accounting
    ├── reporting.py         # LaTeX booktabs, Markdown tables, CDF figures, CSV/JSON
    └── rig.py               # In-process ZeroMQ PUSH/SUB Dispatcher fixture
```

---

## 2. Edge Performance Budgets & Real-Time Thresholds

Every runner checks observed measurements against the formal system budgets defined in `common/registry.py`:

| Metric | Budget | Description | Validated By |
| :--- | :--- | :--- | :--- |
| **DSP RTF (p95)** | $\le 0.50$ | Real-time factor per 0.5 s audio chunk | `bench_dsp`, `bench_e2e` |
| **ASR Finalize** | $\le 150\text{ ms}$ | Time from end-of-speech to final transcript | `src/asr/scripts/benchmark.py`, `bench_e2e` |
| **NLU Latency** | $\le 180\text{ ms}$ (Pi 4) | Embedding + SetFit classification + slot extraction | `bench_nlu`, `bench_e2e` |
| **IPC Transit** | $\le 5.0\text{ ms}$ | ZeroMQ PUSH $\rightarrow$ PULL one-way transit | `bench_ipc` |
| **Dispatcher Round-Trip** | $\le 5.0\text{ ms}$ | NLU PUSH $\rightarrow$ Command Bus PUB | `bench_ipc`, `bench_e2e` |
| **E2E Post-Speech** | $\le 500\text{ ms}$ | Last chunk DSP + ASR finalize + NLU + IPC | `bench_e2e` |
| **Peak Memory (RSS)** | $\le 800\text{ MB}$ | Total system resident memory footprint | `bench_soak`, `benchmark_suite` |
| **Memory Leak Drift** | $< 5.0\text{ MB/h}$ | Linear regression slope over process RSS | `bench_soak` |

---

## 3. Subsystem Benchmark Runners

Benchmarks that a subsystem owns stay next to its code; `bench/subsystems.py` points at them so all of them start from `bench/` (`python bench/subsystems.py` lists them; arguments after the name are passed through). Unit tests need no pointer: `pytest` from the repository root collects `test/` and every `src/<subsystem>/test/`.

### 3.1 Fast CI/CD Smoke Test (`bench_smoke.py`)
Validates acoustic plane-wave simulation, circular array steering, ZeroMQ dispatcher round-trip, statistical mathematics, and lexical normalization in **$< 5$ seconds** without requiring soundcards or model weights.

```bash
# Standard smoke check (< 5s):
python bench/bench_smoke.py

# Include full SetFit neural weight loading:
python bench/bench_smoke.py --with-nlu
```

### 3.2 IPC Transport & Dispatcher Microbenchmark (`bench_ipc.py`)
Evaluates POSIX IPC (`ipc://`), TCP loopback (`tcp://127.0.0.1`), and raw `AF_UNIX` socketpairs across command envelopes (256 B), small payloads (4 KB), and audio chunks (32 KB):
* **One-Way Transit Latency:** Mean, p50, p95, p99 across `--reps-ipc` iterations.
* **Throughput:** Sustained message rate (msgs/sec) under burst pressure.
* **HWM Burst & Drop Policy:** Tests socket resilience under 200 non-blocking sends.
* **Malformed Payload Containment:** Sends 8 corrupt envelopes (truncated, bad types, missing keys) and asserts all route to `ERROR` topic with zero leaks.

```bash
python bench/bench_ipc.py --reps-ipc 500 --out results/ipc
```

### 3.3 DSP Benchmark (`bench_dsp.py`)
Two parts, for the beamformers (`ref_channel`, `ref_srp_das`, `repo_beamformer`) and denoisers (`passthrough`, `spectral_gate`, `noisereduce`, `deepfilternet`, `repo_denoiser`):
* **Stage timing (reportable on the Pi 4):** chunks audio into 0.5 s frames; reports latency, RTF p95/p99, deadline miss rate (RTF $> 1.0$) and CPU-to-wall ratio.
* **Simulation sanity check (not a result):** one simulated scene per clip at `--sim-snr` (default 10 dB). Each beamformer must find the source within $15^\circ$ and improve SI-SDR; denoisers are reset between clips. A FAIL here means a wiring bug, such as a mirrored array.

```bash
# Timing + sanity check, no data needed:
python bench/bench_dsp.py --synthetic 4 --reps 50

# Timing on a real 6-channel capture (sanity check off):
python bench/bench_dsp.py --wav capture_6ch.wav --synthetic 0 --reps 200
```

### 3.4 Isolated NLU Benchmark (`bench_nlu.py`)
Evaluates SetFit intent classification, slot extraction, and schema compliance:
* **Metrics:** Intent accuracy, slot exact match, OOD False Accept Rate (FAR), and In-Domain False Reject Rate (FRR) with Wilson 95% score intervals.
* **Thread Scaling Sweep (`--nlu-thread-sweep`):** Profiles inference latency across 1 thread (core-pinned), 2 threads, and 3 threads.
* **Paired Baseline Test:** Runs Wilcoxon signed-rank test against TF-IDF baseline if `--nlu-train` is provided.

```bash
python bench/bench_nlu.py --reps-nlu 5 --nlu-thread-sweep --out results/nlu
```

### 3.5 ASR Benchmark
ASR accuracy is measured by the ASR subsystem's own `src/asr/scripts/benchmark.py` (start it with `python bench/subsystems.py asr` or `benchmark_suite.py --stages asr`): production Vosk config, speaker-clustered bootstrap CIs, grammar leakage check, and the dev, non-command and noise-only clip sets. See `ASR_GUIDE.md`.

---

## 4. System-Level & Operational Runners

### 4.1 End-to-End Pipeline & Ablation Matrix (`bench_e2e.py`)
Streams 0.5 s chunks concurrently through DSP, feeds chunks into ASR, and on the final chunk triggers ASR finalization, NLU classification, and Dispatcher round-trip:
* **Ablation Variants:**
  * `ours`: DAS beamformer + Stateful DuoFilter + production Vosk config + SetFit
  * `base_spectral_gate`: DAS beamformer + classical spectral gate
  * `ablate_no_dsp`: Raw Mic 0 + Passthrough + Vosk grammar + SetFit
  * `ablate_bf_only`: DAS beamformer + Passthrough + Vosk grammar + SetFit
  * `ablate_dn_only`: Raw Mic 0 + Stateful DuoFilter + Vosk grammar + SetFit
  * `base_deepfilternet`: DeepFilterNet denoiser baseline
  * `base_vosk_openvocab`: Unconstrained open-vocabulary baseline
  * `base_whisper`: OpenAI Whisper `tiny.en` baseline
* **Statistical Rigor:** Performs paired Wilcoxon signed-rank tests across identical noise seeds with Holm-Bonferroni correction.

```bash
python bench/bench_e2e.py --synthetic 10 --snr-sweep 15,10,5,0 --out results/e2e
```

### 4.2 Live Hardware Capture
Live capture and A/B comparison of DSP variants on one real recording is done by `src/dsp/test/live_dsp_ab_benchmark.py`, which uses the canonical `AudioStreamer`. Its 6-channel capture can then be fed to `bench_dsp.py --wav` (timing) or added to a manifest for `bench_e2e.py`.

### 4.3 Multi-Hour Soak & Memory Leak Test (`bench_soak.py`)
Continuous streaming burn-in test designed to verify clinical reliability over extended surgical durations:
* **Memory Leak Detection:** Calculates the linear regression slope ($\text{MB/h}$) of resident memory (RSS). Passes if slope $< 5.0\text{ MB/h}$ and peak RSS $\le 800\text{ MB}$.
* **Latency Drift:** Calculates latency slope ($\text{ms/h}$) to verify no queuing backlogs form over time.
* **Thermal & Hardware Telemetry:** Continuously queries SoC core temperature and `vcgencmd get_throttled` for under-voltage or thermal throttling flags.

```bash
python bench/bench_soak.py --soak-minutes 120 --synthetic 10 --out results/soak
```

---

## 5. Master Orchestrator (`bench/benchmark_suite.py`)

The root `benchmark_suite.py` orchestrates any combination of stages and generates publication-grade tables and plots:

```bash
python bench/benchmark_suite.py \
  --manifest data/asr/bench_manifest.jsonl \
  --noise-wav data/bench/noise/<type>.wav \
  --scope both \
  --baselines \
  --seeds 3 \
  --tag paper_eval \
  --out results/full_eval
```

### Key Execution Options:
* `--stages <dsp,nlu,ipc,asr>`: Comma-separated list of isolated stages to run (default: `dsp,nlu,ipc`; `asr` runs `src/asr/scripts/benchmark.py`).
* `--scope <isolated|e2e|both>`: Run isolated subsystem benchmarks, end-to-end pipeline, or both.
* `--baselines`: Automatically include external comparison engines (`deepfilternet`, `whisper`, `vosk_open`, `tfidf_logreg`).
* `--seeds <N>`: Number of independent noise realizations and speaker azimuth angles (default: 3).
* `--soak-minutes <M>`: Attach a soak test of $M$ minutes to the end of the run.

---

## 6. Interpreting Benchmark Output Artifacts

All outputs are saved to `results/bench_<timestamp>[_tag]/`:

| Output File | Format | Purpose & Contents |
| :--- | :--- | :--- |
| **`report.json`** | JSON | Machine-readable results: hardware info, arguments, per-stage percentiles, confidence intervals, and budget PASS/FAIL flags. |
| **`raw_<stage>.csv`** | CSV | Per-sample raw measurements for plotting and regression in R or pandas. |
| **`table_budgets.tex`** | LaTeX | Booktabs formatted table verifying all subsystem metrics against edge hardware budgets. |
| **`table_ablation.tex`** | LaTeX | Statistical comparison of pipeline variants with paired Wilcoxon $p$-values. |
| **`tables.md`** | Markdown | Human-readable Markdown tables summarizing all experimental findings. |
| **`fig_e2e_latency_cdf.png`** | PNG / PDF | Cumulative distribution plot of post-speech latency across variants with the 500 ms budget line. |
| **`fig_wer_vs_snr.png`** | PNG / PDF | Multi-curve graph showing Word Error Rate resilience across SNR degradation. |
| **`live_capture.wav`** | WAV | Raw multi-channel recording saved during `--mode live` runs. |

---

## 7. Implementation Reference & Assumptions

### 7.1 Dataset Manifest Schema (`--manifest`, JSONL)

One utterance per line:

```json
{"audio": "clips/a.wav", "text": "zoom in two times", "intent": "zoom_display", "status": "EXECUTE", "slots": {"direction": "IN", "factor": 2.0}, "azimuth": 30}
```

- `audio` is resolved relative to the manifest and resampled to 16 kHz.
- **Mono clean audio** triggers far-field plane-wave circular array simulation (`--mic-radius`, default `0.043 m`, `diffuse_ratio` default `0.5` + directional interferer 60°–300° away), providing ground truth for the DSP sanity check (wiring only, not a quality result).
- **Multichannel audio** is treated as a real array recording: no clean reference, so latency, WER and NLU metrics apply. In E2E SNR conditions, noise is mixed in on top of the recording, so the labelled SNR is an upper bound.
- `status` is `EXECUTE` or `OUT-OF-DOMAIN` (OOD items are scored on rejection).

### 7.2 Plugin Contract & Statistical Methodology

- **Plugins:** Attach custom repo components via `--plugin repo_beamformer=src.dsp.<module>:<Class>`, `--plugin repo_denoiser=src.dsp.denoise.<module>:<Class>`, or `--plugin repo_asr=src.asr.<module>:<Class>`.
- **Statistics:** Latency/RTF/SI-SDR report mean, std, min, max, p50, p90, p95, p99, and 95% percentile-bootstrap CIs; WER uses 1,000-sample bootstrap CIs; proportions (accuracy, FAR, FRR, slot match) use Wilson 95% score intervals; variant comparisons use paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across identical `--seeds`.
- **Resource Instrumentation:** `ResourceSampler` polls per-core CPU %, process/child RSS, SoC temperature (`/sys/class/thermal`), and `vcgencmd get_throttled` flags at 250 ms intervals.
- **Limitations:** Simulated sweeps assume far-field plane waves without reverberation or moving talkers; complement simulated sweeps with real multichannel recordings or `--mode live` captures.

