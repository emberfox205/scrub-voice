# Benchmark Guide — scrub-voice

> **Project:** `scrub-voice` — Offline Edge Intraoperative Surgical Voice Assistant
> **Target Hardware:** Raspberry Pi 4 Model B (4× Cortex-A72 @ 1.5 GHz, 4 GB RAM)
> **Document Role:** How to run the benchmarks, what each one measures, and which numbers may be reported.
> **Related:** `TESTING_GUIDE.md` (correctness tests and debug tools). The evaluation plan for a paper (experiments, metrics, recordings to collect) is in the [benchmark validity review](https://claude.ai/artifact/3yeizh1FGXNEc2KLoY2WQd) (2026-12-08).

---

## 1. What is a result and what is not

| Kind of number | Where it comes from | May be reported? |
| :--- | :--- | :--- |
| Timing, RTF, memory, IPC latency, soak drift | Any runner, measured on the Raspberry Pi 4 | Yes, with hardware, CPU governor and temperature stated |
| WER, intent accuracy, command success | `bench_e2e.py` / `src/asr/scripts/benchmark.py` on **real, held-out recordings** | Yes |
| DSP quality and DOA on simulated audio | `bench_dsp.py` sanity check | **No**: wiring check only |
| Anything from `--synthetic N` clips | Harmonic buzz, not speech | **No**: harness checks only |
| Anything from `bench_denoiser_eval.py` | Files the denoiser was tuned on | **No**: design notes only |

Why the simulation is not a result: `common/acoustics.py` models an anechoic room with pure plane-wave delays, uses the same array geometry as the localizer, and adds noise that is independent on every mic. That makes beamforming and DOA look far better than in a real room. It is still useful: it caught the mirrored-array bug.

Components labelled `repo_*` are always the repo code. If one cannot be built, it is **skipped and listed** under "Skipped components"; it is never silently replaced by a baseline.

---

## 2. Quick CLI Reference

| Purpose | Command |
| :--- | :--- |
| Harness smoke test (< 5 s, CI) | `python bench/bench_smoke.py` |
| DSP stage timing + sim sanity check | `python bench/bench_dsp.py --synthetic 4 --reps 50 --out results/dsp` |
| DSP timing on a real capture | `python bench/bench_dsp.py --wav capture_6ch.wav --synthetic 0 --reps 200` |
| NLU accuracy, OOD rejection, latency | `python bench/bench_nlu.py --nlu-eval <held_out>.jsonl --reps-nlu 5 --out results/nlu` |
| End-to-end ablation on real clips | `python bench/bench_e2e.py --manifest data/asr/bench_manifest.jsonl --snr-sweep 15,5 --out results/e2e` |
| IPC microbenchmark | `python bench/bench_ipc.py --reps-ipc 500 --out results/ipc` |
| Soak test (2 h) | `python bench/bench_soak.py --soak-minutes 120 --manifest data/asr/bench_manifest.jsonl` |
| Several stages in one run | `python bench/benchmark_suite.py --manifest data/asr/bench_manifest.jsonl --scope both --tag paper_eval` |
| List subsystem-owned benchmarks | `python bench/subsystems.py` |
| ASR accuracy (owned by `src/asr`) | `python bench/subsystems.py asr` |
| Live capture A/B on the Pi (owned by `src/dsp`) | `python3 bench/subsystems.py dsp-ab --live-seconds 20 --target-angles 60` |

Every runner accepts `--help`. Results go to `results/` (gitignored).

---

## 3. Layout

```text
bench/
├── benchmark_suite.py      # Runs several stages in one go (dsp, nlu, ipc, asr, e2e, soak)
├── subsystems.py           # Pointers to benchmarks that live inside subsystems
├── bench_smoke.py          # < 5 s harness check, no hardware or data needed
├── bench_dsp.py            # DSP stage timing + simulation sanity check
├── bench_nlu.py            # NLU accuracy, OOD, slots, schema, latency, thread sweep
├── bench_e2e.py            # End-to-end ablation matrix, latency breakdown, paired tests
├── bench_ipc.py            # ZeroMQ transport, dispatcher round trip, HWM, malformed payloads
├── bench_soak.py           # Long run: RSS leak rate, latency drift, thermal throttling
├── bench_denoiser_eval.py  # Denoiser settings -> Vosk -> NLU on the tuning files
└── common/
    ├── acoustics.py        # Plane-wave array simulation, synthetic audio, SI-SDR, manifest loading
    ├── registry.py         # Components + baselines, budgets, no silent fallbacks
    ├── stats.py            # Bootstrap CIs, Wilson intervals, Wilcoxon, Holm, WER
    ├── telemetry.py        # CPU, RSS, SoC temperature, throttle flags
    ├── reporting.py        # JSON, CSV, Markdown/LaTeX tables, latency CDF
    └── rig.py              # In-process ZeroMQ dispatcher fixture
```

Benchmarks owned by a subsystem stay next to its code and are started through `bench/subsystems.py` (arguments after the name are passed through):

| Name | Script | What it does |
| :--- | :--- | :--- |
| `asr` | `src/asr/scripts/benchmark.py` | ASR accuracy: production Vosk config, speaker-clustered CIs, dev / non-command / noise-only sets |
| `asr-compare` | `src/asr/scripts/compare_configs.py` | Paired cluster bootstrap between ASR configs |
| `asr-per-intent` | `src/asr/scripts/per_intent.py` | Per-intent breakdown of the last ASR run |
| `dsp-ab` | `src/dsp/test/live_dsp_ab_benchmark.py` | A/B of DSP variants on one live or WAV capture (`AudioStreamer`) |
| `dsp-ab-plot` | `src/dsp/test/plot_ab_benchmark.py` | Ablation figures (PNG, `--pdf` for vector) from `live_ab_*` folders written by `dsp-ab` |
| `dsp-latency` | `src/dsp/test/live_latency_diagnostic.py` | 4-gate DSP latency diagnostic |
| `dsp-spectrum` | `src/dsp/test/plot_spatial_spectrum.py` | SRP localizer spatial-spectrum plots |

---

## 4. Budgets

Defined in `bench/common/registry.py` (`BUDGETS`) and checked in every report:

| Metric | Budget | Checked by |
| :--- | :--- | :--- |
| DSP RTF (p95) per 0.5 s chunk | ≤ 0.50 | `bench_dsp`, `bench_e2e` |
| ASR finalize | ≤ 150 ms | `bench_e2e` |
| NLU latency (p95) | ≤ 180 ms | `bench_nlu`, `bench_e2e` |
| IPC one-way / dispatcher round trip | ≤ 5 ms | `bench_ipc`, `bench_e2e` |
| E2E post-speech (p95) | ≤ 500 ms (stretch 300 ms) | `bench_e2e` |
| Peak RSS | ≤ 800 MB | `bench_soak`, `benchmark_suite` |
| Memory leak drift | < 5 MB/h | `bench_soak` |

The E2E figure is compute time only: last-chunk DSP + ASR finalize + NLU + IPC (+ `--vad-hangover-ms`). It leaves out the up-to-0.5 s wait for a chunk to fill and queueing between supervisor processes. The real speech-offset-to-command latency must be measured on the Pi with the full supervisor stack.

---

## 5. Runners

### 5.1 `bench_smoke.py`
Checks the simulation, steering, dispatcher round trip, statistics and normalizer in under 5 s, without soundcards or model weights. `--with-nlu` also loads the SetFit model. CI only; never report its numbers.

### 5.2 `bench_dsp.py`
For beamformers (`ref_channel`, `ref_srp_das`, `repo_beamformer`) and denoisers (`passthrough`, `spectral_gate`, `noisereduce`, `deepfilternet`, `repo_denoiser`):
* **Stage timing:** latency, RTF mean/p95/p99, deadline misses (RTF > 1), CPU/wall ratio per 0.5 s chunk. The timing stream is `--wav` if given, else simulated clips.
* **Simulation sanity check:** one scene per clip at `--sim-snr` (default 10 dB). Each beamformer must find the source within 15° and raise SI-SDR, otherwise FAIL (a wiring bug). Denoisers are reset between clips.

DSP quality for a report is measured on real recordings, through WER and command accuracy in `bench_e2e.py`, or with `subsystems.py dsp-ab`.

### 5.3 `bench_nlu.py`
Intent accuracy, OOD false-accept and in-domain false-reject rates, slot exact match (Wilson 95% intervals), schema validity, latency, and `--nlu-thread-sweep` (1 pinned, 2, 3 threads). `--nlu-train` adds a TF-IDF + logistic regression baseline.

Without `--nlu-eval` it uses 17 built-in sentences, at least one of which is also in `src/nlu/dictionaries/intent_corpus.json`. For a report, pass a held-out set of 300+ utterances (100+ out-of-domain) that does not overlap the training corpus. For paired correct/incorrect comparisons, McNemar's test is the right test; the built-in Wilcoxon test is only indicative.

### 5.4 `bench_e2e.py`
Streams each clip through beamformer → denoiser → ASR → NLU → dispatcher and scores WER, intent accuracy, slot match, latency per stage and DOA. Variants:

| Variant | Beamformer | Denoiser | ASR |
| :--- | :--- | :--- | :--- |
| `ours` | repo DAS | repo DuoFilter | production Vosk config |
| `ablate_no_dsp` | mic 0 | none | same |
| `ablate_bf_only` | repo DAS | none | same |
| `ablate_dn_only` | mic 0 | repo DuoFilter | same |
| `base_spectral_gate` | repo DAS | spectral gate | same |
| `base_shield_10db` | repo DAS | DuoFilter, split-band, 10 dB limit | same |
| `--baselines` adds | | DeepFilterNet, noisereduce; Vosk open vocabulary; Whisper `tiny.en` | |

All variants see identical noise for a given seed. Comparisons against `ours` use paired Wilcoxon tests with Holm correction. Note that repeated seeds of one clip are not independent samples; CIs from a few clips are too narrow.

`--snr-sweep` mixes noise into each clip (synthetic OR-like noise unless `--noise-wav` is given). On real recordings that already contain room noise, the labelled SNR is an upper bound.

### 5.5 `bench_ipc.py`
One-way latency and throughput over `ipc://`, TCP loopback and `AF_UNIX` (256 B, 4 KB, 32 KB), dispatcher round trip, HWM burst behaviour, and malformed-payload containment. `ipc://` is not available on Windows.

### 5.6 `bench_soak.py`
Streams clips for `--soak-minutes` and fits RSS (MB/h) and latency (ms/h) slopes; logs SoC temperature and `vcgencmd get_throttled`. One 2 h run on the Pi is enough for a report.

### 5.7 `bench_denoiser_eval.py`
Runs the beamformed signal through several DuoFilter settings and a spectral gate, then Vosk and NLU, on the `truth_*` recordings (`--suite 20s|legacy|all`, or pass files). It reports WER per file, keyword hits and per-utterance intents, and `--export-wavs` saves every stage for listening. These files were used to tune the denoiser, so use the output for design decisions, not as evaluation results.

### 5.8 `benchmark_suite.py`
Runs `--stages dsp,nlu,ipc` (default; add `asr` to run `src/asr/scripts/benchmark.py`), `--scope isolated|e2e|both`, and `--soak-minutes M`. `--baselines` adds the E2E baselines; `--seeds N` sets noise realisations for E2E. Writes one combined report and a budget table.

---

## 6. Data

### 6.1 Manifest (`--manifest`, JSONL)

```json
{"audio": "clips/a.wav", "text": "zoom in two times", "intent": "zoom_display", "status": "EXECUTE", "slots": {"direction": "IN", "factor": 2.0}, "azimuth": 30}
```

* `audio` is resolved relative to the manifest and resampled to 16 kHz.
* **Multichannel audio** is a real array recording (channels chosen by `--mic-channels`, default `0,1,2,3,4,5`). There is no clean reference, so WER, intent and latency apply.
* **Mono audio** is placed on the simulated array (radius `--mic-radius`, default 0.04625 m from `src/common/audio_config.py`) with diffuse plus one directional interferer. Only useful for the sanity check.
* `status` is `EXECUTE` or `OUT-OF-DOMAIN` (OOD items are scored on rejection). `azimuth` is the true speaker direction in degrees, if known.

The manifest in the repo, `data/asr/bench_manifest.jsonl`, has 15 rows from 2–3 speakers. It is enough to run the harness, not to draw conclusions. Real OR noise beds (`--noise-wav`) are not recorded yet.

### 6.2 Plugins
Attach other components with `--plugin repo_beamformer=module:Class`, `--plugin repo_denoiser=module:Class` or `--plugin repo_asr=module:Class`.

---

## 7. Outputs

Each run writes to `results/<runner>_<timestamp>[_tag]/`:

| File | Contents |
| :--- | :--- |
| `report*.json` | Arguments, hardware, per-stage results with percentiles and CIs, budget PASS/FAIL, skipped components |
| `raw_<stage>.csv` | One row per measurement, for pandas or R |
| `tables.md`, `tables.tex` | Summary tables (Markdown, LaTeX booktabs) — suite and E2E |
| `fig_e2e_latency_cdf.png/.pdf` | Post-speech latency CDF per variant with the budget line — suite and E2E |

---

## 8. Statistics in brief

* Latency, RTF, SI-SDR: mean, std, p50/p90/p95/p99, 95% percentile-bootstrap CI of the mean.
* WER: corpus WER with a 1000-sample bootstrap CI over utterances.
* Proportions (accuracy, FAR, FRR, slot match): Wilson 95% intervals.
* Variant comparisons: paired Wilcoxon signed-rank with Holm correction.

For a paper, resample by **speaker**, not by clip or seed (the ASR subsystem's `src/asr/metrics.py` already does this), use McNemar for paired accuracy, and report effect sizes with CIs.
