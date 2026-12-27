# Experimental Results & Evaluation Plan (Paper Blueprint)

> **Purpose:** Blueprint for designing, running, and writing the **Experimental Results & Evaluation** section of the `scrub-voice` paper/thesis. Pairs with [EMPIRICAL_THRESHOLDS_REGISTER.md](EMPIRICAL_THRESHOLDS_REGISTER.md), which tracks the exact code-level parameters and thresholds to ablate.

---

## 1. Recommended Section Structure for the Paper

Structure the **Experimental Results & Evaluation** chapter in six logical blocks so reviewers can trace every architectural claim to hard numbers:

1. **Experimental Setup & Reproducibility**
   - **Edge Hardware:** Raspberry Pi 4B (CPU, RAM, OS, ONNX Runtime thread count), ReSpeaker 6-mic circular array ($r = 46.25\text{ mm}$, $16\text{ kHz}$, `PCM_16`), ALSA DMA configuration (`--buffer-size=65536 --period-size=8192`), RAM-first staging (`/dev/shm`).
   - **Acoustic Environment:** Room dimensions, estimated reverberation time ($RT_{60}$), speaker-to-array distances, azimuth placements (e.g., `60° / 180° / 300°` or 4-talker layout), and noise sources (quiet baseline, diffuse OR ambient/suction, impulsive metallic clanks, overlapping speech at controlled SNRs).
   - **Test Corpus & Protocol:** Number of speakers (Lead Surgeon + impostors/nurses), surgical command vocabulary (short 1-word commands like *"Scalpel"* and multi-word commands like *"Hand me the hemostat"*), number of trials $N$, and enrollment duration (`3.5 s`).
2. **Real-Time Edge Latency & Architecture Comparison (Sync vs. 2-Thread Async)**
   - Compare Legacy Synchronous 1-Thread vs. Week 13 2-Thread Async (`max_sources = 3` vs. `4`) on the Raspberry Pi 4.
   - Prove Stage 1 stays strictly below the `500 ms` ALSA deadline with zero XRUNs while Stage 2 stays within the `1,500 ms` verification window budget.
3. **Component-Level Ablation Studies (Incremental Gains)**
   - **Localization (Gate 2):** Standard SRP-PHAT → +TDM Auto-Remap → +SRP-CLEAN → +P90 Frame Weighting → +ERTF Spatial Nulling & Bidirectional Coherence Guard.
   - **Enhancement (Mod 3 & 4):** Raw Mic → +DAS Beamformer → +Soft Wiener & HF Cosine Taper → +DuoFilter Stateful Denoiser.
   - **Pre-Roll & Deduplication:** Without vs. with 1-chunk speech pre-roll (first-word clipping) and frame-ID deduplication (wall-reflection duplicate transcripts).
4. **Parameter-Choosing Studies (Calibration Sweeps)**
   - Sweep key uncalibrated parameters from [EMPIRICAL_THRESHOLDS_REGISTER.md](EMPIRICAL_THRESHOLDS_REGISTER.md):
     - `similarity_threshold` (ROC / DET curve under surgical mask + beamformer).
     - `sliding_window_chunks`: `1.5 s` (3), `2.0 s` (4), `2.5 s` (5), `3.0 s` (6) chunks (EER vs. impostor takeover latency vs. Pi 4 ECAPA inference ms).
     - `silence_hangover_sec`: `0.5 s`, `1.0 s`, `1.5 s`, `2.0 s` (pause-splitting error vs. end-of-speech response latency vs. fail-closed reset delay).
     - `flush_pending()` early flush on short commands (`0.5–1.0 s`) vs. fixed `1.5 s` window.
     - `max_tracks` / `max_sources`: `3` vs. `4` simultaneous speakers.
5. **End-to-End Clinical Pipeline Evaluation (DSP → ASR → NLU)**
   - Measure overall clinical utility (WER, Intent Accuracy, Slot F1, FAR/FRR, end-to-end command latency) across realistic OR scenarios.
6. **Failure-Mode & Error Analysis**
   - Explicitly document remaining edge cases (e.g., speakers separated by `< 15°`, extreme $RT_{60}$, heavy mask distortion on 1-word commands, impostor takeover within the hangover window) and explain physical/algorithmic bounds.

---

## 2. Complete Metrics Taxonomy

### A. Real-Time Edge & Systems Performance (Raspberry Pi 4)

| Metric | Definition / Formula | Target / Budget | What It Proves |
|---|---|---|---|
| **Stage 1 Latency (P50 / P95 / P99 / Max)** | Per-chunk `VAD + SRP-CLEAN + DAS` wall time (`ms`) | `< 500 ms` (hard) | Real-time ALSA safety |
| **Stage 2 Latency (P50 / P95 / P99 / Max)** | Per-window `ECAPA + DuoFilter` processing time (`ms`) | `< 1,500 ms` | Biometric & denoiser throughput |
| **Real-Time Factor (RTF)** | $T_{\text{proc}} / T_{\text{audio}}$ | `< 1.0` | Sustained real-time stability |
| **Deadline Miss Rate (%) & ALSA XRUNs** | `%` of Stage 1 frames `> 500 ms`; kernel XRUN count | `0%` / `0` XRUNs | Elimination of audio drops vs. legacy sync |
| **FIFO Queue Depth (Max / P95) & Drop Rate (%)** | Peak `pkt_queue.qsize()` out of `maxsize=10`; `%` dropped | `<= 10` (`<= 1.3 MB`), `0%` drop | Bounded memory under burst load |
| **End-to-End Command Latency (ms)** | End-of-speech → ASR final → NLU intent → Actuator | Report median & P95 | Practical intraoperative responsiveness |
| **Resource Footprint** | Peak RAM (`MB`), per-core CPU (`%`), Pi 4 temp (`°C`) | No thermal throttling | Edge deployability on Pi 4 |

### B. Gate 1 (VAD) & Gate 2 (SRP-CLEAN Localization)

| Metric | Definition / Formula | Target / Purpose |
|---|---|---|
| **DOA Mean Absolute Error (MAE, °)** | Mean circular error between estimated and true azimuth | Quantifies localization precision |
| **Localization Accuracy ($\pm 15^\circ$, %)** | `%` of active speech frames within `15°` of ground truth | Matches `tolerance_deg = 15°` |
| **Multi-Source Precision / Recall / F1** | Detection accuracy across $K = 1, 2, 3, 4$ simultaneous speakers | Validates SRP-CLEAN & `max_sources = 4` |
| **Mirror-Lobe / Ghost Rejection Rate (%)** | `%` of `180°` coherent reflections suppressed | Validates ERTF + bidirectional coherence guard |
| **Impulsive Clank Rejection Rate (%)** | `%` of `20 ms` metal clanks that fail to hijack DOA | Validates P90 frame weighting (`P80–P95` sweep) |
| **VAD False-Trigger Rate (FTR, %)** | `%` of noise-only chunks falsely flagged as speech | Validates `vad_threshold` (`0.35` vs `0.50`) |
| **First-Word Clipping Rate (%)** | `%` of commands losing their initial word/phoneme | Validates 1-chunk speech pre-roll |

### C. Mod 3 (DAS + Soft Wiener) & Mod 4 (DuoFilter Denoiser)

| Metric | Definition / Formula | Target / Purpose |
|---|---|---|
| **$\Delta\text{SNR}$ (dB)** | Output SNR minus raw input mic SNR | Diffuse noise suppression |
| **$\Delta\text{SIR}$ (dB)** | Signal-to-Interference Ratio gain on competing talkers | Cross-talk suppression of Soft Wiener mask |
| **STOI (`0–1`) / PESQ** | Objective speech intelligibility & perceptual quality | Proves HF cosine taper (`> 2.5 kHz`) preserves consonants |

### D. Gate 4 (`TargetSpeakerGate` — ECAPA-TDNN Biometrics & Safety)

| Metric | Definition / Formula | Target / Purpose |
|---|---|---|
| **Equal Error Rate (EER, %)** | Operating point where $\text{FAR} = \text{FRR}$ (from ROC/DET) | Standard biometric benchmark |
| **False Acceptance Rate (FAR, %)** | `%` of impostor/nurse utterances accepted as Doctor | **Primary clinical safety metric** (minimize) |
| **False Rejection Rate (FRR, %)** | `%` of Lead Surgeon utterances wrongly blocked | Clinical usability metric |
| **Impostor Takeover Rejection Latency (s)** | Time until a latched track rejects a nurse at the same angle | Key metric for `sliding_window_chunks` (`1.5–3.0 s`) sweep |
| **Short-Command Rescue Rate (%)** | Recall on `0.5–1.0 s` Doctor commands (*"Scalpel"*) | Validates `flush_pending()` early flush |

### E. End-to-End Downstream Clinical Utility (ASR + NLU)

| Metric | Definition / Formula | Target / Purpose |
|---|---|---|
| **Word Error Rate (WER, %)** | $(S + D + I) / N_{\text{words}}$ on Vosk transcripts | Primary downstream audio quality metric |
| **Command / Intent Accuracy (%)** | `%` of utterances mapped to the exact right NLU intent | End-to-end functional reliability |
| **Slot F1-Score (%)** | Precision/Recall harmonic mean for extracted tool/action slots | Verifies surgical argument extraction |
| **Pause-Splitting Error Rate (%)** | `%` of utterances prematurely split during brief pauses | Balances against response latency in `silence_hangover_sec` sweep |
| **Duplicate-Command Rate (%)** | `%` of utterances containing repeated words from wall echoes | Validates frame-ID deduplication |

---

## 3. Recommended Statistical Tests

Always pair descriptive statistics with formal hypothesis tests so improvements are shown to be statistically significant, not random noise:

| Comparison Type | Summary Statistics to Report | Recommended Statistical Test |
|---|---|---|
| **Latency (Sync vs. Async, Stage 1/2)** | Median (P50), IQR, P95, P99, Max | **Wilcoxon signed-rank test** (paired, non-parametric — latency is right-skewed) or Mann-Whitney U (unpaired) |
| **Continuous Quality ($\Delta\text{SNR}$, STOI, DOA MAE, per-utterance WER)** | Mean $\pm$ SD (or Median + IQR) | **Paired t-test** (if Shapiro-Wilk normality passes) or **Wilcoxon signed-rank test** |
| **Binary Outcomes (Command Pass/Fail, FAR, FRR, Ghost Rejected)** | Percentage + 95% CI | **McNemar's test** (paired binary outcomes on the exact same test recordings) |
| **Aggregate EER / Corpus WER** | Point estimate + 95% CI | **Stratified Bootstrap resampling** (e.g., 1,000–10,000 resamples) |
| **Multi-Parameter Sweeps (`3+` settings, e.g., sliding window `1.5/2.0/2.5/3.0 s`)** | Table + trend plot with error bars | **Friedman test** (non-parametric repeated measures) + post-hoc Wilcoxon with Holm-Bonferroni correction |

---

## 4. Suggested Tables & Figures Mapping

1. **Table 1 — Real-Time Architecture Comparison (Pi 4):** Legacy Sync vs. 2-Thread Async (`max_sources = 3` vs. `4`) showing Stage 1 P50/P95/Max, Deadline Misses, XRUNs, Stage 2 RTF, Max Queue Depth, and RAM.
2. **Table 2 — Localization & Enhancement Ablation:** Raw Mic → SRP-PHAT → SRP-CLEAN (+P90 + ERTF + Coherence) → +DAS/Wiener → +DuoFilter (DOA MAE, Ghost Rate, Clank Rejection, $\Delta\text{SIR}$, STOI, WER).
3. **Figure 1 — Biometric Threshold Calibration (ROC / DET Curve):** FAR vs. FRR sweep across `similarity_threshold` under surgical mask + DAS distortion, marking the chosen operating point and EER.
4. **Figure 2 — Sliding Window Parameter-Choosing Study (`1.5 s` to `3.0 s`):** Dual-axis plot showing (a) EER / cosine stability, (b) Impostor Takeover Rejection Latency, and (c) Pi 4 ECAPA inference time.
5. **Figure 3 — Hangover Trade-off (`0.5 s` to `2.0 s`):** Pause-Splitting Error Rate vs. End-of-Speech Command Latency.
6. **Table 3 — End-to-End Clinical Evaluation:** Overall WER, Intent Accuracy, Slot F1, FAR/FRR, and Short-Command Rescue Rate across quiet, noisy OR, and multi-talker conditions.

---

## 5. Practical Execution Advice (How to Run This Cleanly)

1. **Freeze One Reproducible Multi-Channel Dataset First:**
   - Record (or synthesize + record in a real room via the ReSpeaker 6-mic array) a fixed benchmark set of 6-channel `PCM_16` WAVs (staged in `/dev/shm` first per `AGENTS.md` Rule 6).
   - Running **all ablations and parameter sweeps on the exact same WAV corpus** makes paired statistical tests (Wilcoxon, McNemar) valid and prevents apples-to-oranges comparisons.
2. **Separate "Hardware Timing Runs" from "Offline Parameter Sweeps":**
   - **On Raspberry Pi 4 (Live / Real-Time):** Run the dedicated benchmark script (`src/dsp/test/live_latency_diagnostic.py`, Phase 3) to capture real Pi 4 Stage 1/2 latencies, RTF, queue depth, CPU/RAM, and XRUNs (at least 3–5 repeated runs per config, discarding the first 5–10 warmup frames).
   - **On Laptop/Workstation (Offline `--wav --fast`):** Run large parameter sweeps (`similarity_threshold`, `sliding_window_chunks`, `silence_hangover_sec`, `P80–P95`) over the frozen 6-channel dataset to generate ROC/DET curves and WER tables quickly — since mathematical outputs (DOA, cosine scores, WER) are deterministic and identical across CPU architectures.
3. **Keep Core Production Code Clean — Instrument via Wrappers:**
   - Do not add benchmark counters or CSV writers inside `src/dsp/run_dsp.py` or `src/dsp/source/async_worker.py`. Inject timed wrappers (`TimedVerifier`, `timed_denoise`, `timed_send_chunk`) from dedicated scripts in `src/dsp/test/` and save structured JSON/CSV outputs for reproducible plotting.
4. **Prioritize Clinical Safety (FAR) Over Raw Speed:**
   - In an operating room, a **False Acceptance (nurse command triggering a surgical robot)** is far more dangerous than a minor latency increase. Frame your parameter selections explicitly around this safety-first trade-off (why fail-closed + conservative `similarity_threshold` + `reset_latches()` are chosen).
5. **Version-Control Every Run's Metadata:**
   - Log the exact git commit hash, CLI flags, Pi 4 CPU governor/temp, and parameter values inside every exported JSON report so every number in your paper tables can be traced back to an exact experiment.
