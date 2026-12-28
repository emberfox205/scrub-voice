# Experimental Results & Evaluation Plan (Paper Blueprint)

> **Purpose:** Final publication-grade evaluation blueprint for the **DSP Acoustic Front-End & Target Speaker Extraction (TSE)** pipeline (`AudioStreamer` TDM alignment, Gate 1 Silero VAD + Pre-Roll, Gate 2 SRP-CLEAN DOA, Mod 3 DAS + Soft Wiener, Gate 4 ECAPA-TDNN `TargetSpeakerGate`, and the Week 13–14 Two-Thread Async architecture on Raspberry Pi 4). Pairs with [EMPIRICAL_THRESHOLDS_REGISTER.md](EMPIRICAL_THRESHOLDS_REGISTER.md) and reuses `bench/` (`bench_e2e.py`, `bench_soak.py`).
>
> **Scope Note (Mod 4 Neural Denoiser):** Neural denoiser design is owned separately by the denoiser contributor. For our primary front-end evaluation, **Stateful DuoFilter ONNX** is held fixed as the default downstream post-filter. A **deferred follow-up study** comparing candidate denoiser models (`None` vs. `DuoFilter Stateless/Stateful` vs. `GTCRN` vs. `DeepFilterNet`) for full-system compatibility (WER, ECAPA EER impact, DNSMOS, Pi 4 RTF) is already wired into `bench/common/registry.py` and `bench/bench_e2e.py` for joint evaluation later.

---

## 1. Core Design Philosophy & Reviewer Traps Addressed

1. **Whole-Pipeline Balance (Not Single-Feature Over-Indexing):** Evaluates all 5 DSP stages + End-to-End ASR/NLU/Edge execution using **12 canonical international backbone metrics** + **3 high-value domain-specific clinical/edge metrics** (avoiding metric bloat and excluding uninformative metrics such as static-track DOA jitter).
2. **Enhancement-vs-Recognition Mismatch:** Explicitly tests whether aggressive neural denoisers that raise DNSMOS/PESQ inadvertently degrade Vosk WER or shift ECAPA-TDNN cosine embeddings (justifying why ECAPA runs *before* DuoFilter).
3. **Surgical Mask Mismatch (2×2 Cross-Condition):** Explicitly evaluates (i) Unmasked enroll / Unmasked test, (ii) Unmasked enroll / Surgical-mask test (worst-case HF attenuation above `3–5 kHz`), and (iii) Masked enroll / Masked test (recommended clinical protocol).
4. **Intrusive vs. Non-Intrusive Metric Separation:** Never run sample-aligned PESQ on real-room far-field ReSpeaker captures (clock drift and room impulse responses invalidate it). Use intrusive metrics ($\Delta\text{SI-SDR}$, `ESTOI`, `WB-PESQ`) on Tier A controlled mixtures, and non-intrusive **DNSMOS P.835 (`SIG`, `BAK`, `OVRL`)** on Tier B real Pi 4 recordings.

---

## 2. Canonical Backbone Metrics (12 Core Metrics) + 3 Custom Clinical/Edge Metrics

### A. 12 Canonical Backbone Metrics

| Pipeline Stage | Canonical Metrics | Notes & Pitfalls Avoided |
| :--- | :--- | :--- |
| **Gate 1: Silero VAD + Pre-Roll** | 1. Frame-level F1 / Miss Rate (FRR) & False Alarm Rate (FAR)<br>2. Onset Truncation Rate (%) | Pairing FRR/FAR with onset truncation proves the 1-chunk pre-roll preserves initial consonants for Vosk. |
| **Gate 2: SRP-CLEAN DOA** | 3. DOA MAE (°) & Acc@$\pm 15^\circ$ (%) | Report MAE + Acc@$\pm 15^\circ$ (matching `tolerance_deg = 15°`); single $180^\circ$ outliers skew RMSE. |
| **Mod 3: DAS + Soft Wiener** | 4. $\Delta\text{SI-SDR}$ (dB) *(Tier A)*<br>5. STOI / ESTOI *(Tier A)* | $\Delta\text{SI-SDR}$ is scale-invariant; ESTOI directly captures consonant intelligibility from the `2.5–4 kHz` HF cosine taper. |
| **Mod 4: Neural Denoiser** *(Fixed default: Stateful DuoFilter; 4-model swap deferred to joint follow-up)* | 6. WB-PESQ *(Tier A only)*<br>7. **DNSMOS P.835 (`SIG`, `BAK`, `OVRL`)** *(Tier B real Pi 4)* | Held fixed as Stateful DuoFilter during core TSE ablations; later compare `None / DuoFilter / GTCRN / DeepFilterNet` for system compatibility (`SIG` vs. `BAK`, WER, Pi 4 RTF). |
| **Gate 4: ECAPA-TDNN Speaker Gate** | 8. EER (%)<br>9. **Asymmetric `minDCF` & `actDCF`** (`minDCF(0.01, 1, 1)` + high-security `FRR @ FAR <= 0.5%`) | EER assumes equal FA/FR cost; asymmetric DCF reflects clinical safety where False Acceptance is hazardous. `actDCF` proves threshold calibration. |
| **End-to-End ASR, NLU & Edge Pi 4** | 10. **WER (%)** (or `tcpWER`) & **Intent Accuracy / Slot F1 (%)**<br>11. End-to-End Latency Breakdown (Mean / P95 / Max ms)<br>12. **Real-Time Factor (RTF)** & Peak RSS (MB) / CPU (%) | Decompose latency into chunk buffering + Stage 1 + Stage 2 + ASR decode; report P95/Max for hard real-time guarantees. |

### B. 3 High-Value Domain-Specific Custom Metrics

1. **Clinical False-Trigger Rate (`CFTR`, false robot dispatches / hour of active OR chatter):** End-to-end across Gate 4 + Vosk + NLU when impostors speak realistic OR commands (solo and overlapping with the surgeon).
2. **Short-Command Rescue Rate (`SCRR`, %) & Impostor Takeover Rejection Latency (`ITRL`, s):** Quantifies the usability-vs-safety Pareto frontier of `flush_pending()` on `0.5–1.0 s` commands and `sliding_window_chunks` (`1.5–3.0 s`) when an impostor takes over a latched azimuth.
3. **$180^\circ$ Mirror-Ghost Suppression Rate (`MGSR`, %) & ALSA Hard-Deadline XRUN Rate (%):** Quantifies coherent wall-reflection suppression (bidirectional multi-lag coherence guard + frame-ID dedup) and Stage 1 `> 500 ms` misses / kernel ALSA XRUNs over 30-min soak operation.

---

## 3. Preserved Thresholds & Parameters Mapping (Linked to `EMPIRICAL_THRESHOLDS_REGISTER.md`)

Every critical uncalibrated threshold from [EMPIRICAL_THRESHOLDS_REGISTER.md](EMPIRICAL_THRESHOLDS_REGISTER.md) is explicitly calibrated in this plan:

| Parameter (Code Default) | Module | Sweep / Ablation Range | Evaluated In |
| :--- | :--- | :--- | :--- |
| `vad_threshold` (`0.50` vs. `0.35`) & `preroll` (ON/OFF) | Gate 1 | `0.35` vs. `0.50`; Pre-roll ON/OFF | Table 1 (Ablation) |
| `silence_hangover_sec` (`1.5 s`) | Gate 1 / Stage 2 | `0.5, 1.0, 1.5, 2.0 s` | Table 2 / Calibration note |
| `par_threshold` (`1.15`), `P90^1.5` weighting, `coherence_threshold` (`0.50`), ERTF nulling | Gate 2 | SRP-PHAT vs. SRP-CLEAN (+P90 + ERTF + Coherence) | Table 1 & Figure 1b |
| `single_alpha` → `single_alpha_high` (`1.0 → 0.25`, `2.5–4 kHz`), `floor` (`0.10`), `gain_smoothing_alpha` (`0.30`) | Mod 3 | DAS-only vs. DAS + Soft Wiener + HF Taper | Table 1 |
| Denoiser model (`DuoFilter Stateful` vs. `Stateless` vs. `GTCRN` vs. `DeepFilterNet` vs. `None`) | Mod 4 | 5-way Mod 4 swap matrix | Table 2 (Top block) |
| `similarity_threshold` (`0.40` daemon / `0.65` class) | Gate 4 | Continuous sweep `0.10 → 0.80` (Unmasked & Masked) | Figure 2 (DET + `minDCF` / `actDCF`) |
| `sliding_window_chunks` (`5` = `2.5 s`) | Gate 4 | `3 (1.5 s), 4 (2.0 s), 5 (2.5 s), 6 (3.0 s)` | Table 2 (Bottom block — `ITRL` vs. EER) |
| `flush_pending()` (`min_chunks=1`) | Gate 4 | ON vs. OFF on `0.5–1.0 s` commands | Table 2 & Figure 2 (`SCRR`) |
| `max_sources` / `max_tracks` (`3` vs. `4`) & `queue_maxsize` (`10`) | Stage 1 / 2 | Sync vs. Async (`K = 1, 2, 3, 4`) + 30-min soak | Table 3 & Figure 3 |

---

## 4. Two-Tier Dataset & Benchmark Sizing

- **Tier A — Controlled Multi-Channel Benchmark (Automated in Python):**
  - `200–300` utterances per SNR across a 6-point grid: **`Clean, 20, 15, 10, 5, 0 dB`** with real OR noise stems (laminar HVAC, suction pump, monitor beeps, impulsive metal clanks) and multi-talker $\text{SIR} \in \{-5, 0, +5\}\text{ dB}$ for $K = 2, 3, 4$.
  - `20–30` distinct speakers (e.g., LibriSpeech/VCTK) yielding $\ge 2{,}000$ verification trials ($\ge 1{,}000$ impostor trials so `FAR <= 0.5%` has meaningful statistical resolution).
- **Tier B — Real-Room Raspberry Pi 4 + ReSpeaker 6-Mic Validation:**
  - `2–3` live human speakers (e.g., team members, `30–50` commands each across short `0.5–1.0 s` and standard `1.5–3.0 s` commands) covering the **2×2 Surgical Mask Matrix** (`Unmasked/Unmasked`, `Unmasked/Masked`, `Masked/Masked`).
  - Calibrated loudspeaker playback at `90° / 180° / 270°` for `6–8` distinct impostor voices and overlapping multi-talker stress tests (`src/dsp/test/record_eval_corpus.py`).
  - **30-Minute Continuous Pi 4 Soak Test (`bench/bench_soak.py`):** `3,600` chunks under mixed $K = 1\text{--}4$ activity logging Stage 1/2 latency, FIFO queue depth, peak RSS memory, CPU temperature/`vcgencmd get_throttled`, and kernel ALSA XRUNs.

---

## 5. Paper Tables & Figures Layout (3 Tables + 3 Figures for 6–8 Pages)

### Tables
1. **Table 1 — Incremental Module Ablation (Controlled Multi-Talker + Real ReSpeaker Set):**
   - Rows: Raw Ch 0 → +Gate 1 (VAD + Pre-Roll) → +Gate 2 (SRP-PHAT vs. SRP-CLEAN w/ ERTF & $180^\circ$ guard) → +Mod 3 (DAS + Soft Wiener HF Taper) → +Mod 4 (Stateful DuoFilter) → +Gate 4 (`TargetSpeakerGate`).
   - Columns: DOA MAE / `MGSR` · $\Delta\text{SI-SDR}$ / `ESTOI` · `DNSMOS (SIG/BAK/OVRL)` · `WER (%)` · `Intent Acc (%)`.
2. **Table 2 — Gate 4 Biometric Safety & Calibration Matrix *(+ Deferred Joint Mod 4 Denoiser Compatibility Study)*:**
   - **Primary block (Gate 4 Safety & Calibration):** Unmasked vs. Masked-Mismatch vs. Masked-Enrolled (`EER`, `minDCF(0.01)`, `actDCF`, `FRR @ FAR <= 0.5%`, `SCRR`, `ITRL` across `1.5–3.0 s` sliding windows, `silence_hangover_sec` `0.5–2.0 s`, and `CFTR`).
   - **Follow-up block (Deferred — Joint Denoiser Compatibility):** Compare No Denoiser vs. DuoFilter Stateless vs. DuoFilter Stateful vs. GTCRN vs. DeepFilterNet on `DNSMOS (SIG/BAK/OVRL)`, downstream Vosk `WER`, ECAPA `EER` impact, Pi 4 `RTF`, and RAM to verify best system fit.
3. **Table 3 — Raspberry Pi 4 Real-Time Systems & 30-Minute Soak Benchmark:**
   - Sync Single-Thread vs. Async 2-Thread ($K = 1, 2, 3, 4$) across Stage 1 Mean/P95/Max (vs. `500 ms`), Stage 2 Worst-Case / `RTF` (vs. `1,500 ms`), Queue Peak Depth / Drops, ALSA XRUNs, Peak RSS (MB), and Soak CPU Temp / Throttling.

### Figures
1. **Figure 1 — End-to-End Robustness Curves (2-Panel):**
   - *(a)* `WER (%)` & `Intent Accuracy` vs. SNR (`0, 5, 10, 15, 20 dB`, Clean) with 95% bootstrap bands comparing Raw Ch 0, Beamformer-Only, Full `scrub-voice`, and Surgical-Mask curve.
   - *(b)* Multi-Talker DOA Error CDF ($K = 1\text{--}4$), showing the $180^\circ$ mirror-lobe spike disappearing with the bidirectional coherence guard.
2. **Figure 2 — Biometric Safety DET Curve & Operating Point Calibration:**
   - DET curves comparing Clean, Noisy OR (`5 dB`), and Surgical Mask conditions, annotating the fail-closed high-security operating point (`FAR <= 0.5%`) vs. `EER` and `flush_pending()` `SCRR` gain.
3. **Figure 3 — Edge Real-Time Execution Profile on Raspberry Pi 4 (2-Panel):**
   - *(a)* Stacked Stage 1 latency breakdown vs. `500 ms` hard deadline comparing Sync vs. Async across $K = 1\text{--}4$.
   - *(b)* 30-minute soak time-series (Stage 1 latency, FIFO queue depth, CPU frequency/temperature) proving zero memory leak, zero throttling collapse, and zero XRUNs.

---

## 6. Statistical Significance Tests

| Metric Type | Recommended Test | Notes |
| :--- | :--- | :--- |
| **WER Differences** | **Paired Blockwise Bootstrap (10,000 resamples)** or NIST `sclite` MAPSSWE | Block by speaker/session; report 95% CI on $\Delta\text{WER}$. |
| **Continuous Paired Metrics** (`DOA MAE`, $\Delta\text{SI-SDR}$, `ESTOI`, `DNSMOS`, Latency) | **Wilcoxon Signed-Rank** (2 systems) / **Friedman + Holm-Bonferroni** (4 denoisers or sliding-window sweep) | Non-parametric; handles right-skewed latency & acoustic distributions. |
| **Binary Outcomes** (`Intent Acc`, `Acc@15°`, `Gate Accept/Reject`) | **McNemar's Exact Test** | Paired on identical test utterances across ablation toggles. |
| **Biometric Metrics** (`EER`, `minDCF`, `FRR@FAR`) | **Stratified Non-Parametric Bootstrap (95% CI)** | Resample across speakers/trials. |

---

## 7. Key Literature Baselines to Cite (2020–2026)

- **Embedded Circular-Array DSP:** Grondin & Michaud (2022), *ODAS: Open embeddeD Audition System*, Frontiers in Robotics & AI (Pi 3, 4 sources, SRP-PHAT + DAS/GSS).
- **Lightweight Edge Neural Denoisers (Mod 4):** Rong et al. (2024), *GTCRN*, IEEE ICASSP; Schröter et al. (2022/2023), *DeepFilterNet2*, IWAENC / Interspeech (benchmarked on Pi 4, `RTF = 0.42`).
- **Multi-Channel Neural Spatial Baselines:** Quan & Li (2024), *SpatialNet / Online SpatialNet*, IEEE/ACM TASLP & SPL; Tesch & Gerkmann (2023/2024), *FT-JNF*, IEEE/ACM TASLP.
- **Real-Time Edge TSE & Far-Field ASR:** Veluri et al. (2024), *Look Once to Hear*, CHI; Cornell et al. (2023/2024), *CHiME-7/8 DASR*, IEEE ASRU.
- **Speaker Verification & Surgical Mask ASV:** Desplanques et al. (2020), *ECAPA-TDNN*, Interspeech; Wang et al. (2023), *WeSpeaker*, ICASSP.
