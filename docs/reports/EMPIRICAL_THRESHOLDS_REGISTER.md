# Empirical Parameters & Thresholds Register (Paper Calibration Log)

> **Purpose:** Tracks heuristic parameters, hardcoded thresholds, and tuning constants across `scrub-voice` that were originally chosen without systematic empirical validation. Use this register alongside [PAPER_EVALUATION_PLAN.md](PAPER_EVALUATION_PLAN.md) when designing ablation studies, ROC/DET sweeps, and methodology justification tables for publications.

**Classification Legend:**
- **Heuristic (Uncalibrated):** Chosen intuitively or via ad-hoc spot checks; requires systematic evaluation on real/recorded data.
- **Simulated / Partial:** Supported by synthetic tests or preliminary runs, but still lacks real clinical/OR validation.
- **Inconsistent Across Callers:** Conflicting defaults exist across scripts/entrypoints and must be reconciled.
- **Model / Hardware Fixed:** Constrained by upstream model weights, array geometry, or ALSA DMA alignment (documented here as baseline fixed constants).

---

## 1. Gate 1: Voice Activity Detection (`SileroVAD` & Hangover)

| Parameter | Current Default | File Location | Status | Notes & Paper Experiment Needed |
|---|---|---|---|---|
| `threshold` | `0.50` (`0.35` in some test scripts) | [vad.py](../../src/dsp/source/vad.py#L8), [run_dsp.py](../../src/dsp/run_dsp.py#L86) | Inconsistent Across Callers | Compare false-trigger rate vs clipped speech onset across surgical suction/electrocautery noise SNRs (`0.35` vs `0.50`). |
| `active_windows >= 3` | `3` windows (`~96 ms`) or mean `>= threshold` | [vad.py](../../src/dsp/source/vad.py#L62-L63) | Heuristic (Uncalibrated) | Hardcoded inside `is_speech_active()`. Sweep window count (`1–5`) against short surgical commands (`"scalpel"`, `"suction"`). |
| `silence_hangover_sec` | `1.5 s` (`3` chunks) | [run_dsp.py](../../src/dsp/run_dsp.py#L91) | Heuristic (Uncalibrated) | Controls end-of-utterance flush to Vosk ASR. Benchmark pause-splitting error rate vs command response latency (`0.5 s–2.0 s`). |

---

## 2. Gate 2: SRP-CLEAN Sound Source Localization (`SRPLocalizer`)

| Parameter | Current Default | File Location | Status | Notes & Paper Experiment Needed |
|---|---|---|---|---|
| `freq_range` | `(100.0, 3500.0)` Hz | [localizer.py](../../src/dsp/source/localizer.py#L20) | Heuristic (Physical Trade-off) | Above `~3.7 kHz`, the `46.25 mm` 6-mic circular array enters spatial aliasing ($d \approx \lambda/2$); upper cutoff vs speech energy bandwidth can be ablated. |
| `par_threshold` | `1.15` | [localizer.py](../../src/dsp/source/localizer.py#L21) | Heuristic (Uncalibrated) | Pass-1 Peak-to-Average Ratio floor for rejecting diffuse noise. Measure Precision/Recall on reverberant room recordings ($RT_{60}$ sweep). |
| Deflation PAR floor | `par_threshold + 0.15` (`1.30`) | [localizer.py](../../src/dsp/source/localizer.py#L195) | Heuristic (Uncalibrated) | Hardcoded offset for Passes `>= 2`. No ablation dataset backing why `+0.15` instead of an adaptive or SNR-scaled threshold. |
| Deflation residual peak floor | `0.25 * pass1_max` | [localizer.py](../../src/dsp/source/localizer.py#L195) | Heuristic (Uncalibrated) | Hardcoded `25%` stopping rule; suppresses weaker secondary speakers > `-6 dB` below primary talker. |
| Pass-1 map dominance floor | `pass1_power[dom_idx] < 0.35` | [localizer.py](../../src/dsp/source/localizer.py#L207) | Heuristic (Observed Flaky on Multi-Source Sine Mixtures) | Observed in `test_localizer.py` (`test_two_sources` / `test_three_sources`) causing occasional missed detections when normalized Pass-1 peaks sit below `0.35`. Needs calibration study. |
| `tolerance_deg` | `15.0°` | [localizer.py](../../src/dsp/source/localizer.py#L22), [target_speaker_gate.py](../../src/dsp/source/target_speaker_gate.py#L59) | Heuristic (Uncalibrated) | Angular merge radius and `180°` mirror band half-width (`180° ± 15°`). Evaluate against array beamwidth and minimum physical separation of OR staff. |
| `coherence_threshold` | `0.50` (`max_frame_lag = 2`, bidirectional) | [localizer.py](../../src/dsp/source/localizer.py#L24), [localizer.py](../../src/dsp/source/localizer.py#L127-L150) | Simulated / Partial | Conditional bidirectional multi-lag `180°` mirror guard (`0–32 ms`). Across 20 simulated opposing speech pairs, max coherence was `0.249` (`mean 0.184`) vs `0.497–0.929` for `3–25 ms` delayed `180°` reflections under Empirical RTF (`0.462–0.501` at `2 ms`). Needs real room RIR + overlapping speech ROC curve. |
| Deflation pass cap | `max_sources + 1` | [localizer.py](../../src/dsp/source/localizer.py#L178) | Heuristic (Latency Guard) | Hard upper bound on total SRP evaluations per chunk so mirror rejections never exhaust the `500 ms` Pi 4 real-time budget. |
| `frame_ref_percentile` & exponent | `90.0` (`P90`), `^1.5` taper | [localizer.py](../../src/dsp/source/localizer.py#L25), [localizer.py](../../src/dsp/source/localizer.py#L88-L91) | Simulated / Partial | Time-frame weighting for SRP-PHAT (`P90` $\approx 3$ active frames out of `30`, aligned with `SileroVAD` `active_windows >= 3`). Exponent `1.5` preserves quieter secondary talkers above the `0.35` Pass-1 floor (`np1=0.362` on `0.65x` opposing speaker vs `0.306` under `^2`), while keeping `65–150 ms` bursts dominant over `-13 dB` pauses and rejecting `20 ms` impulsive clanks (`P80–P95` sweep). |
| ERTF min frame guard | `4` STFT frames (`X.shape[0] >= 4`) | [localizer.py](../../src/dsp/source/localizer.py#L216) | Heuristic (Safety Floor) | Prevents least-squares RTF projection from overfitting ultra-short `< 4`-frame buffers; falls back to fixed `np.conj(steer_dom)`. |
| `max_sources` | `num_mics - 1` (`5`) in class; `3` in daemon | [localizer.py](../../src/dsp/source/localizer.py#L36), [run_dsp.py](../../src/dsp/run_dsp.py#L116) | Inconsistent Across Callers | Class defaults to `5`, `run_dsp.py` overrides to `3` to bound Pi 4 CPU load (`~233 ms` at `K=3`). Needs formal Pi 4 latency vs multi-talker recall curve. |

---

## 3. Module 3: DAS Beamforming & Soft Wiener Masking (`DASBeamformer`)

| Parameter | Current Default | File Location | Status | Notes & Paper Experiment Needed |
|---|---|---|---|---|
| `alpha` / `single_alpha` -> `single_alpha_high` | `1.3` (`K>=2`); `1.0` $\to$ `0.25` (`2500–4000 Hz` for `K=1`) | [beamformer.py](../../src/dsp/source/beamformer.py#L21-L24), [beamformer.py](../../src/dsp/source/beamformer.py#L63-L79) | Simulated / Partial | High-frequency cosine taper keeps `10°` off-axis consonant correlation at `> 0.99` (`mean gain > 3kHz >= 0.84`) while holding `> 3 dB` diffuse noise suppression over pure DAS. Validate WER & ECAPA similarity on real OR speech. |
| `floor` (gain floor) | `0.10` (`-20 dB`) | [beamformer.py](../../src/dsp/source/beamformer.py#L93), [beamformer.py](../../src/dsp/source/beamformer.py#L109) | Heuristic (Uncalibrated) | Minimum Soft Wiener mask gain for both `K=1` and `K>=2`; prevents dead-band artifacts for downstream ASR. Sweep `0.05–0.30` against WER. |
| `gain_smoothing_alpha` ($\beta$) | `0.30` (`~45–53 ms` at `16 ms` hop) | [beamformer.py](../../src/dsp/source/beamformer.py#L25), [beamformer.py](../../src/dsp/source/beamformer.py#L121-L154) | Heuristic (Uncalibrated) | Cross-chunk frame-by-frame EMA smoothing factor with departed-track pruning; trades fast transition response against eliminating `0.5 s` chunk-seam timbre jumps. Ablate `0.15–0.60`. |
| `track_tolerance_deg` | `15.0°` | [beamformer.py](../../src/dsp/source/beamformer.py#L26) | Heuristic (Uncalibrated) | Azimuth window for associating `_prev_gains` cache across consecutive chunks (`reset_state()` clears history). |

---

## 4. Module 4: Neural Denoiser & Psychoacoustic Shaping (`run_dsp.py`, `continuous_slope_denoiser.py`)

| Parameter | Current Default | File Location | Status | Notes & Paper Experiment Needed |
|---|---|---|---|---|
| `atten_lim_db` | `20.0` dB | [run_dsp.py](../../src/dsp/run_dsp.py#L89) | Simulated / Partial | Chosen to preserve acoustic background cues for Vosk CMVN vs aggressive `>= 100 dB` suppression; benchmarked in denoiser reports, revisit on final OR corpus. |
| `split_band_hz` | `2500.0` Hz | [run_dsp.py](../../src/dsp/run_dsp.py#L90) | Heuristic (Legacy Fallback) | Legacy hard shelf when `continuous_slope=False`. |
| `f_low`, `f_high` | `1000.0` Hz, `3000.0` Hz | [continuous_slope_denoiser.py](../../src/dsp/denoise/continuous_slope_denoiser.py#L34-L35) | Heuristic (Psychoacoustic) | Smooth cosine transition zone protecting high-frequency fricatives/consonants (`> 3 kHz`) for ASR. |
| `atten_low_db`, `atten_high_db` | `12.0` dB, `0.0` dB | [continuous_slope_denoiser.py](../../src/dsp/denoise/continuous_slope_denoiser.py#L36-L37) | Heuristic (Uncalibrated) | Low-frequency rumble limit vs consonant pass-through; sweep against low-frequency HVAC/suction noise WER. |
| `snr_low_db`, `snr_high_db` | `8.0` dB, `18.0` dB | [continuous_slope_denoiser.py](../../src/dsp/denoise/continuous_slope_denoiser.py#L95-L96) | Heuristic (Uncalibrated) | Soft-knee SNR blending endpoints (`100%` denoiser below `8 dB`, `100%` beamformed above `18 dB`). Needs SNR-stratified WER sweep. |
| `noise_floor_alpha`, `min_noise_power` | `0.95`, `1e-8` | [continuous_slope_denoiser.py](../../src/dsp/denoise/continuous_slope_denoiser.py#L97-L98) | Heuristic (Uncalibrated) | Recursive EMA smoothing factor and initial noise floor floor. |
| `dither_dbfs` | `-65.0` dBFS | [run_dsp.py](../../src/dsp/run_dsp.py#L97) | Heuristic (ASR Compatibility) | Micro-dither added after denoising to stabilize downstream Kaldi/Vosk CMVN. |

---

## 5. Gate 4: Speaker Verification, Tracking & Enrollment (`SpeakerVerifier`, `TargetSpeakerGate`, `DoctorEnroller`)

| Parameter | Current Default | File Location | Status | Notes & Paper Experiment Needed |
|---|---|---|---|---|
| `similarity_threshold` | `0.65` in `SpeakerVerifier`; **`0.40` in `run_dsp.py` (`--doctor-threshold`)** | [speaker_verifier.py](../../src/dsp/source/speaker_verifier.py#L24), [run_dsp.py](../../src/dsp/run_dsp.py) | Inconsistent Across Callers (Critical) | **Must be unified and calibrated via EER / DET curve** (FAR vs FRR) under surgical mask + DAS beamformer distortion (beamforming/masks often shift cosine similarity downward compared to clean VoxCeleb). |
| `verification_chunks` | `3` chunks (`1.5 s`) | [target_speaker_gate.py](../../src/dsp/source/target_speaker_gate.py#L60) | Heuristic (Uncalibrated) | Initial fail-closed accumulation window before latching a track (plus `flush_pending(min_chunks=1)` early flush on VAD silence for `0.5–1.0 s` commands). Evaluate EER vs segment length (`0.5 s`, `1.0 s`, `1.5 s`, `2.0 s`). |
| `sliding_window_chunks` | `5` chunks (`2.5 s` rolling history) | [target_speaker_gate.py](../../src/dsp/source/target_speaker_gate.py#L61-L72) | Heuristic (Uncalibrated — Paper Ablation Target) | **Parameter-choosing ablation needed:** Sweep rolling re-verification window duration across `1.5 s` (`3` chunks), `2.0 s` (`4` chunks), `2.5 s` (`5` chunks), and `3.0 s` (`6` chunks). Compare (1) ECAPA-TDNN EER / cosine score stability on latched Doctor speech, (2) impostor takeover rejection latency when another speaker speaks from the same azimuth, and (3) Pi 4 ECAPA inference latency vs window length. |
| `max_tracks` | `4` simultaneous speakers | [target_speaker_gate.py](../../src/dsp/source/target_speaker_gate.py#L57) | Heuristic (Latency Trade-off) | Raised from `3` to `4` for higher multi-talker tolerance in OR scenes. Benchmark `max_tracks = 3` vs `4` on Pi 4 Stage 1 (`< 500 ms`) and Stage 2 (`< 1,500 ms`) RTF and multi-speaker recall. |
| `max_ttl_frames` | `4` frames (`2.0 s`) | [target_speaker_gate.py](../../src/dsp/source/target_speaker_gate.py#L58) | Heuristic (Uncalibrated) | Angular track persistence during brief pauses before expiring and clearing latch state. |
| `target_speech_sec` / `min_valid_samples` | `3.5 s` target / `1.5 s` floor | [enroll_doctor.py](../../src/dsp/source/enroll_doctor.py#L35-L40) | Heuristic (Uncalibrated) | Measure intra-speaker embedding stability across enrollment durations (`1.5 s–10 s`). |
| `min_samples` | `0.4 s` (`6400` samples) | [speaker_verifier.py](../../src/dsp/source/speaker_verifier.py#L62) | Heuristic / Safety Floor | Minimum audio length accepted by `extract_embedding()`. |

---

## 6. Model-Dictated & Hardware-Fixed Constants (Reference Only)

- **Audio Framing (`AudioFramingConfig` in [circuit_framing_config.py](../../src/dsp/source/circuit_framing_config.py#L14-L21)):** `sample_rate = 16000` Hz, `frame_size = 512` (`32 ms`), `hop_size = 256` (`16 ms`, 50% Hann COLA overlap).
- **Array Geometry (`CircularMicrophoneArray` in [circuit_framing_config.py](../../src/dsp/source/circuit_framing_config.py#L28-L40)):** `radius = 0.04625` m, `mic_angles_deg = [300, 240, 180, 120, 60, 0]`, `speed_of_sound = 343.0` m/s.
- **WeSpeaker ECAPA512 Input Features ([speaker_verifier.py](../../src/dsp/source/speaker_verifier.py#L71-L79)):** `num_mel_bins = 80`, `frame_length = 25` ms, `frame_shift = 10` ms, `window_type = "hamming"`, utterance-level CMVN.
