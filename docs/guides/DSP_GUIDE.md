# Digital Signal Processing (DSP) & Target Speaker Extraction (TSE) Module

This module implements the real-time edge acoustic front-end for `scrub-voice`. It is designed for multi-channel circular microphone arrays operating in noisy, reverberant clinical environments (such as operating rooms with surgical suction pumps, laminar-flow ventilation, and patient vitals monitors).

The pipeline ingests raw multi-channel audio from hardware, filters acoustic artifacts, identifies human speech activity, calculates 2D sound source Direction of Arrival (DoA) using **pure frequency-domain SRP-CLEAN spatial deflation**, steers constructive beams with **multi-beam Soft Wiener post-filtering**, and enforces **ECAPA-TDNN biometric speaker verification** to isolate the Lead Surgeon's voice from circulating nurses and auxiliary staff.

---

## Quick CLI Reference

| Task | Command |
| :--- | :--- |
| **Run DSP Unit Tests** | `pytest src/dsp/test/test_localizer.py src/dsp/test/test_beamformer.py src/dsp/test/test_audio_streamer.py src/dsp/test/test_target_speaker_gate.py src/dsp/test/test_async_dsp_worker.py -v` |
| **Run Biometric & Enrollment Tests** | `pytest src/dsp/test/test_speaker_verifier.py src/dsp/test/test_enroll_doctor.py -v` |
| **Run Live / Offline DSP A/B Benchmark** | `python3 src/dsp/test/live_dsp_ab_benchmark.py --live-seconds 20 --target-angles 60 --with-duofilter` |
| **Plot Paper Ablation Figures** | `python3 src/dsp/test/plot_ab_benchmark.py --input data/dsp/output --pdf` |
| **Run Live 2-Thread Pi 4 Latency Diagnostic** | `python3 src/dsp/test/live_latency_diagnostic.py --frames 60 --max-sources 4 --denoise` |
| **Run Visual Diagnostic Dashboard** | `python src/dsp/test/plot_spatial_spectrum.py` |
| **Run ZeroMQ Supervisor DSP Daemon** | `python3 -m src.dsp.run_dsp --doctor-gate` (add `--re-enroll` to overwrite profile) |

---

## 1. Architecture & Pipeline Overview

The front-end is organized as a 4-Gate cascading pipeline optimized for real-time execution on resource-constrained edge hardware (Raspberry Pi 4, Quad-Core ARM Cortex-A72):

```mermaid
flowchart TD
    HW["Seeed ReSpeaker 6-Mic Circular Array\n(8-Ch ALSA PCM @ 16 kHz)"] --> Streamer["AudioStreamer\n(Auto-Aligns TDM Rotation, Slices (6, 8000) float32)"]
    Streamer -->|"Chunk (6, 8000)"| VAD{"Gate 1: Silero VAD\n(Healthy 2nd-Loudest Mic RMS, Window Voting >= 3)"}
    
    VAD -- "Silence / Mechanical Noise" --> Discard["Discard / Standby\n(Saves CPU Cycles)"]
    VAD -- "Speech Detected" --> Localizer{"Gate 2: SRPLocalizer (SRP-CLEAN)\n- P90-Weighted SRP & ERTF Nulling\n- 180° Mirror & Collision Suppression"}
    
    Localizer -- "Diffuse Field / Echo (PAR < 1.15)" --> Discard
    Localizer -- "Active Sources [θ₁, θ₂, ...]" --> Beamformer["Module 3: DASBeamformer\n- Center-Padding COLA iSTFT\n- K=1 / K>=2 Soft Wiener + Cross-Chunk EMA"]
    
    Beamformer -->|"Enhanced Audio Stream(s)"| Tracker["Candidate Buffer & Tracking\n(Accumulates 1.5s Tumbling Window)"]
    Tracker --> Verifier{"Gate 4: SpeakerVerifier\n(ECAPA-TDNN 192-D Biometrics)"}
    
    Verifier -- "Cosine Similarity < 0.40\n(Nurse / Assistant / Noise)" --> Suppress["Suppressed / Auxiliary Stream"]
    Verifier -- "Cosine Similarity >= 0.40\n(Lead Surgeon / Doctor)" --> DoctorStream["Target Doctor Audio Stream\n→ live_target_doctor.wav / ASR Engine"]
```

---

## 2. Core Submodules

### 2.1. Shared Configuration (`source/circuit_framing_config.py`)
Encapsulates physical array geometry and STFT framing parameters into shared, reusable contracts to guarantee SOLID design:
* **`CircularMicrophoneArray`:**
  * Radius: $r = 0.04625\text{ m}$ ($46.25\text{ mm}$).
  * Microphones: 6 circular capsules at angles `[300°, 240°, 180°, 120°, 60°, 0°]`.
  * Precomputes 3D steering phase tensors: `(360, num_mics, num_freqs)`.
* **`AudioFramingConfig`:**
  * Sample rate: $16,000\text{ Hz}$.
  * Frame size: $512$ samples ($32\text{ ms}$).
  * Hop size: $256$ samples ($16\text{ ms}$, 50% overlap).

---

### 2.2. Audio Streamer (`source/audio_streamer.py`)
Handles low-latency, hardware-buffered audio capture directly from ALSA or offline WAV replay:
* **Target Hardware:** Seeed ReSpeaker 6-Mic Circular Array (`plughw:seeed8micvoicec,0`).
* **Channel Demuxing & ALSA TDM Auto-Alignment:** Captures 8 interleaved `S16_LE` hardware channels and strips the 2 silent hardware AEC loopback channels to emit the 6 active microphones. Because the AC108 codec can cyclically rotate TDM slots across restarts (shifting loopback channels off `(6, 7)`), `start()` calibrates an initial block via `_detect_active_channel_indices()` (`auto_align_channels=True`): when the active 6-channel mean RMS exceeds $3.0\times$ the quietest adjacent pair $(d, (d+1)\bmod 8)$, it automatically remaps the 6 active mics modulo 8 while preserving circular array order.
* **DMA Buffer Alignment & Clean Teardown:** Configured with power-of-two hardware-aligned ALSA parameters (`--buffer-size=65536 --period-size=8192`) to eliminate XRUNs, and terminates `arecord` via graceful `SIGINT` before closing stdout so ALSA DMA descriptors release cleanly.
* **Data Contract:** Emits normalized float32 chunks of shape `(6, 8000)` in range `[-1.0, 1.0]`.
* **Simulation Mode:** Pass `wav_path="path/to/test.wav"` for hardware-free development and offline CI benchmarking.

---

### 2.3. Voice Activity Detection — Gate 1 (`source/vad.py`)
Acts as the first filter to prevent unnecessary spatial and neural computation during silent periods:
* **Model:** Deep-learning based Silero VAD neural network (`snakers4/silero-vad:master`).
* **Offline-First Loading:** Automatically loads from local cache (`~/.cache/torch/hub/snakers4_silero-vad_master`) using `source='local'`, preventing network latency and HTTP 504 timeouts on the Pi.
* **Healthy Multi-Mic Reference Selection (`select_reference_channel()`):** Rather than hardcoding Mic 0 (which fails if channel 0 drops out or clips) or averaging unaligned mics (which causes high-frequency destructive phase cancellation), selects the **second-loudest microphone by RMS** (`order[-2]`, falling back to `order[-1]` only if secondary $\text{RMS} \le 10^{-6}$). This guards against both dead capsules and single-mic touch spikes, and is also reused as the fallback reference in `run_dsp.py` and `enroll_doctor.py`.
* **Inference Logic:** Evaluates 512-sample sub-windows. A chunk is classified as active speech if $\ge 3$ sub-windows ($\approx 96\text{ ms}$) exceed the speech threshold ($0.50$) or if the chunk-wide mean speech probability reaches the threshold.

---

### 2.4. Sound Source Localizer — Gate 2 (`source/localizer.py`)
Computes 2D azimuth Direction of Arrival (DoA) using **pure frequency-domain SRP-CLEAN (Steered Response Power with Spatial Deflation)**:
* **Frequency Range:** Bounded to `100 Hz - 3500 Hz` by default. Bounding below the spatial aliasing limit ($f_{\text{alias}} \approx 3700\text{ Hz}$) of the $46.25\text{ mm}$ circular array suppresses spatial grating lobes.
* **P90 Frame-Weighted SRP-PHAT:** Weights each STFT frame by $w_t = \text{clip}(\text{RMS}_t / \text{RMS}_{P90},\, 0,\, 1)^{1.5}$ (`frame_ref_percentile = 90.0`) normalized by $\sum_t w_t$. This prevents quiet micro-pauses from diluting short spoken commands while resisting brief impulsive metallic clanks and preserving moderate-level secondary talkers.
* **Empirical RTF Spatial Deflation (SRP-CLEAN):**
  Instead of zero-masking angular power or relying strictly on ideal unit-gain plane-wave subtraction, SRP-CLEAN extracts the dominant beam $b_k(t, f)$ and projects out its empirical Relative Transfer Function (RTF) via least squares (falling back to `np.conj(steer_dom)` only when `< 4` STFT frames are available):
  $$b_k(t, f) = \frac{1}{M} \sum_{m=1}^M X_{t,m,f} \cdot e^{j \phi_m(\theta_{\text{dom}}, f)}, \qquad \hat{h}_{m,f} = \frac{\sum_t X_{t,m,f}\, b_k^*(t, f)}{\sum_t |b_k(t, f)|^2 + \epsilon}$$
  $$X_{t,m,f} \leftarrow X_{t,m,f} - b_k(t, f)\, \hat{h}_{m,f}$$
  This cancels capsule gain mismatches and multipath sidelobes before subsequent deflation passes.
* **Multi-Defense Halting & Mirror Rejection Criteria:**
  1. **Spatial Flatness (PAR):** Stops on Pass 1 if $\text{PAR} = \frac{\max(P)}{\text{mean}(P)} < 1.15$, and on Pass $\ge 2$ if $\text{PAR} < 1.30$ or $\max(P) < 0.25 \cdot P_{1,\max}$.
  2. **Collision & Initial Dominance Check:** Halts if the candidate peak falls within $\pm 15^\circ$ of an already detected speaker or if its un-deflated Pass-1 power is below `0.35`.
  3. **Bidirectional Multi-Lag $180^\circ$ Mirror Guard:** Opposite candidates within $180^\circ \pm 15^\circ$ of a prior detection are checked for energy-weighted temporal spectral coherence ($\ge 0.50$, `coherence_threshold = 0.50`) across bidirectional lags `0..2` STFT frames (`0–32 ms`), suppressing coherent wall-reflection ghosts without rejecting independent opposing talkers.
  4. **Latency Pass Cap:** Total deflation passes are hard-capped at `max_sources + 1` to guarantee bounded Pi 4 execution time.

---

### 2.5. Delay-and-Sum Beamformer with Soft Wiener Masking (`source/beamformer.py`)
Extracts clean, separated directional audio streams for all active speakers simultaneously:
* **Center-Padding COLA Synthesis:**
  Symmetrically pads input chunks with reflection (`pad_left = 256`, `pad_right = 448`). The original 8000 samples fall entirely within the flat Constant Overlap-Add (COLA) zone ($\sum w^2(n) = 1.0$), completely eliminating boundary clicks and 4ms silence gaps across consecutive chunks.
* **Single-Speaker ($K = 1$) Diffuse Soft Wiener Post-Filter:**
  When a single speaker is tracked ($K = 1$), `_compute_single_target_gain()` estimates incoherent diffuse noise variance from per-microphone vs. beamformed power:
  $$P_{\text{noise}}(f, t) = \max\!\left(0,\, \frac{M}{M-1}\bigl(P_{\text{in}}(f, t) - P_{\text{beam}}(f, t)\bigr)\right), \qquad G_{K=1}(f, t) = \text{clip}\!\left(\frac{P_{\text{beam}}}{P_{\text{beam}} + \alpha(f)\,P_{\text{noise}} + \epsilon},\, 0.10,\, 1.0\right)$$
  where $\alpha(f)$ applies a smooth cosine taper from `single_alpha = 1.0` ($\le 2500\text{ Hz}$) down to `single_alpha_high = 0.25` ($\ge 4000\text{ Hz}$), attenuating diffuse background noise while preserving high-frequency consonants for downstream ASR.
* **Multi-Beam Soft Wiener Masking ($K \ge 2$):**
  When multiple competing talkers are active ($K \ge 2$), computes continuous time-frequency Wiener gain masks:
  $$W_k(f, t) = \text{clip}\left(\frac{P_k(f, t)}{P_k(f, t) + \alpha_{\text{eff}} \cdot \sum_{j \ne k} P_j(f, t) + \epsilon}, 0.10, 1.0\right)$$
  where $\alpha_{\text{eff}} = \frac{\alpha}{\max(1, K-1)}$ dynamically scales with speaker count. Suppresses cross-talk by $> 20\text{ dB}$ with zero musical noise.
* **Inter-Chunk EMA Gain Smoothing:**
  `_smooth_gains()` applies stateful frame-by-frame exponential moving average smoothing (`gain_smoothing_alpha = 0.30`) matched by azimuth track within `track_tolerance_deg = 15.0°`, pruning departed angles each chunk and exposing `reset_state()`. This eliminates spectral level jumps across `0.5 s` chunk seams and $K = 1 \leftrightarrow 2+$ transitions.

---

### 2.6. Speaker Verification & Biometrics — Gate 4 (`source/speaker_verifier.py`)
Provides the final biometric gate to enforce Target Speaker Extraction (TSE):
* **Model:** Pretrained ECAPA-TDNN ONNX model (`models/ecapa_tdnn/voxceleb_ECAPA512.onnx`, ~24 MB).
* **Embedding:** Extracts a 192-dimensional L2-normalized biometric speaker embedding from 80-bin Log-Mel filterbanks.
* **Decision Rule:** Computes Cosine Similarity against the enrolled Lead Surgeon embedding:
  $$\text{Score} = \mathbf{e}_{\text{candidate}} \cdot \mathbf{e}_{\text{doctor}} \ge \tau$$
  In the real-time streaming daemon (`run_dsp.py --doctor-gate`), $\tau = 0.40$ (optimized for 1.5s candidate windows; standalone class default is $0.65$). Scores $\ge \tau$ route the audio to the doctor stream, while auxiliary staff and background voices are suppressed.

---

### 2.7. Lead Surgeon Voice Enrollment (`source/enroll_doctor.py`)
* **Zero-Restart Live Enrollment (`DoctorEnroller.load_or_enroll()`):** Automatically enrolls the doctor on the open `AudioStreamer` when `run_dsp.py --doctor-gate` boots without `doctor_profile.npy` (or when `--re-enroll` is passed to overwrite an existing profile).
* **VAD-Supervised Ingestion:** Collects $3.5\text{ seconds}$ of active speech chunks verified by VAD, extracts the 192-D profile, and persists it to disk.

---

### 2.8. Production ZeroMQ DSP Daemon (`run_dsp.py` + `source/async_worker.py`)

`src/dsp/run_dsp.py` is the single canonical execution entry point for the DSP front-end (launched automatically by `src/orchestrator/supervisor.py`), implemented as a **2-thread decoupled fail-closed async architecture** with zero shared mutable DSP or ZeroMQ state:
* **Thread 1 — Real-Time Spatial Loop (`< 500 ms` ALSA budget):** Exclusively owns `AudioStreamer`, `SileroVAD`, `SRPLocalizer` (`--max-sources`, default `4`), and `DASBeamformer`. Packages each chunk into an immutable `StagePacket` and pushes it into a bounded FIFO `queue.Queue(maxsize=10)` (`--queue-maxsize`, `<= 1.3 MB` RAM) via non-blocking `enqueue_bounded()` (drop-oldest on overflow so ALSA capture never stalls).
* **Thread 2 — Async Fail-Closed Biometric & Output Worker (`source/async_worker.py`):** Exclusively owns `TargetSpeakerGate`, a dedicated pre-roll `DASBeamformer`, the neural denoiser (`DuoFilterStreamingDenoiser` by default, `--no-denoise` to bypass), and the ZeroMQ `PUSH` socket (`SCRUB_AUDIO_ADDR`):
  * **Biometric Doctor Gate (`--doctor-gate`, `--re-enroll`):** Enforces fail-closed initial verification (`1.5 s` = 3 chunks), rolling sliding-window re-verification (`--sliding-window-chunks`, default `5` = `2.5 s`) on latched Doctor tracks, early flush (`flush_pending()`) on VAD silence for short `0.5–1.0 s` commands, frame-ID deduplication against wall reflections, and fail-closed `reset_latches()` + `denoiser.reset_states()` on utterance `END`.
  * **Zero-Restart Enrollment:** Automatically runs `DoctorEnroller.load_or_enroll(..., overwrite=re_enroll)` on the open `AudioStreamer` when no profile exists or `--re-enroll` is set.
  * **Pre-Roll (`--no-preroll` to disable):** Keeps the last unsent silent 6-channel chunk and steers it via Thread 2's dedicated pre-roll beamformer ahead of speech onset so the first word is not clipped by VAD.
  * **Purely Functional Core:** Production modules carry zero benchmark/profiling overhead; latency and paper telemetry are collected externally via callback wrappers in `src/dsp/test/live_latency_diagnostic.py`.

---

## 3. Directory Layout

```text
src/dsp/
├── run_dsp.py                        # ZeroMQ streaming DSP daemon (used by supervisor.py)
├── denoise/                          # Neural post-filters (DuoFilter, DeepFilterNet, GTCRN ONNX)
├── models/
│   └── ecapa_tdnn/
│       └── voxceleb_ECAPA512.onnx    # ECAPA-TDNN ONNX neural network weights (~24 MB)
├── source/
│   ├── __init__.py
│   ├── audio_streamer.py             # ALSA hardware capture & buffer stripping
│   ├── circuit_framing_config.py     # Shared geometric array & STFT framing contracts
│   ├── vad.py                        # Gate 1: Silero VAD speech activity detection
│   ├── localizer.py                  # Gate 2: SRP-CLEAN spatial deflation localizer
│   ├── beamformer.py                 # Module 3: DAS beamformer with Soft Wiener & Center-COLA
│   ├── speaker_verifier.py           # Gate 4: ECAPA-TDNN ONNX speaker verification
│   ├── enroll_doctor.py              # Zero-restart live doctor voice enrollment
│   ├── target_speaker_gate.py        # Gate 4: DOA tracking (max 4), 1.5s/2.5s ECAPA, early flush, fail-closed reset
│   └── async_worker.py               # Thread 2: Bounded FIFO async biometric, DuoFilter & ZeroMQ output worker
└── test/
    ├── __init__.py
    ├── test_audio_streamer.py        # Unit tests for TDM slot auto-alignment, buffer slicing & VAD ref
    ├── test_localizer.py             # Unit tests for ERTF nulling, P90 weighting, 180° guard & 3 sources
    ├── plot_spatial_spectrum.py      # Visual diagnostic dashboard (Cartesian + Polar plots)
    ├── plot_ab_benchmark.py          # Paper-grade ablation figure generator (300 DPI PNG + vector PDF)
    ├── test_beamformer.py            # Unit tests for DAS steering, K=1/K>=2 Wiener, EMA & COLA slicing
    ├── test_target_speaker_gate.py   # Unit tests for 4-speaker tracking, sliding window, early flush & latch reset
    ├── test_async_dsp_worker.py      # Unit tests for 2-thread FIFO handoff, fail-closed gating & pre-roll
    ├── test_speaker_verifier.py      # Unit tests & latency benchmarks for ECAPA-TDNN
    ├── test_enroll_doctor.py         # Tests for profile loading, saving & duration checks
    ├── live_dsp_ab_benchmark.py      # Live/offline V0-V4 A/B ablation suite (RAM-staged, --no-save)
    └── live_latency_diagnostic.py    # 2-thread async Pi 4 latency diagnostic (JSON, CSV & 2-panel chart)
```

---

## 4. Verification & Testing

The unit test suite runs without hardware dependencies using synthetic far-field acoustic wave simulation, while live hardware diagnostics stage outputs in RAM (`/dev/shm`) before persisting to `data/dsp/output/`:

```bash
# Run the core DSP unit tests (localizer, beamformer, audio_streamer, target_speaker_gate, async_worker)
pytest src/dsp/test/test_localizer.py src/dsp/test/test_beamformer.py src/dsp/test/test_audio_streamer.py src/dsp/test/test_target_speaker_gate.py src/dsp/test/test_async_dsp_worker.py -v

# Run Level 2 visual diagnostic dashboard (saves plot to data/dsp/output/srp_diagnostic_dashboard.png)
python3 src/dsp/test/plot_spatial_spectrum.py

# Run 2-thread async Pi 4 latency diagnostic (exports JSON + CSV + 2-panel chart via /dev/shm)
python3 src/dsp/test/live_latency_diagnostic.py --frames 60 --max-sources 4 --denoise

# Run live V0-V4 A/B ablation benchmark (add --no-save to print table only without writing disk)
python3 src/dsp/test/live_dsp_ab_benchmark.py --live-seconds 20 --target-angles 60 --with-duofilter

# Generate paper-grade PNG + vector PDF ablation figures from live_ab_* runs
python3 src/dsp/test/plot_ab_benchmark.py --input data/dsp/output --pdf

# Test ECAPA-TDNN speaker verification and doctor enrollment
pytest src/dsp/test/test_speaker_verifier.py src/dsp/test/test_enroll_doctor.py -v
```

Heuristic parameters and calibration targets across all 4 gates are tracked in [EMPIRICAL_THRESHOLDS_REGISTER.md](../reports/EMPIRICAL_THRESHOLDS_REGISTER.md), and the full experimental methodology & metrics blueprint is documented in [PAPER_EVALUATION_PLAN.md](../reports/PAPER_EVALUATION_PLAN.md).

---

## 5. Hardware Audio Invariants, Recording & Raspberry Pi 4 Setup

All audio ingestion in `scrub-voice` (live ReSpeaker hardware or offline WAV simulation) must use the canonical `AudioStreamer` class (`src.dsp.source.audio_streamer.AudioStreamer`) rather than bespoke `arecord` loops or custom chunk slicers. Key edge invariants:
- **RAM-first staging:** Capture/stage edge recordings and artifacts into `/dev/shm` in RAM first before copying to persistent storage, protecting the Raspberry Pi microSD card from dirty-writeback controller lockups.
- **Format & DMA alignment:** Enforce 16-bit signed PCM (`subtype="PCM_16"`, `S16_LE`, 16 kHz) and power-of-two ALSA buffer/period sizes (`--buffer-size=65536 --period-size=8192`) to eliminate XRUNs.
- **Driver isolation & clean teardown:** Never import/initialize `sounddevice` (PortAudio `Pa_Initialize()`) for passive inspection or telemetry (use `importlib.metadata.version()` for package versions). Terminate hardware recording via graceful `SIGINT` so ALSA releases DMA buffers cleanly.

1. **Quick Hardware Recording & Tap Test (`tools/record_audio.py`):**
   ```bash
   python tools/record_audio.py -d 5                     # 6-mic recording (RAM-staged)
   python tools/record_audio.py -d 5 --mono --eval       # Mono recording + ASR/NLU check
   aplay -D plughw:Headphones,0 <file.wav>               # Earphone playback on Pi 3.5mm jack
   ```

2. **Calibrate Microphone Gain (AlsaMixer):**
   ```bash
   alsamixer
   # Press F6 -> Select 'seeed-8mic-voicecard'
   # Keep channels 1-6 identical (40% - 50%) to preserve array phase balance (Peak < 20,000)
   sudo alsactl store && sudo alsactl store -f /etc/voicecard/ac108_6mic.state
   ```

3. **Execute Live DSP Daemon (or Full Supervisor Stack):**
   ```bash
   python3 -m src.dsp.run_dsp --doctor-gate
   # Or launch the full stack with supervisor:
   python3 -m src.orchestrator.supervisor --doctor-gate
   ```
   * *If no profile exists (or `--re-enroll` is passed):* Speak for 3.5 seconds to enroll your voice automatically on startup.
   * *During operation:* The terminal outputs live per-stage telemetry (`VAD | SPATIAL | ECAPA | DENOISE | TOTAL`).
   * *Exit:* Press `Ctrl+C` to cleanly release ALSA DMA buffers and print the latency summary.

---

## 6. Known Limitations & Remaining Technical Issues

The following architectural and algorithmic issues remain open in the DSP / TSE pipeline (`src/dsp/source/` and `src/dsp/run_dsp.py`) and are tracked for future sprints:

1. **Supervisor TSE Integration (`src/dsp/run_dsp.py`) — opt-in, not yet latency-verified on Pi 4:**
   * All stale `SRPLocalizer(...)` and `DASBeamformer(...)` caller signatures across `src/dsp/` and `test/` have been updated to pass `CircularMicrophoneArray()` and `AudioFramingConfig()`.
   * Tracking, the 1.5 s ECAPA tumbling window and the per-frame ECAPA cap live in `source/target_speaker_gate.py` (`TargetSpeakerGate`), used by `run_dsp.py --doctor-gate` (also `supervisor --doctor-gate`). With the gate on, only beamformed audio from a track verified as the doctor reaches ASR; the first chunk of each utterance waits for the 1.5 s verification window. If no profile exists yet (or `--re-enroll` is passed), `run_dsp.py` automatically enrolls live via `DoctorEnroller.load_or_enroll()`. Without `--doctor-gate`, `run_dsp.py` still steers `detected_angles[0]` with no speaker verification.
   * **Open:** ECAPA (~110–120 ms) on the same chunk as the stateful DuoFilter (P95 `421–426 ms`, item 3) can exceed the `500 ms` budget; measure on Pi 4 before enabling both together.

2. **SRP-CLEAN Calibration & Default Source Cap (`source/localizer.py`):**
   * **Unbounded Default `max_sources`:** Defaults to `num_mics - 1` ($5$) in `SRPLocalizer` unless capped to `3` by the caller, which can overload downstream beamforming and ECAPA verification under multi-reflection noise.
   * **Empirical Threshold Calibration:** Heuristic stopping floors (`par_threshold`, `+0.15`, `0.25 * pass1_max`, `0.35`) and the $180^\circ$ mirror `coherence_threshold` (`0.50`, which trades lower opposing-switch recall for $5\times$ fewer ghosts in live Pi 4 `S2` tests) are tracked for calibration in [EMPIRICAL_THRESHOLDS_REGISTER.md](../reports/EMPIRICAL_THRESHOLDS_REGISTER.md).

3. **Neural Denoiser Compute Margin & Seam Jumps (`V4` / `DuoFilterStreamingDenoiser`):**
   * Cascading raw stateful `duofilter_stateful.onnx` after `V3` classical DSP delivers strong pause noise suppression (`+20.3` to `+22.8 dB` on Pi 4), but raises P95 latency to `421–426 ms` (tight margin before the `500 ms` ALSA deadline if paired synchronously with ECAPA-TDNN) and introduces sharp pause-to-speech boundary jumps (`Seam Step P95 = 21.29 dB` in `S1`) when optional `continuous_slope` and `enable_snr_blend` rails are disabled.

4. **ECAPA-TDNN Synchronous Verification & Tumbling Windows (`source/speaker_verifier.py`, `source/target_speaker_gate.py`):**
   * **Tumbling-Window Drops & Decision Latency:** `TargetSpeakerGate` buffers non-overlapping `1.5 s` tumbling windows (`3` chunks at `0.5 s`). Short commands or utterances interrupted when track TTL (`MAX_TTL_FRAMES = 4`) expires before reaching 3 chunks are discarded unverified, and valid utterances wait up to `1.5 s` for verification.
   * **2-Stream Verification Buffer Overflow (Mitigated, Still Synchronous):** Two sequential ECAPA-TDNN checks plus 3-source SRP-CLEAN measured `513.5 ms > 500 ms` on Pi 4 and overflowed the ALSA ring buffer. `TargetSpeakerGate` now runs at most `max_ecapa_per_frame = 1` check per chunk (a deferred track keeps its newest full window and is checked next chunk), matching `live_latency_diagnostic.py --max-ecapa-per-frame 1` (`0 / 60` deadline misses; `336.8 ms` mean, `397.9 ms` p95). ECAPA still runs synchronously until the 2-threaded async worker redesign is implemented.
