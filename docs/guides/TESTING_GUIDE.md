# Testing and Debug Guide — scrub-voice

> **Project:** `scrub-voice` — Offline Edge Intraoperative Surgical Voice Assistant  
> **Document Role:** Authoritative manual for subsystem validation, interactive debugging, audio listening, fault injection, and troubleshooting.

---

## 1. Quick CLI Reference

| Subsystem / Tool | Script | Primary Verification | Command |
| :--- | :--- | :--- | :--- |
| **DSP Audio Listening** | `tools/dsp_listen.py` | Human listening: Raw $\rightarrow$ Beam $\rightarrow$ Denoised | `python tools/dsp_listen.py --input data/asr/test_mix_voice.wav` |
| **DSP Matrix Eval** | `bench/bench_denoiser_eval.py` | Side-by-side denoiser matrix vs. ASR & NLU | `python bench/bench_denoiser_eval.py --audio data/asr/test_clip_event.wav` |
| **ASR Speech-to-Text** | `tools/asr_audio.py` | Transcribe audio, RTF latency, vocab check | `python tools/asr_audio.py data/asr/test_clip_event.wav` |
| **NLU Edge Profiler** | `tools/nlu_edge_check.py` | Cold-start ($< 1\text{s}$), RAM ($< 300\text{ MB}$), 100% schema | `python tools/nlu_edge_check.py` |
| **Monitor Web Dashboard** | `src/monitor/server.py` | FastAPI WebSocket server (`:8000`) | `python src/monitor/server.py --host 0.0.0.0 --port 8000` |
| **Monitor Prompt Console** | `tools/monitor_prompt.py` | Interactive CLI console for clinical commands | `python tools/monitor_prompt.py` |
| **Monitor Handlers** | `test/unit/monitor/test_monitor_handlers.py` | State transitions, slice clamping, safety interlocks | `python -m unittest test/unit/monitor/test_monitor_handlers.py` |
| **Monitor Pipeline** | `test/integration/test_monitor_pipeline.py` | IPC PUB/SUB $\rightarrow$ MonitorBridge $\rightarrow$ WebSocket | `python -m unittest test/integration/test_monitor_pipeline.py` |
| **Command Dispatcher** | `test/unit/orchestrator/test_orchestrator.py` | Topic routing, emergency broadcast, schema gating | `python -m unittest test/unit/orchestrator/test_orchestrator.py` |
| **Supervisor Chaos** | `test/integration/test_supervisor_chaos.py` | `SIGKILL` fault injection, sub-2s recovery | `python -m unittest test/integration/test_supervisor_chaos.py` |
| **MuJoCo Simulation** | `test/integration/test_mujoco_sim.py` | UR-10e kinematics, RG-2 actuation, trajectories | `python -m unittest test/integration/test_mujoco_sim.py` |
| **Hardware Audio Rec** | `tools/record_audio.py` | RAM-first staging, DMA alignment, live dB meter | `python tools/record_audio.py -d 5` |
| **Mock Publisher** | `tools/mock_publisher.py` | Inject preset command streams into ZeroMQ bus | `python tools/mock_publisher.py --preset routine` |

---

## 2. DSP Subsystem Testing & Step-by-Step Listening

DSP algorithms cannot be verified solely through unit-test assertions. Human listening is essential to confirm speech naturalness, background suppression, and absence of musical noise artifacts.

### 2.1 Listening to Intermediate Transformation Stages (`test_dsp_listen.py`)

Processes any input WAV file offline and exports three sequential stages to `artifacts/dsp_listen/`:
1. `_stage1_raw_mic1.wav`: Unfiltered ambient microphone capture (or simulated array Mic 0).
2. `_stage2_beamformed.wav`: Delay-and-Sum (DAS) beamformed audio steered toward the localized speaker Angle of Arrival (DOA).
3. `_stage3_denoised.wav`: Neural-enhanced output after DuoFilter ONNX suppression with Split-Band Consonant Shielding.

```bash
# Test on repository reference multi-channel recording:
python tools/dsp_listen.py --input data/asr/test_mix_voice.wav

# Test on any single-channel speech file (synthesizes 6-mic circular array with noise):
python tools/dsp_listen.py --input path/to/my_speech.wav --simulate-array --noise-db 5.0
```

**What to listen for:**
- **Stage 1 (Raw):** Diffuse HVAC drone, background monitor bleeps, and room reverberation.
- **Stage 2 (Beamformed):** Directional acoustic focus; off-axis ambient sound drops by 3–6 dB; speaker voice centers.
- **Stage 3 (Denoised):** Continuous hiss and ventilation rumble vanish; vocal formants and consonant edges (`/s/`, `/t/`, `/θ/`) remain intelligible without robotic "watery" artifacts.

### 2.2 Comparative Denoiser Matrix Evaluation (`test_denoiser_eval.py`)

Benchmarks 4 conditions (`Beamformed`, `Denoised Old`, `Denoised New` with 2.5 kHz split-band shield, and `Denoised Dialed-back` capped at 12 dB) side-by-side against Vosk ASR and downstream NLU:

```bash
python bench/bench_denoiser_eval.py --audio data/asr/test_clip_event.wav
```

### 2.3 Diagnosing Common DSP Acoustic Glitches
- **Consonant Erasure (e.g. "three" $\rightarrow$ "ray" or "free"):** Aggressive neural suppression treating high-frequency fricatives as noise. *Fix:* Enable Split-Band Consonant Shielding in `src/dsp/denoise/stateful_onnx/duofilter_streaming_denoiser.py` (`shield_cutoff_hz=2500`).
- **Frame Boundary Clicks:** Chunked processing without state continuity. *Fix:* Use `DuoFilterStreaming` with persistent state tensors rather than stateless frame filtering.
- **Clipping Distortion:** Audio exceeding $[-1.0, +1.0]$ float range. *Fix:* Verify automatic peak normalization or soft limiting before 16-bit PCM export.

---

## 3. ASR Subsystem Testing & Vocabulary Inspection

### 3.1 Transcribing Any Audio File (`test_asr_audio.py`)

Feeds any audio file (DSP outputs, phone recordings, synthetic TTS) into the production Vosk speech recognition engine:

```bash
# Standard transcription with latency and Real-Time Factor (RTF < 0.30 target):
python tools/asr_audio.py data/asr/test_clip_event.wav

# Enable strict surgical grammar and preview downstream NLU classification:
python tools/asr_audio.py data/asr/test_clip_event.wav --grammar --with-nlu

# Batch evaluation across a directory of audio files:
python tools/asr_audio.py artifacts/dsp_listen/
```

**Output Metrics:**
1. **Timing & RTF:** Audio duration, wall-clock inference time (ms), and Real-Time Factor (target RTF $< 0.30$).
2. **Confidence:** Utterance confidence and token-level posteriors.
3. **Grammar Vocabulary Check:** Marks words matching `src/asr/vocab.py` (`✓`) and flags out-of-vocabulary words (`✗`).
4. **NLU Preview:** Displays parsed intent, slots, and JSON schema compliance.

### 3.2 Direct Transcription CLI (`src/asr/scripts/transcribe.py`)

```bash
python src/asr/scripts/transcribe.py data/asr/test_mix_voice.wav --config vosk-grammar+freeform-log
```

### 3.3 Diagnosing ASR Failure Modes
- **Leading Word Truncation (e.g. "halt robot" $\rightarrow$ "robot"):** VAD triggering after initial phoneme onset. *Fix:* Ensure DSP maintains a 500 ms pre-speech ring buffer so opening consonants are not clipped.
- **Low Confidence on Valid Commands:** Audio sample rate or bit-depth mismatch. *Fix:* Ensure audio is strictly 16 kHz 16-bit signed PCM (`subtype="PCM_16"`).

---

## 4. NLU Subsystem Testing & Edge Constraints

Validates the production `VoiceToIntentPipeline` (`setfit_bge-micro-v2_8k`) against Raspberry Pi 4 edge constraints:

```bash
python tools/nlu_edge_check.py
```

**Checked Constraints:**
- **Cold Model Load:** $< 1.0\text{ s}$ (measured: ~0.78 s).
- **RAM Footprint:** Resident memory delta $< 300\text{ MB}$ (measured: +50.0 MB).
- **Single Core Execution:** Pinned to a single physical CPU core via PyTorch thread settings.
- **Inference Speed:** Average latency $< 25\text{ ms}$ (measured: ~7.5 ms).
- **Schema Conformance:** 100% compliance against `schemas/command_schema.json`.
- **Out-of-Domain Rejection:** Confirms conversational chatter routes to `status: "OUT-OF-DOMAIN"` with `intent: "unknown"`.

---

## 5. Intraoperative Monitor UI & Prompt Testing

### 5.1 Interactive Standardized Prompt Console (`test_monitor_prompt.py`)

```bash
# Terminal 1a & 1b: Start the Dispatcher and Monitor Web Server (http://localhost:8000):
python src/orchestrator/dispatcher.py
python src/monitor/server.py --host 0.0.0.0 --port 8000

# Terminal 2: Launch the interactive prompt console:
python tools/monitor_prompt.py
```

**Interactive Quick Menu:**
```text
  [1] open ct scan          [5] hand me scalpel       [9] clear emergency
  [2] open mri scan         [6] park arm              [0] close scan
  [3] goto slice 45         [7] log event trocar      [h] show menu
  [4] zoom in 2.5x          [8] emergency stop        [q] quit console
```

**Direct Single-Command Invocations:**
```bash
python tools/monitor_prompt.py "open ct scan"
python tools/monitor_prompt.py "navigate to slice 75"
python tools/monitor_prompt.py "zoom display by 3 times"
python tools/monitor_prompt.py "emergency stop immediately"
```

### 5.2 Mock Publisher Presets (`tools/mock_publisher.py`)

```bash
# Automated routine surgical workflow (opens CT, scrolls slices, zooms, picks scalpel):
python tools/mock_publisher.py --preset routine --interval 1.5

# Rapid emergency burst test:
python tools/mock_publisher.py --preset emergency
```

### 5.3 Automated Monitor Unit & Pipeline Tests

```bash
# Test all modular intent handlers (scan, slice, zoom, tool, emergency, event):
python -m unittest test/unit/monitor/test_monitor_handlers.py

# Test ZeroMQ PUB/SUB -> MonitorBridge -> WebSocket async broadcasting:
python -m unittest test/integration/test_monitor_pipeline.py
```

---

## 6. Orchestrator, Supervisor & Hardware Tests

### 6.1 Command Dispatcher Routing & Schema Gating (`test_orchestrator.py`)

```bash
python -m unittest test/unit/orchestrator/test_orchestrator.py
```

Validates multi-topic routing (`TOOL_HANDLING`, `MONITOR_DISPLAY`, `EMERGENCY`), schema gating to `ERROR`, and single-channel FIFO dispatch over `SCRUB_NLU_ADDR`.

### 6.2 Supervisor Chaos & Auto-Recovery (`test_supervisor_chaos.py`)

```bash
python -m unittest test/integration/test_supervisor_chaos.py
```

Injects `SIGKILL` (-9) into active subsystem child workers (DSP, ASR, NLU) and verifies sub-2.0 s watchdog recovery without dropping the WebSocket dashboard connection.

### 6.3 Hardware Recording (`tools/record_audio.py`)

Conforms to `AGENTS.md` edge guardrails (RAM-first `/dev/shm` staging, `--buffer-size=65536 --period-size=8192` DMA alignment, `SIGINT` ALSA cleanup):

```bash
# 5-second recording:
python tools/record_audio.py -d 5 -o data/wav_files/test_capture.wav

# Interactive manual recording (press Enter to stop):
python tools/record_audio.py --manual

# Record and immediately run ASR + NLU evaluation:
python tools/record_audio.py -d 5 --eval
```

### 6.4 MuJoCo Simulation (`test_mujoco_sim.py`)

```bash
python -m unittest test/integration/test_mujoco_sim.py
```

---

## 7. Comprehensive Troubleshooting Matrix

| Symptom / Error | Root Cause | Exact Resolution |
| :--- | :--- | :--- |
| **`ALSA lib pcm.c: xrun: prepare error`** | Hardware DMA period buffer under/overflow on Raspberry Pi | Run recordings with aligned DMA periods: `--buffer-size=65536 --period-size=8192` (handled automatically by `record_audio.py`). |
| **`zmq.error.ZMQError: Address already in use`** | Previous service crashed without closing socket, or port 8000/5555 is occupied | Kill orphaned processes: `pkill -9 -f "dispatcher.py\|monitor/server.py"` or check `lsof -i :8000` (Linux). |
| **`jsonschema.exceptions.ValidationError`** | Command envelope missing one of the mandatory keys | Verify NLU output against `schemas/command_schema.json` via `tools/nlu_edge_check.py`. Ensure `command_id` matches `^cmd_[a-zA-Z0-9_]+$`. |
| **ASR outputs empty string on speech** | WAV file is 44.1 kHz/48 kHz or 32-bit float | Convert audio to 16 kHz 16-bit signed PCM mono: `sox input.wav -r 16000 -c 1 -b 16 output.wav` or use `test_dsp_listen.py`. |
| **Monitor UI displays "Disconnected"** | WebSocket gateway not running on port 8000 | Start `python src/orchestrator/dispatcher.py` and `python src/monitor/server.py` before opening browser or running `test_monitor_prompt.py`. |
| **PyTorch CPU throttling / lag on Pi 4** | PyTorch spawning threads across all cores, causing scheduling contention | Set `torch.set_num_threads(1)` or `(2)`. The NLU pipeline is pre-configured for 2 threads on edge ARM. |
