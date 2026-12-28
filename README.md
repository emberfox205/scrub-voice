# scrub-voice

[![Python 3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/)

An Offline, Noise-Robust, Edge Voice-to-Intent Assistant for Sterile Medical Environments.

## Synopsis

`scrub-voice` provides touchless voice control for surgical teams in operating rooms and sterile environments. The system captures multi-channel audio, filters acoustic noise, transcribes medical commands, extracts intents and parameters offline, and directs physical actuation and clinical displays—operating entirely at the edge without cloud dependencies.

### Core Components

- **Digital Signal Processing (DSP):** Multi-channel microphone array capture (`AudioStreamer`), delay-and-sum beamforming, sound source localization (SRP-CLEAN DOA), target speaker verification (ECAPA-TDNN), neural noise suppression (DuoFilter / DeepFilterNet), and Silero VAD.
- **Automatic Speech Recognition (ASR):** Offline speech-to-text pipeline (Vosk / Faster-Whisper) transcribing spoken surgical utterances into raw command text.
- **Natural Language Understanding (NLU):** Few-shot intent classification and slot extraction via a fine-tuned SetFit model (`setfit_bge-micro-v2_8k`), validating payloads against standardized JSON schemas.
- **Intraoperative Clinical Monitor:** Offline web-based DICOM medical image viewer (CT, MRI, X-ray) and surgical milestone event logger built with IBM Carbon (`g100`) Web Components.
- **Physical Systems & Actuation:** Universal Robots UR10e arm (`ur-rtde`) and OnRobot RG-2 gripper (Modbus TCP), with a full MuJoCo physics simulation backend for hardware-free testing.

---

## Quick Start (Minimal Setup: Mic + Pi 4 / Host + Web Browser + Sim)

This quick start runs the full pipeline with headless MuJoCo physics simulation (no physical robot arm required).

### 1. Environment Setup

Clone the repository and install core dependencies using [`uv`](https://docs.astral.sh/uv/) (recommended — resolves the PyTorch CPU index automatically via `pyproject.toml` and `uv.lock`):

```bash
git clone https://github.com/emberfox205/scrub-voice.git
cd scrub-voice

uv sync
source .venv/bin/activate
```

**Optional hardware extras** (only needed for physical robot / camera):
- **UR10e arm (`ur-rtde`):** `uv sync --extra robot` *(compiles from source on Raspberry Pi 4 `aarch64`)*
- **Vision (`ultralytics`, `pyrealsense2`):** `uv sync --extra vision` *(on Raspberry Pi 4 `aarch64`, `pyrealsense2` has no PyPI wheel and must be built from `librealsense` source with `-DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON`)*

> [!NOTE]
> If you don't use `uv`, install into a Python 3.10–3.13 virtualenv with `pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu` (avoid `pip install -r requirements.txt` on Raspberry Pi 4, as `requirements.txt` includes all optional hardware extras).

### 2. Start the Pipeline Supervisor

Launch the multi-process supervisor with live microphone input and simulated actuators:

```bash
# Live Seeed/ReSpeaker 8-mic array + headless MuJoCo simulation
python -m src.orchestrator.supervisor --sim --device "plughw:seeed8micvoicec,0"
```

*(Testing without a physical mic? Stream a tracked sample WAV instead:)*
```bash
python -m src.orchestrator.supervisor --sim --wav data/asr/bench_clips/minh_zoom_in_2x.wav
```

*(Running with physical UR10e + RG-2 hardware:)*
```bash
python -m src.orchestrator.supervisor \
  --enable-actuators \
  --robot-ip 192.168.1.105 \
  --gripper-ip 192.168.1.101
```

### 3. Open the Intraoperative Clinical Monitor

Open a web browser on any device on the same local network and navigate to:

```text
http://<PI_IP>:8000
```
*(Use `http://localhost:8000` if running locally.)*

### 4. Issue Commands

- **Spoken Voice:** Speak clearly toward the microphone once `[SUPERVISOR] All subsystems online. Watchdog active.` appears:
  - *"Hand me the scalpel"*
  - *"Open CT scan"*
  - *"Zoom in 2.5x"*
  - *"Advance 5 slices"*
  - *"Park arm"*
- **Operator Prompt Console (Alternative):** In a second terminal:
  ```bash
  # Send a direct tool command
  python tools/monitor_prompt.py --pick-tool scalpel

  # Or launch the interactive console
  python tools/monitor_prompt.py
  ```

---

## Documentation & Reference

Living subsystem guides live in [`docs/guides/`](docs/guides/):

- [Raspberry Pi 4 Deployment Guide](docs/guides/RPI4_DEPLOYMENT_GUIDE.md)
- [Robot & Gripper Control Guide](docs/guides/ROBOT_CONTROL_GUIDE.md)
- [Vision & Grasp Estimation Guide](docs/guides/VISION_RECOGNITION_GUIDE.md)
- [DSP, ReSpeaker Audio & Target Speaker Extraction Guide](docs/guides/DSP_GUIDE.md)
- [ASR Module Guide](docs/guides/ASR_GUIDE.md)
- [Intraoperative Monitor Guide](docs/guides/MONITOR_GUIDE.md)
- [Command Schema Specification](docs/guides/COMMAND_SCHEMA_GUIDE.md)
- [Testing Guide](docs/guides/TESTING_GUIDE.md) & [Benchmark Suite](docs/guides/BENCHMARK_GUIDE.md) (`bench/`)
