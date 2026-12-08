# Testing and Debug Guide — scrub-voice

> **Project:** `scrub-voice` — Offline Edge Intraoperative Surgical Voice Assistant
> **Document Role:** How to run the automated tests, the hand-run debug tools, and what to do when something breaks.
> **Related:** `BENCHMARK_GUIDE.md` (timing, accuracy and evaluation runs).

---

## 1. Where things live

| Folder | What it holds | How it runs |
| :--- | :--- | :--- |
| `test/unit/<subsystem>/` | Fast unit tests (actuators, dsp, monitor, orchestrator, vision) | `pytest` |
| `test/integration/` | Tests that start sockets, processes or the simulator | `pytest` (marked `integration`) |
| `test/support/` | Shared test helpers (mock publisher library) | imported by tests and tools |
| `src/<subsystem>/test/` | Each subsystem's own tests (`src/asr/test`, `src/dsp/test`) | `pytest` |
| `tools/` | Interactive, hand-run scripts (listening, recording, consoles) | `python tools/<name>.py` |
| `bench/` | Benchmarks; never collected by pytest | see `BENCHMARK_GUIDE.md` |

`pytest` from the repository root collects `test/` and every `src/<subsystem>/test/` (`testpaths` in `pyproject.toml`). The hand-run hardware scripts in `src/dsp/test/` (`live_*.py`, `plot_spatial_spectrum.py`) are excluded and reached through `python bench/subsystems.py`.

---

## 2. Running the automated tests

```bash
pytest                                  # everything
pytest -m "not slow and not gl"         # skip slow and OpenGL tests
pytest -m "not integration"             # unit tests only
pytest test/unit/monitor                # one folder
pytest src/asr/test/test_vocab.py -q    # one file
```

| Marker | Meaning |
| :--- | :--- |
| `model` | Needs model weights that are not in git (SetFit, Vosk, ECAPA, ONNX) |
| `gl` | Needs an OpenGL context for MuJoCo rendering; skipped automatically when none is available |
| `slow` | Takes more than about 10 s |
| `integration` | Starts sockets, processes or a simulator; set automatically for `test/integration/` |

**Platform note:** ZeroMQ `ipc://` sockets do not exist on Windows. The orchestrator, actuator and some integration tests error there; run them on Linux or the Pi.

### 2.1 What the tests cover

| Area | Tests |
| :--- | :--- |
| ASR | `src/asr/test/`: text normalization, streaming, grammar vocabulary, Vosk engine |
| DSP | `src/dsp/test/test_audio_streamer.py`, `test_beamformer.py`, `test_localizer.py`; `test/unit/dsp/test_continuous_slope.py` (denoiser slope) |
| Monitor | `test/unit/monitor/test_monitor_handlers.py` (state, slice clamping, interlocks); `test/integration/test_monitor_pipeline.py` (PUB/SUB → MonitorBridge → WebSocket) |
| Orchestrator | `test/unit/orchestrator/test_orchestrator.py` (topic routing, emergency broadcast, schema gating) |
| Supervisor | `test/integration/test_supervisor_chaos.py` (`SIGKILL` a worker, recovery within 2 s) |
| Actuators | `test/unit/actuators/` (handlers, sim shims); `test/integration/test_actuator_service.py`, `test_orchestrator_actuator_integration.py` |
| Robot simulation | `test/integration/test_mujoco_sim.py` (UR10e kinematics, RG-2, trajectories; `slow`, partly `gl`) |
| Vision | `test/unit/vision/test_grasp_mission.py` |

---

## 3. Debug tools (`tools/`)

| Tool | Purpose | Example |
| :--- | :--- | :--- |
| `dsp_listen.py` | Export raw → beamformed → denoised stages for listening | `python tools/dsp_listen.py --input data/wav_files/test_mix_voice.wav` |
| `asr_audio.py` | Transcribe files or folders with the production ASR, show RTF, vocabulary check and NLU preview | `python tools/asr_audio.py data/asr/test_clip_event.wav` |
| `nlu_edge_check.py` | NLU cold start, RAM, latency, schema and OOD checks | `python tools/nlu_edge_check.py --threads 1 --pin-core` |
| `record_audio.py` | Record from the array (RAM-first staging, aligned DMA buffers) | `python tools/record_audio.py -d 5 -o data/wav_files/test_capture.wav` |
| `monitor_prompt.py` | Send commands to the monitor from a console | `python tools/monitor_prompt.py "open ct scan"` |
| `mock_publisher.py` | Inject preset command streams into the bus | `python tools/mock_publisher.py --preset routine --interval 1.5` |
| `diag/vision/grasp_lab.py` | Grasp estimation lab for the vision subsystem | `python tools/diag/vision/grasp_lab.py --help` |

### 3.1 Listening to the DSP chain (`dsp_listen.py`)

DSP cannot be judged by assertions alone; listen for artifacts. The tool writes three files to `artifacts/dsp_listen/` (`--out-dir` to change):
1. `_stage1_raw_mic1.wav`: one raw microphone.
2. `_stage2_beamformed.wav`: delay-and-sum steered to the localized speaker.
3. `_stage3_denoised.wav`: after the denoiser (`--denoiser-type duofilter|deepfilter`, `--atten-lim-db`, `--split-band-hz`).

```bash
python tools/dsp_listen.py --input data/wav_files/test_mix_voice.wav
python tools/dsp_listen.py --input my_mono_speech.wav --simulate-array   # mono: place on the simulated array
python tools/dsp_listen.py --input capture.wav --atten-lim-db 10 --split-band-hz 2500
```

What to listen for: stage 2 should centre the voice and lower off-axis sound by a few dB; stage 3 should remove hiss and rumble while keeping consonants (`/s/`, `/t/`, `/θ/`) and without "watery" artifacts.

### 3.2 Transcribing audio (`asr_audio.py`)

```bash
python tools/asr_audio.py data/asr/test_clip_event.wav                  # production config
python tools/asr_audio.py artifacts/dsp_listen/                         # every WAV in a folder
python tools/asr_audio.py clip.wav --config vosk-freeform --no-nlu      # another config, no NLU preview
```

Multi-command recordings are split at pauses (`--pause-threshold`, default 0.6 s). For one-off transcription without the extras: `python src/asr/scripts/transcribe.py <wav> --config vosk-grammar+freeform-log`.

### 3.3 Comparing denoiser settings by ear and by ASR

`python bench/bench_denoiser_eval.py --export-wavs artifacts/denoiser_eval` runs the `truth_*` recordings through several denoiser settings, Vosk and NLU, and saves every stage. Pass your own files as arguments to test them instead. These are the files the denoiser was tuned on, so treat the output as design notes (see `BENCHMARK_GUIDE.md`).

### 3.4 NLU edge check (`nlu_edge_check.py`)

Checks the production `VoiceToIntentPipeline` against Pi limits: cold load < 1 s, RAM delta < 300 MB, average latency < 25 ms, 100% schema conformance (`schemas/command_schema.json`), and out-of-domain chatter returning `status: "OUT-OF-DOMAIN"`.

### 3.5 Monitor console and mock publisher

```bash
# Terminal 1: dispatcher and monitor (http://localhost:8000)
python src/orchestrator/dispatcher.py
python src/monitor/server.py --host 0.0.0.0 --port 8000

# Terminal 2: interactive console, or one command
python tools/monitor_prompt.py
python tools/monitor_prompt.py "navigate to slice 75"
python tools/monitor_prompt.py --zoom-in 2.5
python tools/monitor_prompt.py --preset routine

# Or replay a preset command stream
python tools/mock_publisher.py --preset emergency
```

### 3.6 Recording from the array (`record_audio.py`)

Follows the `AGENTS.md` edge rules (RAM-first `/dev/shm` staging, `--buffer-size=65536 --period-size=8192`, `SIGINT` teardown):

```bash
python tools/record_audio.py -d 5 -o data/wav_files/test_capture.wav
python tools/record_audio.py --manual          # press Enter to stop
python tools/record_audio.py -d 5 --eval       # record, then run ASR + NLU
```

---

## 4. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ZMQError: Protocol not supported (addr='ipc://…')` | Running on Windows | Run these tests on Linux or the Pi |
| `ALSA lib pcm.c: xrun` | DMA period under/overflow on the Pi | Use aligned buffers (`--buffer-size=65536 --period-size=8192`); `record_audio.py` and `AudioStreamer` do this |
| `ZMQError: Address already in use` | A previous service did not close its socket | `pkill -f "dispatcher.py\|monitor/server.py"`; check `lsof -i :8000` |
| Whole pytest run dies in MuJoCo tests | No OpenGL context | Fixed: `gl` tests are probed and skipped; set `MUJOCO_GL=egl` or `osmesa` to run them |
| `jsonschema ValidationError` | Envelope missing a required key | Check NLU output with `tools/nlu_edge_check.py`; `command_id` must match `^cmd_[a-zA-Z0-9_]+$` |
| ASR returns empty text on speech | Wrong sample rate or format | Convert to 16 kHz 16-bit mono PCM: `sox in.wav -r 16000 -c 1 -b 16 out.wav` |
| "three" heard as "ray" or "free" | Denoiser removing fricatives | Use the split-band shield (`split_band_hz=2500`) in `duofilter_streaming_denoiser.py`; compare with `dsp_listen.py` |
| First word cut ("halt robot" → "robot") | VAD triggers after the onset | Keep DSP's 500 ms pre-speech buffer |
| Clicks at chunk borders | Stateless chunk processing | Use the streaming DuoFilter with persistent state |
| Monitor UI shows "Disconnected" | Gateway not running | Start the dispatcher and `src/monitor/server.py` first |
| NLU slow on the Pi | PyTorch using all cores | 1–2 threads (`--threads`), as the pipeline does by default |
