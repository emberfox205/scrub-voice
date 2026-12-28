# Agent Guidelines & Guardrails — scrub-voice

## Core Invariants
1. **No Structural Refactoring:** Do not create new root-level directories, rename existing folders, or alter the repository hierarchy unless explicitly requested.
2. **Code & Model Placement:** Place implementation code in the appropriate package under `src/` (`src/actuators/`, `src/dsp/`, `src/nlu/`, `src/asr/`, `src/monitor/`, `src/orchestrator/`, `src/vision/`). Store model weights/checkpoints in `src/<pkg>/models/`. Never leave loose `.py` scripts in the repo root.
3. **Dynamic Path Resolution:** Resolve file and asset paths relative to `Path(__file__).resolve()` or the repository root—never hardcode user or machine paths.
4. **Documentation Placement:** Place living guides in `docs/guides/` and point-in-time reports/ADRs in `docs/reports/` using `UPPER_SNAKE_CASE.md`. Keep `docs/PROJ_WS26.md` at `docs/`.
5. **Single Source of Truth for Dependencies:** `pyproject.toml` (paired with `uv.lock`) is the sole source of truth. Never manually edit `requirements.txt` or create module-level `requirements.txt` files; regenerate via `uv lock && uv export --no-hashes --all-extras -o requirements.txt`.
6. **Reuse Supervisor Stack & Prune Dead Code:** Before adding a daemon, IPC channel, or tool, check the existing supervisor stack (`src/orchestrator/supervisor.py`, `src/monitor/server.py`, `src/dsp/run_dsp.py`, `src/asr/scripts/run_asr.py`, `src/nlu/run_nlu.py`, `src/actuators/run_actuator_service.py`). Reuse or extend existing components and remove superseded code.
7. **Production-First Design:** Optimize production modules for clean architecture; never keep deprecated methods or compatibility shims solely for legacy tests. Update tests to match evolved APIs.
8. **Subsystem-Specific Guardrails (Read Before Editing):**
   - **Audio / DSP (`src/dsp/`, `tools/record_audio.py`):** Follow `docs/guides/DSP_GUIDE.md` — always use `AudioStreamer`, enforce 16-bit 16 kHz PCM + DMA-aligned ALSA buffers, stage Pi edge I/O to `/dev/shm` first, and never import `sounddevice` for passive inspection/telemetry.
   - **Monitor UI (`src/monitor/`):** Follow `docs/guides/MONITOR_GUIDE.md` — use real `@carbon/web-components` and `g100` tokens compiled into `src/monitor/static/vendor/` (no hand-rolled `:root` overrides or fake `.cds-*` classes), and run `carbon-mcp` (`code_search` before adding components, `code_audit` after edits).

## Reference Documentation
Consult the relevant guide in `docs/guides/` before making subsystem changes:
* `docs/guides/REPO_ORGANIZATION.md` — Repository layout, module boundaries, and Git/PR workflow
* `docs/guides/COMMAND_SCHEMA_GUIDE.md` — NLU ↔ actuator JSON schema contracts
* `docs/guides/RPI4_DEPLOYMENT_GUIDE.md` — Raspberry Pi 4 setup and deployment
* `docs/guides/TESTING_GUIDE.md` / `docs/guides/BENCHMARK_GUIDE.md` — `pytest` tests (`test/`) and benchmarks (`bench/`)
* `docs/guides/DSP_GUIDE.md` — ReSpeaker ALSA hardware, beamforming, denoising, and target speaker extraction
* `docs/guides/ASR_GUIDE.md` — Vosk/Whisper speech recognition and grammar
* `docs/guides/MONITOR_GUIDE.md` — Clinical dashboard, ZeroMQ bridge, WebSocket gateway
* `docs/guides/ROBOT_CONTROL_GUIDE.md` — UR10e arm, OnRobot RG-2 gripper, MuJoCo simulation
* `docs/guides/VISION_RECOGNITION_GUIDE.md` — RealSense D435, YOLOv8 segmentation, grasp estimation
