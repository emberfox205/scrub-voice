# Repository Organization & Directory Structure

This document defines the canonical folder hierarchy and placement rules for the `scrub-voice` repository. It serves as an authoritative guide for both human contributors and AI coding assistants to maintain structural integrity.

---

## 1. High-Level Repository Tree

```text
scrub-voice/
├── .gitattributes
├── .gitignore
├── AGENTS.md
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt             # Auto-generated via `uv export`
├── uv.lock
├── bench/                       # Benchmarks (numbers for reports); never collected by pytest
│   └── common/                  # Shared acoustics, stats, telemetry, registry, reporting
├── data/
│   ├── asr/
│   ├── dsp/
│   └── vision/
├── docs/
│   ├── PROJ_WS26.md
│   ├── guides/                  # Living operational & module guides
│   └── reports/                 # Point-in-time reports, ADRs, findings
├── schemas/
├── src/
│   ├── common/                  # Shared constants for tests/bench/tools (audio_config.py)
│   ├── actuators/
│   │   ├── mujoco/
│   │   └── sim_ws/
│   ├── dsp/
│   │   ├── denoise/
│   │   ├── source/
│   │   └── test/
│   ├── monitor/
│   │   ├── handlers/
│   │   └── static/
│   ├── nlu/
│   │   └── models/
│   └── orchestrator/
├── test/                        # pytest: top-level unit + integration tests
│   ├── conftest.py              # Markers (model, gl, slow, integration), OpenGL auto-skip
│   ├── unit/<subsystem>/
│   ├── integration/
│   ├── support/                 # Importable test helpers (mock_publisher)
│   └── benchmarks/common/       # Compatibility shim only (see below)
└── tools/                       # Hand-run scripts: recording, listening, prompts, diagnostics
    └── diag/
```

---

## 2. Directory Responsibilities & Placement Guidelines

### `data/`

* **Purpose:** Store audio and visual datasets.
* **Subdirectories:**
  * `asr/`: Sample single-channel speech commands (WAV format) for transcription validation.
  * `dsp/`: Multi-channel recordings from circular microphone arrays across various SNR and diffuse noise configurations.
  * `vision/`: Sample instrument and tray images (`desk.jpg`) for offline validation and pipeline testing without hardware.
* **Rule:** Generated/processed audio outputs must not be committed to Git; keep them directed to `.gitignore` output paths (`data/dsp/output/`).

### `docs/`

* **Purpose:** Technical guides, hardware deployment manuals, workflow policies, and project reports.
* **Subdirectories:**
  * `guides/`: Living operational manuals, subsystem guides, and CLI references.
  * `reports/`: Frozen point-in-time benchmark reports, experiment findings, ADRs, and design specs.
* **Rule:** All markdown documentation files (except the root `README.md` and module-internal notes) reside here and follow the uppercase naming convention (`LIKE_THIS.md`). `docs/PROJ_WS26.md` is kept at the `docs/` root as the semester project overview.

### `proposal/`

* **Purpose:** Formal academic project proposal files, including LaTeX sources (`.tex`), graphics, and compiled presentation PDFs.

### `schemas/`

* **Purpose:** Machine-readable data contract definitions (JSON Schema format).
* **Rule:** Defines valid payload structures exchanged between pipeline stages (e.g., `command_schema.json` between NLU and robot actuators).

### `src/`

* **Purpose:** Core Python source code for the edge voice-to-intent pipeline.
* **Subdirectories:**
  * `actuators/`: Hardware actuation interfaces, gripper controls, waypoints, and simulation environments.
    * `mujoco/`: Google DeepMind MuJoCo physics models, CAD meshes, and kinematic XML definitions for UR-10e and OnRobot RG-2.
    * `sim_ws/`: Simulation runner, interactive 3D console, camera-to-gripper extrinsic calibration (`calibrate_offset.py`), and waypoint execution (`move_to_waypoint.py`).
  * `dsp/`: Digital Signal Processing algorithms (delay-and-sum beamforming, super-directivity, PHAT whitening, and VAD gating).
    * `denoise/`: DeepFilterNet deep noise suppression models, ONNX runtime exports, and edge inference scripts.
    * `source/`: Low-level hardware audio streaming interfaces (`arecord`), beamforming, and voice activity detector wrappers.
    * `test/`: Subsystem unit and integration tests for streaming buffers and DSP modules.
  * `monitor/`: Offline intraoperative clinical dashboard, WebSocket streaming gateway, and DICOM viewport (IBM Carbon g100 dark theme).
    * `handlers/`: Modular intent handlers for scan viewer navigation, surgical event logging, robotic tool handling, and emergency states.
    * `static/`: Standalone offline web assets, styling, and sample clinical DICOM/image scans (CT, MRI, X-ray).
  * `nlu/`: Natural Language Understanding logic (intent prediction, slot extraction, confidence scoring).
    * `models/`: Local edge model directories containing fine-tuned checkpoints and tokenizer configurations (e.g., `setfit_bge-micro-v2_8k/`).
  * `orchestrator/`: Central event-driven orchestrator managing ZeroMQ command dispatching (`ipc:///tmp/scrub_bus.ipc`), state snapshot caching, and telemetry.

### `test/`, `bench/`, `tools/`

A file is named `test_*.py` only if pytest should run it.

* **`test/`** (pytest, fast, no microphone): `unit/<subsystem>/` for isolated logic, `integration/` for tests that start sockets, processes or the simulator, `support/` for helpers tests import, `conftest.py` for markers. Run: `uv run pytest`, or `uv run pytest -m "not slow and not integration"` for a quick pass.
* **`bench/`**: benchmark runners (`bench_smoke.py`, `bench_ipc.py`, `bench_dsp.py`, `bench_nlu.py`, `bench_e2e.py`, `bench_soak.py`, `subsystems.py` (pointers to subsystem-owned benchmarks), `bench_denoiser_eval.py`, `benchmark_suite.py`) and `common/`. Outputs go to `results/<stage>/` (gitignored). See `BENCHMARK_GUIDE.md`.
* **`tools/`**: scripts a person runs: `record_audio.py`, `dsp_listen.py`, `asr_audio.py`, `monitor_prompt.py`, `mock_publisher.py`, `nlu_edge_check.py`, `diag/vision/grasp_lab.py`.
* **`src/<subsystem>/test/`**: each subsystem's own tests and hardware scripts stay with the subsystem and are owned by it. pytest collects the tests through `testpaths`; the benchmarks and hand-run scripts are started through `bench/subsystems.py`.
* **Shared constants:** `src/common/audio_config.py` (device, sample rate, chunk, mic geometry, thresholds). Used by `test/`, `bench/`, `tools/`; production code keeps its own values.
* **Import rule:** `src/` never imports from `test/`, `bench/` or `tools/`. The one exception is `src/dsp/test/live_dsp_ab_benchmark.py`, a benchmark script that lives with its subsystem and imports `md_table` / `tex_table` from `bench.common.reporting`.

---

## 3. Git & Pull Request Workflow

- Start each session by pulling the latest changes from `main`: `git pull origin main`.
- Create a feature branch for every set of changes: `git checkout -b <your-branch-name>` and keep edits scoped to your subsystem to minimize merge conflicts.
- Commit and push your branch (`git push origin <your-branch-name>`), then open a Pull Request into `main` once tests pass.
- **Guardrails:** Never force-push directly to `main`. If you modify `pyproject.toml`, run `uv lock && uv export --no-hashes --all-extras -o requirements.txt` before committing.

---

## 4. Rules of Engagement for AI Agents

Active rules and guardrails for automated AI development are maintained in [`AGENTS.md`](../../AGENTS.md). Refer to that file for operational invariants regarding structural integrity, code placement, dynamic path resolution, and model storage.
