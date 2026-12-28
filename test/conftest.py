"""Shared pytest configuration for the top-level test suite.

Markers (registered in pyproject.toml):
  model        needs model weights that are not in git (SetFit, Vosk, ECAPA, ONNX)
  gl           needs an OpenGL context for MuJoCo camera rendering
  slow         takes more than ~10 s
  integration  starts sockets, processes or a simulator

Deselect with e.g. ``-m "not slow and not gl"``.

MuJoCo aborts the whole Python process (no exception) when it cannot create
an OpenGL context, so `gl` tests are probed once in a subprocess and skipped
when rendering is unavailable, instead of killing the test run.
"""
from __future__ import annotations

import subprocess
import sys
from functools import lru_cache

import pytest

_GL_PROBE = (
    "import mujoco\n"
    "m = mujoco.MjModel.from_xml_string('<mujoco><worldbody/></mujoco>')\n"
    "r = mujoco.Renderer(m, 16, 16)\n"
    "r.close()\n"
)


@lru_cache(maxsize=1)
def _opengl_available() -> bool:
    try:
        res = subprocess.run([sys.executable, "-c", _GL_PROBE], capture_output=True, timeout=60)
    except Exception:
        return False
    return res.returncode == 0


def pytest_collection_modifyitems(config, items):
    for it in items:
        path = str(it.path).replace("\\", "/")
        if "/test/integration/" in path:
            it.add_marker(pytest.mark.integration)
            if path.endswith("test_mujoco_sim.py"):
                it.add_marker(pytest.mark.slow)

    gl_items = [it for it in items if it.get_closest_marker("gl")]
    if gl_items and not _opengl_available():
        skip = pytest.mark.skip(reason="No OpenGL context for MuJoCo rendering (set MUJOCO_GL=egl/osmesa or use a display)")
        for it in gl_items:
            it.add_marker(skip)
