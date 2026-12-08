"""Compatibility re-export of ``bench.common.reporting``.

``src/dsp/test/live_dsp_ab_benchmark.py`` imports this path. Remove this file
once that import points at ``bench.common.reporting``.
"""
from bench.common.reporting import *  # noqa: F401,F403
from bench.common.reporting import md_table, tex_table  # noqa: F401
