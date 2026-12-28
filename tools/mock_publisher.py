#!/usr/bin/env python3
"""Command-line entry point for the mock NLU command publisher.

The implementation lives in ``test/support/mock_publisher.py`` so tests can
import it; this wrapper keeps the CLI next to the other hand-run tools.

Usage (from the repository root):
    uv run python tools/mock_publisher.py --help
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from test.support.mock_publisher import main  # noqa: E402

if __name__ == "__main__":
    main()
