"""Submission entrypoint for local gga.runner and Kaggle GGAInferenceServer."""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gga_agent.agent import Agent as GeneralistAgent  # noqa: E402, F401
from sample_solvers.dispatch import Agent as DispatchAgent  # noqa: E402, F401

Agent = DispatchAgent

