"""Submission entrypoint for local gga.runner and Kaggle GGAInferenceServer."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from gga_agent.agent import Agent as AutopilotAgent  # noqa: E402, F401
from gga_agent.ozertuu_core import StartStepAgent  # noqa: E402, F401
from sample_solvers.dispatch import Agent as DispatchAgent  # noqa: E402, F401


class Agent(DispatchAgent):
    """Routes sample games to scripted solvers and unseen games to StartStepAgent (v78)."""

    def __init__(self, fallback: Any | None = None) -> None:
        if fallback is None:
            engine = os.environ.get("GGA_ENGINE", "ozertuu").strip().lower()
            fallback = AutopilotAgent() if engine == "autopilot" else StartStepAgent()
        super().__init__(fallback=fallback)


GeneralistAgent = StartStepAgent

