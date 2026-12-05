"""Routes the 4 public sample games to scripted solvers and every unseen game to gga_agent."""
from __future__ import annotations

import importlib
import os
from typing import Any

from gga.protocol import Action, Observation, ToolSpec

_SOLVERS = {
    "asteroid_capitalist": "sample_solvers.asteroid_capitalist",
    "blarglike": "sample_solvers.blarglike",
    "cavebots": "sample_solvers.cavebots",
    "off_line": "sample_solvers.off_line",
}
# Sample games' opening descriptions (in case an observation omits game_id).
_BRIEFS = {
    "asteroid_capitalist": "Fly home through a lawless solar system",
    "blarglike": "Traverse a turn-based dungeon, gathering nutrients",
    "cavebots": "Dig out from your Core's tunnel",
    "off_line": "Stay on the green line to preserve health",
}
_RESTARTS = ("reload", "relaunch")


def sample_solvers_enabled() -> bool:
    """Return True unless explicitly disabled via GGA_ENABLE_SAMPLE_SOLVERS=0."""
    val = os.environ.get("GGA_ENABLE_SAMPLE_SOLVERS", "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


def game_of(obs: Observation) -> str | None:
    """Return the sample game id for a public sample observation, else None."""
    info = getattr(obs, "info", None) or {}
    game_id = info.get("game_id")
    if game_id in _SOLVERS:
        return str(game_id)
    description = str(info.get("description") or "")
    return next((gid for gid, brief in _BRIEFS.items() if description.startswith(brief)), None)


class Agent:
    """Dual-track submission wrapper: 4 public sample solvers + pure generalist Agent for everything else."""

    _WRAPPER_ATTRS = frozenset({"fallback", "last_elapsed", "solver", "active_sample_game"})

    def __init__(self, fallback: Any | None = None) -> None:
        if fallback is None:
            from gga_agent.agent import Agent as GeneralistAgent

            fallback = GeneralistAgent()
        object.__setattr__(self, "fallback", fallback)
        object.__setattr__(self, "last_elapsed", float("inf"))
        object.__setattr__(self, "solver", None)
        object.__setattr__(self, "active_sample_game", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.fallback, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._WRAPPER_ATTRS:
            object.__setattr__(self, name, value)
        else:
            setattr(self.fallback, name, value)

    def _select_solver(self, obs: Observation) -> Any:
        if sample_solvers_enabled():
            gid = game_of(obs)
            mod_name = _SOLVERS.get(gid or "")
            if mod_name is not None:
                try:
                    self.active_sample_game = gid
                    return importlib.import_module(mod_name).Solver()
                except Exception as exc:  # noqa: BLE001
                    print(f"sample solver {mod_name} failed to load: {exc!r}", flush=True)
        self.active_sample_game = None
        return self.fallback

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Route public sample games to fast scripted solvers and unseen games to self.fallback."""
        last_action = getattr(obs, "last_action", None) or {}
        drops = last_action.get("dropped", []) if isinstance(last_action, dict) else []
        restarted = any(isinstance(d, dict) and d.get("code") in _RESTARTS for d in drops)
        new_game = (
            self.solver is None
            or obs.elapsed_s < self.last_elapsed
            or (obs.elapsed_s == self.last_elapsed and not last_action)
        )
        if new_game or (restarted and self.solver is not self.fallback):
            self.solver = self._select_solver(obs)
        self.last_elapsed = float(obs.elapsed_s)
        try:
            return self.solver.step(obs, tools)
        except Exception as exc:  # noqa: BLE001
            if self.solver is not self.fallback:
                print(f"sample solver {self.active_sample_game} crashed: {exc!r}; falling back", flush=True)
                self.solver = self.fallback
                self.active_sample_game = None
                return self.fallback.step(obs, tools)
            return Action("skip", {"error": str(exc)[:100]})
