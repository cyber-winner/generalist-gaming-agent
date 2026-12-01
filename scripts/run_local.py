"""Local evaluation launcher for sample games and the 54-game unseen holdout suite."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPETITION_DIR = ROOT / "competition"
HOLDOUT_DIR = ROOT / "holdout"
BROWSERS_DIR = COMPETITION_DIR / "kit" / "browsers"


def _base_env(extra_env: list[str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(BROWSERS_DIR))
    env.setdefault("GGA_HEADLESS", "1")
    for item in extra_env or ():
        key, val = item.split("=", 1)
        env[key] = val
    return env


def run_sample(args: argparse.Namespace) -> int:
    """Run one or more official competition sample games via gga.runner."""
    agent_path = Path(args.agent).resolve()
    cmd = [sys.executable, "-m", "gga.runner", "--agent", str(agent_path)]
    if args.games:
        cmd += ["--games", args.games]
    else:
        cmd += ["--game", args.game]
    if args.minutes is not None:
        cmd += ["--minutes", str(args.minutes)]
    if args.frames:
        cmd.append("--frames")
    if args.salt:
        cmd += ["--salt", args.salt]
    return subprocess.run(cmd, cwd=COMPETITION_DIR, env=_base_env(args.env)).returncode


def run_holdout(args: argparse.Namespace) -> int:
    """Run scored evaluation on holdout open-source js13k games."""
    agent_path = Path(args.agent).resolve()
    cmd = [
        sys.executable,
        str(HOLDOUT_DIR / "tools" / "extra_games_score.py"),
        "--agent",
        str(agent_path),
        "--jobs",
        str(args.jobs),
    ]
    if args.games:
        cmd += ["--games", args.games]
    if args.minutes is not None:
        cmd += ["--minutes", str(args.minutes)]
    if args.tag:
        cmd += ["--tag", args.tag]
    if args.skip_trivial:
        cmd.append("--skip-trivial")
    for item in args.env:
        cmd += ["--env", item]
    return subprocess.run(cmd, cwd=HOLDOUT_DIR, env=_base_env()).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_sample = sub.add_parser("sample", help="Run official competition sample games")
    p_sample.add_argument("--agent", required=True, help="Path to agent.py")
    p_sample.add_argument("--game", default="off_line", help="Single sample game id")
    p_sample.add_argument("--games", default=None, help="Game set (e.g. 'all')")
    p_sample.add_argument("--minutes", type=float, default=None)
    p_sample.add_argument("--frames", action="store_true")
    p_sample.add_argument("--salt", default=None)
    p_sample.add_argument("--env", action="append", default=[])

    p_holdout = sub.add_parser("holdout", help="Run unseen holdout js13k suite")
    p_holdout.add_argument("--agent", required=True, help="Path to agent.py")
    p_holdout.add_argument("--games", default=None, help="Comma-separated game slugs")
    p_holdout.add_argument("--minutes", type=float, default=None)
    p_holdout.add_argument("--jobs", type=int, default=4)
    p_holdout.add_argument("--tag", default=None)
    p_holdout.add_argument("--skip-trivial", action="store_true")
    p_holdout.add_argument("--env", action="append", default=[])

    args = parser.parse_args()
    if args.mode == "sample":
        return run_sample(args)
    return run_holdout(args)


if __name__ == "__main__":
    raise SystemExit(main())
