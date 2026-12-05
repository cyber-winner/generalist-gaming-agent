"""Option B deployment CLI: sync local src/ to private Kaggle Dataset and push/monitor RTX Pro 6000 runs."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DIST_DATASET = ROOT / "dist" / "kaggle_dataset"
KAGGLE_DIR = ROOT / "kaggle"
OUT_DIR = ROOT / "runs" / "kaggle_out"
DATASET_ID = "cyberwinner/gga-agent-code"
KERNEL_ID = "cyberwinner/gga-agent-runner"


def _kaggle_bin() -> list[str]:
    venv_kaggle = ROOT / ".venv" / "bin" / "kaggle"
    if venv_kaggle.is_file():
        return [str(venv_kaggle)]
    return ["uvx", "--with", "six", "kaggle"]


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    print("$", " ".join(cmd))
    return subprocess.run(cmd, text=True, capture_output=True)


def sync_dataset(args: argparse.Namespace) -> int:
    """Package src/ (agent.py + gga_agent/) into a private Kaggle Dataset and push a new version."""
    if DIST_DATASET.exists():
        shutil.rmtree(DIST_DATASET)
    DIST_DATASET.mkdir(parents=True)
    shutil.copy2(SRC_DIR / "agent.py", DIST_DATASET / "agent.py")
    shutil.copytree(
        SRC_DIR / "gga_agent",
        DIST_DATASET / "gga_agent",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    if (SRC_DIR / "sample_solvers").is_dir():
        shutil.copytree(
            SRC_DIR / "sample_solvers",
            DIST_DATASET / "sample_solvers",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    meta = {
        "title": "GGA Agent Code",
        "id": DATASET_ID,
        "licenses": [{"name": "MIT"}],
        "isPrivate": True,
    }
    (DIST_DATASET / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    k = _kaggle_bin()
    exists = _run(k + ["datasets", "status", DATASET_ID])
    if exists.returncode == 0:
        res = _run(k + ["datasets", "version", "-p", str(DIST_DATASET), "-m", args.message, "--dir-mode", "zip"])
    else:
        res = _run(k + ["datasets", "create", "-p", str(DIST_DATASET), "--dir-mode", "zip"])
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def push_kernel(args: argparse.Namespace) -> int:
    """Push kaggle/submission_runner.py targeting NvidiaRtxPro6000."""
    k = _kaggle_bin()
    cmd = k + ["kernels", "push", "-p", str(KAGGLE_DIR), "--accelerator", "NvidiaRtxPro6000"]
    if args.no_run:
        cmd.append("--no-run")
    res = _run(cmd)
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def status(_: argparse.Namespace) -> int:
    res = _run(_kaggle_bin() + ["kernels", "status", KERNEL_ID])
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def pull_output(_: argparse.Namespace) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = _run(_kaggle_bin() + ["kernels", "output", KERNEL_ID, "-p", str(OUT_DIR)])
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-code", help="Upload src/ to private Kaggle dataset")
    p_sync.add_argument("-m", "--message", default="Update gga_agent code")

    p_push = sub.add_parser("push-kernel", help="Push runner script to Kaggle RTX Pro 6000")
    p_push.add_argument("--no-run", action="store_true")

    sub.add_parser("status", help="Check remote Kaggle kernel status")
    sub.add_parser("pull-output", help="Download remote Kaggle kernel logs/outputs")

    args = ap.parse_args()
    if args.cmd == "sync-code":
        return sync_dataset(args)
    if args.cmd == "push-kernel":
        return push_kernel(args)
    if args.cmd == "status":
        return status(args)
    return pull_output(args)


if __name__ == "__main__":
    raise SystemExit(main())
