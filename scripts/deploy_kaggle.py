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
KAGGLE_DIR = ROOT / "kaggle"
SLOTS: dict[str, dict[str, str | Path]] = {
    "a": {
        "dataset_id": "cyberwinner/gga-agent-code",
        "dataset_title": "GGA Agent Code",
        "kernel_id": "cyberwinner/gga-agent-runner",
        "kernel_title": "GGA Agent Runner",
        "dist_dataset": ROOT / "dist" / "kaggle_dataset",
        "dist_kernel": KAGGLE_DIR,
        "out_dir": ROOT / "runs" / "kaggle_out",
    },
    "b": {
        "dataset_id": "cyberwinner/gga-agent-code-b",
        "dataset_title": "GGA Agent Code B",
        "kernel_id": "cyberwinner/gga-agent-runner-b",
        "kernel_title": "GGA Agent Runner B",
        "dist_dataset": ROOT / "dist" / "kaggle_dataset_b",
        "dist_kernel": ROOT / "dist" / "kaggle_kernel_b",
        "out_dir": ROOT / "runs" / "kaggle_out_b",
    },
}


def _slot_cfg(slot: str) -> dict[str, str | Path]:
    return SLOTS[slot]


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
    cfg = _slot_cfg(args.slot)
    dist_dataset = Path(cfg["dist_dataset"])
    dataset_id = str(cfg["dataset_id"])
    if dist_dataset.exists():
        shutil.rmtree(dist_dataset)
    dist_dataset.mkdir(parents=True)
    shutil.copy2(SRC_DIR / "agent.py", dist_dataset / "agent.py")
    shutil.copytree(
        SRC_DIR / "gga_agent",
        dist_dataset / "gga_agent",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    if (SRC_DIR / "sample_solvers").is_dir():
        shutil.copytree(
            SRC_DIR / "sample_solvers",
            dist_dataset / "sample_solvers",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    meta = {
        "title": str(cfg["dataset_title"]),
        "id": dataset_id,
        "licenses": [{"name": "MIT"}],
        "isPrivate": True,
    }
    (dist_dataset / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    k = _kaggle_bin()
    exists = _run(k + ["datasets", "status", dataset_id])
    if exists.returncode == 0:
        res = _run(k + ["datasets", "version", "-p", str(dist_dataset), "-m", args.message, "--dir-mode", "zip"])
    else:
        res = _run(k + ["datasets", "create", "-p", str(dist_dataset), "--dir-mode", "zip"])
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def _build_kernel_metadata(base_meta: dict, slot: str, dataset_id: str, title: str, kernel_id: str, vlm: str) -> dict:
    """Build slot/VLM-specific kernel metadata without mutating kaggle/kernel-metadata.json."""
    kmeta = dict(base_meta)
    kmeta["id"] = kernel_id
    kmeta["title"] = title
    ds_sources = [dataset_id if ds == str(SLOTS["a"]["dataset_id"]) else ds for ds in kmeta.get("dataset_sources", [])]
    if vlm in ("nemotron", "dual"):
        ds_sources = [
            "debmalya84/vllm-0-34-0-wheels-py313" if ds == "dfranzen/pennyroyal-v253" else ds
            for ds in ds_sources
        ]
        kmeta["kernel_sources"] = []
        if vlm == "nemotron":
            kmeta["model_sources"] = ["hcfighting/nemotron-3-5-super-vl-120b-a12b-nvfp4/Transformers/original/1"]
        else:
            kmeta["model_sources"] = [
                "mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1",
                "limamateus/qwen3-5-4b/PyTorch/default/1",
            ]
    elif vlm == "qwen_fp8ple":
        kmeta["model_sources"] = [
            "dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/Transformers/default/1",
            "dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1",
        ]
    kmeta["dataset_sources"] = ds_sources
    return kmeta


def _inject_env_overrides(runner_path: Path, pairs: list[str]) -> None:
    """Prepend os.environ.setdefault(...) overrides into a staged submission_runner.py copy."""
    if not pairs:
        return
    import re
    lines = []
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got: {item!r}")
        k, v = item.split("=", 1)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise ValueError(f"Invalid env var name: {k!r}")
        lines.append(f"os.environ.setdefault({k!r}, {v!r})")
    txt = runner_path.read_text()
    anchor = "from pathlib import Path\n"
    if anchor not in txt:
        raise RuntimeError("Missing import anchor in submission_runner.py")
    runner_path.write_text(txt.replace(anchor, anchor + "\n".join(lines) + "\n", 1))


def push_kernel(args: argparse.Namespace) -> int:
    """Push runner script targeting NvidiaRtxPro6000 for the chosen deployment slot and VLM profile."""
    cfg = _slot_cfg(args.slot)
    vlm = getattr(args, "vlm", "qwen")
    env_pairs = list(getattr(args, "env", None) or [])
    if args.slot == "a" and vlm == "qwen" and not env_pairs:
        kernel_dir = Path(cfg["dist_kernel"])
    else:
        kernel_dir = ROOT / "dist" / f"kaggle_kernel_{args.slot}"
        if kernel_dir.exists():
            shutil.rmtree(kernel_dir)
        kernel_dir.mkdir(parents=True)
        dst_runner = kernel_dir / "submission_runner.py"
        shutil.copy2(KAGGLE_DIR / "submission_runner.py", dst_runner)
        _inject_env_overrides(dst_runner, env_pairs)
        base_meta = json.loads((KAGGLE_DIR / "kernel-metadata.json").read_text())
        kmeta = _build_kernel_metadata(
            base_meta,
            slot=args.slot,
            dataset_id=str(cfg["dataset_id"]),
            title=str(cfg["kernel_title"]),
            kernel_id=str(cfg["kernel_id"]),
            vlm=vlm,
        )
        (kernel_dir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2) + "\n")

    k = _kaggle_bin()
    cmd = k + ["kernels", "push", "-p", str(kernel_dir), "--accelerator", "NvidiaRtxPro6000"]
    if args.no_run:
        cmd.append("--no-run")
    res = _run(cmd)
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def status(args: argparse.Namespace) -> int:
    res = _run(_kaggle_bin() + ["kernels", "status", str(_slot_cfg(args.slot)["kernel_id"])])
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    return res.returncode


def _clean_pulled_dir(out_dir: Path) -> None:
    """Remove staged code copies and bytecode caches downloaded back from Kaggle."""
    for sub in ("__pycache__", "gga_agent", "sample_solvers"):
        p = out_dir / sub
        if p.is_dir():
            shutil.rmtree(p)
    staged_agent = out_dir / "agent.py"
    if staged_agent.is_file():
        staged_agent.unlink()
    for pyc in out_dir.rglob("*.pyc"):
        pyc.unlink(missing_ok=True)
    for cache_dir in list(out_dir.rglob("__pycache__")):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)


def pull_output(args: argparse.Namespace) -> int:
    cfg = _slot_cfg(args.slot)
    out_dir = Path(cfg["out_dir"])
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = _run(_kaggle_bin() + ["kernels", "output", str(cfg["kernel_id"]), "-p", str(out_dir)])
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    if res.returncode != 0:
        return res.returncode

    _clean_pulled_dir(out_dir)
    target_dir = out_dir
    if getattr(args, "archive", None):
        slug = str(args.archive)
        if not slug.startswith("kaggle_"):
            slug = f"kaggle_{slug}"
        target_dir = ROOT / "runs" / slug
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(out_dir, target_dir)
        print(f"Archived clean run output to {target_dir}")

    try:
        from analyze_run import build_run_report

        report = build_run_report(target_dir)
        if report:
            (target_dir / "SUMMARY.txt").write_text(report + "\n")
            print("\n" + report)
    except Exception as exc:  # noqa: BLE001
        print(f"Note: could not generate SUMMARY.txt ({exc!r})", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slot", choices=sorted(SLOTS), default="a", help="Concurrent Kaggle runner slot (default: a)")
    ap.add_argument("--vlm", choices=("qwen", "qwen_fp8ple", "nemotron", "dual"), default="qwen", help="VLM model profile to attach on push-kernel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync-code", help="Upload src/ to private Kaggle dataset")
    p_sync.add_argument("-m", "--message", default="Update gga_agent code")

    p_push = sub.add_parser("push-kernel", help="Push runner script to Kaggle RTX Pro 6000")
    p_push.add_argument("--no-run", action="store_true")
    p_push.add_argument("--env", action="append", default=[], help="Stage KEY=VALUE override into pushed submission_runner.py")

    sub.add_parser("status", help="Check remote Kaggle kernel status")
    p_pull = sub.add_parser("pull-output", help="Download, clean, summarize, and optionally archive remote outputs")
    p_pull.add_argument("--archive", default=None, help="Archive clean output into runs/kaggle_<name>/")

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
