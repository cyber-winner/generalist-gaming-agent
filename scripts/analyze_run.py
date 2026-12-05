"""Telemetry and scoring summary analyzer for gga.runner and holdout runs."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAMES_EXTRA = ROOT / "holdout" / "data" / "extra_games" / "games_extra.json"


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def analyze_sample_run(run_dir: Path) -> None:
    """Summarize cadence, latency, and screen-stall stats for a gga.runner run."""
    episodes = sorted(run_dir.glob("*/episode.json"))
    if not episodes:
        raise FileNotFoundError(f"No episode.json files under {run_dir}")

    print(f"=== Sample Run Telemetry: {run_dir.name} ===")
    header = (
        f"{'game':20} {'status':8} {'steps':>5} {'lag1%':>6} {'skip%':>6} "
        f"{'static%':>7} {'refus':>5} {'drop':>4} {'p50ms':>6} {'p95ms':>6} {'maxms':>6} {'spd':>5}"
    )
    print(header)
    for ep_path in episodes:
        ep = json.loads(ep_path.read_text())
        steps_path = ep_path.with_name("steps.jsonl")
        latencies: list[float] = []
        skips = 0
        static = 0
        prev_sha: str | None = None
        total = 0
        if steps_path.is_file():
            for line in steps_path.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                total += 1
                latencies.append(float(rec.get("reply_s", rec.get("wall_latency_s", 0.0))) * 1000.0)
                if rec.get("tool") == "skip":
                    skips += 1
                sha = rec.get("obs_image_sha256")
                if prev_sha is not None and sha == prev_sha:
                    static += 1
                prev_sha = sha

        latencies.sort()
        cadence = ep.get("cadence_stats") or {}
        replies = max(1, int(cadence.get("replies", total or 1)))
        lag1 = int((cadence.get("lag") or {}).get("1", 0))
        lag1_pct = 100.0 * lag1 / replies
        skip_pct = 100.0 * skips / max(1, total)
        static_pct = 100.0 * static / max(1, total - 1) if total > 1 else 0.0
        speed = (ep.get("render_stats") or {}).get("speed", 0.0)
        print(
            f"{ep.get('game', ep_path.parent.name):20} {ep.get('status', '?'):8} {total:5d} "
            f"{lag1_pct:5.1f}% {skip_pct:5.1f}% {static_pct:6.1f}% "
            f"{int(cadence.get('refused', 0)):5d} {int(cadence.get('dropped', 0)):4d} "
            f"{_percentile(latencies, 0.50):6.1f} {_percentile(latencies, 0.95):6.1f} "
            f"{(latencies[-1] if latencies else 0.0):6.1f} {speed:5.2f}"
        )


def analyze_holdout_run(run_dir: Path) -> None:
    """Summarize per-game, per-genre, and strictly-unseen scores for a holdout run."""
    meta_games = json.loads(GAMES_EXTRA.read_text())["games"]
    files = sorted(run_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No game JSON files under {run_dir}")

    print(f"=== Holdout Evaluation: {run_dir.name} ===")
    print(f"{'game':28} {'genre':10} {'triv':4} {'status':8} {'raw':>10} {'norm':>7} {'errs':>4}")

    by_genre: dict[str, list[float]] = defaultdict(list)
    all_nontrivial: list[float] = []
    unseen_nontrivial: list[float] = []
    menu_escaped = 0
    menu_total = 0

    for fp in files:
        row = json.loads(fp.read_text())
        gid = row.get("game", fp.stem)
        spec = meta_games.get(gid, {})
        genre = spec.get("genre", "?")
        trivial = bool(spec.get("trivial"))
        sc = spec.get("scoring") or {}
        reading = row.get("reading") or {}
        raw = reading.get("best_value", reading.get("value"))
        errs = int(row.get("action_error_count", 0))

        idle = sc.get("idle")
        ref = sc.get("reference")
        norm: float | None = None
        if raw is not None and idle is not None and ref is not None and ref > idle:
            norm = min(1.0, max(0.0, (float(raw) - float(idle)) / (float(ref) - float(idle))))
            if not trivial:
                by_genre[genre].append(norm)
                all_nontrivial.append(norm)
                if gid != "off_line":
                    unseen_nontrivial.append(norm)
        elif not sc:
            menu_total += 1
            idle_cal = (spec.get("calibration") or {}).get("idle", 0)
            if raw is not None and float(raw) > float(idle_cal):
                menu_escaped += 1

        raw_s = "-" if raw is None else f"{float(raw):g}"
        norm_s = "n/a" if norm is None else f"{norm:.3f}"
        print(
            f"{gid:28} {genre:10} {'yes' if trivial else 'no':4} {row.get('status', '?'):8} "
            f"{raw_s:>10} {norm_s:>7} {errs:4d}"
        )

    print("\n--- Summary ---")
    for g in sorted(by_genre):
        vals = by_genre[g]
        print(f"  {g:12} ({len(vals):2d}): {statistics.fmean(vals):.4f}")
    if all_nontrivial:
        print(f"Non-trivial mean ({len(all_nontrivial)} games):          {statistics.fmean(all_nontrivial):.4f}")
    if unseen_nontrivial:
        print(f"Unseen non-trivial mean ({len(unseen_nontrivial)} games):   {statistics.fmean(unseen_nontrivial):.4f}")
    if menu_total:
        print(f"Unscored menu-gated games beaten idle: {menu_escaped}/{menu_total}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Path to sample or holdout run directory")
    parser.add_argument("--kind", choices=("auto", "sample", "holdout"), default="auto")
    args = parser.parse_args()

    kind = args.kind
    if kind == "auto":
        kind = "sample" if list(args.run_dir.glob("*/episode.json")) else "holdout"

    if kind == "sample":
        analyze_sample_run(args.run_dir)
    elif (args.run_dir / "holdout_results").is_dir() or (args.run_dir / "sample_results").is_dir():
        h_dir = args.run_dir / "holdout_results"
        s_dir = args.run_dir / "sample_results"
        if h_dir.is_dir() and list(h_dir.glob("*.json")):
            analyze_holdout_run(h_dir)
        if s_dir.is_dir() and list(s_dir.glob("*/episode.json")):
            analyze_sample_run(s_dir)
    else:
        analyze_holdout_run(args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
