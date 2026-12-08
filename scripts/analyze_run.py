"""Organized telemetry, split scoring, and run-comparison analyzer."""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GAMES_EXTRA = ROOT / "holdout" / "data" / "extra_games" / "games_extra.json"

CORE_14 = frozenset({
    "boing_kat", "bridge_the_gap", "captain_katamov", "dive_and_pick", "falling_down",
    "far_from_ground_control", "glitched_15", "lovely_drive", "pulse", "radius_raid",
    "reverse_ground_battle", "roads", "sopwith_back", "terraform",
})
EXTRA_10 = frozenset({
    "backspace_figadore", "cat_out", "gauntlet_13c", "hyperspace", "junojs",
    "lazer_car", "rainbow_dash", "starship_toggle", "stay_off_the_line", "super_section",
})

_COACH_TIME_RE = re.compile(r"t=([0-9.]+)s COACH ")
_WORKED_RE = re.compile(r"MENU on=\d+ worked=('[^']*'|None)")


@dataclass(frozen=True)
class TraceStats:
    """Compact trace summary parsed from a holdout game's .err log."""

    coach: int = 0
    ctl_start: int = 0
    ctl_reject: int = 0
    coach_menu: int = 0
    turn_exit: int = 0
    first_coach_t: float | None = None
    worked: str | None = None
    last_trace: str = ""


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _game_split(gid: str) -> str:
    if gid in CORE_14:
        return "14g"
    if gid in EXTRA_10:
        return "10g"
    return "other"


def _parse_err_trace(err_path: Path) -> TraceStats:
    """Extract Coach, controller, menu-escape, and tail trace fields from one .err log."""
    if not err_path.is_file():
        return TraceStats()
    txt = err_path.read_text(errors="replace")
    first_m = _COACH_TIME_RE.search(txt)
    worked_matches = _WORKED_RE.findall(txt)
    worked = worked_matches[-1] if worked_matches else None
    trace_lines = [ln.strip() for ln in txt.splitlines() if ln.strip().startswith("[TRACE ")]
    last_trace = trace_lines[-1] if trace_lines else ""
    if len(last_trace) > 72:
        last_trace = last_trace[:69] + "..."
    return TraceStats(
        coach=txt.count(" COACH "),
        ctl_start=txt.count(" CTL_START "),
        ctl_reject=txt.count(" CTL_REJECT "),
        coach_menu=txt.count("mode='coach-menu'"),
        turn_exit=txt.count(" TURN_EXIT "),
        first_coach_t=float(first_m.group(1)) if first_m else None,
        worked=worked,
        last_trace=last_trace,
    )


def _format_notes(tr: TraceStats) -> str:
    parts: list[str] = []
    if tr.first_coach_t is not None:
        parts.append(f"c@{tr.first_coach_t:.1f}s")
    else:
        parts.append("no_coach")
    if tr.worked and tr.worked != "None":
        parts.append(f"start={tr.worked}")
    elif tr.worked == "None":
        parts.append("start=None")
    if tr.coach_menu:
        parts.append(f"cm={tr.coach_menu}")
    if tr.turn_exit:
        parts.append(f"tex={tr.turn_exit}")
    return " ".join(parts)


def collect_holdout_data(run_dir: Path) -> dict[str, object]:
    """Load per-game JSON results, metadata splits, and matching .err trace metrics."""
    meta_games = json.loads(GAMES_EXTRA.read_text())["games"] if GAMES_EXTRA.is_file() else {}
    files = sorted(run_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No game JSON files under {run_dir}")

    rows: list[dict[str, object]] = []
    by_genre: dict[str, list[float]] = defaultdict(list)
    by_split_norm: dict[str, list[float]] = defaultdict(list)
    by_split_json: dict[str, list[float]] = defaultdict(list)
    all_norm: list[float] = []
    all_json: list[float] = []
    unseen_norm: list[float] = []
    menu_escaped = 0
    menu_total = 0

    for fp in files:
        row = json.loads(fp.read_text())
        gid = str(row.get("game") or row.get("game_id") or fp.stem)
        spec = meta_games.get(gid, {})
        genre = str(spec.get("genre", "?"))
        trivial = bool(spec.get("trivial"))
        sc = spec.get("scoring") or {}
        reading = row.get("reading") or {}
        raw = reading.get("best_value", reading.get("value"))
        json_score = row.get("score")
        json_val = float(json_score) if isinstance(json_score, (int, float)) else None
        errs = int(row.get("action_error_count", 0))
        steps = row.get("steps")
        tr = _parse_err_trace(fp.with_suffix(".err"))
        split = _game_split(gid)

        idle = sc.get("idle")
        ref = sc.get("reference")
        norm: float | None = None
        if raw is not None and idle is not None and ref is not None and ref > idle:
            norm = min(1.0, max(0.0, (float(raw) - float(idle)) / (float(ref) - float(idle))))
            if not trivial:
                by_genre[genre].append(norm)
                by_split_norm[split].append(norm)
                all_norm.append(norm)
                if gid != "off_line":
                    unseen_norm.append(norm)
        elif not sc:
            menu_total += 1
            idle_cal = (spec.get("calibration") or {}).get("idle", 0)
            if raw is not None and float(raw) > float(idle_cal):
                menu_escaped += 1

        if json_val is not None and not trivial:
            by_split_json[split].append(json_val)
            all_json.append(json_val)

        rows.append({
            "game": gid,
            "split": split,
            "genre": genre,
            "trivial": trivial,
            "status": str(row.get("status", "?")),
            "steps": int(steps) if isinstance(steps, int) else None,
            "raw": float(raw) if raw is not None else None,
            "json_score": json_val,
            "norm": norm,
            "errs": errs,
            "trace": tr,
        })

    return {
        "run_dir": run_dir,
        "rows": rows,
        "by_genre": dict(by_genre),
        "by_split_norm": dict(by_split_norm),
        "by_split_json": dict(by_split_json),
        "all_norm": all_norm,
        "all_json": all_json,
        "unseen_norm": unseen_norm,
        "menu_escaped": menu_escaped,
        "menu_total": menu_total,
    }


def _split_line(label: str, norms: list[float], jsons: list[float]) -> str:
    parts = [f"  {label:14}"]
    if norms:
        nz_n = sum(1 for x in norms if x > 0.0)
        parts.append(f"norm={statistics.fmean(norms):.4f} ({nz_n}/{len(norms)} nz)")
    if jsons:
        nz_j = sum(1 for x in jsons if x > 0.0)
        parts.append(f"json={statistics.fmean(jsons):.4f} ({nz_j}/{len(jsons)} nz)")
    return "  |  ".join(parts)


def format_holdout_report(run_dir: Path) -> str:
    """Return a cleanly aligned holdout table, split summary, and 0-score triage report."""
    data = collect_holdout_data(run_dir)
    rows: list[dict[str, object]] = data["rows"]  # type: ignore[assignment]
    lines: list[str] = [
        f"=== Holdout Evaluation: {run_dir.parent.name if run_dir.name == 'holdout_results' else run_dir.name} ===",
        f"{'game':24} {'split':5} {'genre':10} {'stat':4} {'st':>3} {'json':>6} {'norm':>6} {'ch':>3} {'ctl':>3} {'rej':>3}  notes",
    ]
    tot_ch = tot_ctl = tot_rej = tot_cm = tot_te = 0
    zeros: list[tuple[dict[str, object], TraceStats]] = []

    for r in rows:
        tr: TraceStats = r["trace"]  # type: ignore[assignment]
        tot_ch += tr.coach
        tot_ctl += tr.ctl_start
        tot_rej += tr.ctl_reject
        tot_cm += tr.coach_menu
        tot_te += tr.turn_exit
        js = r["json_score"]
        nm = r["norm"]
        st = r["steps"]
        js_s = "  n/a" if js is None else f"{float(js):.3f}"
        nm_s = "  n/a" if nm is None else f"{float(nm):.3f}"
        st_s = "-" if st is None else f"{int(st):d}"
        lines.append(
            f"{str(r['game']):24} {str(r['split']):5} {str(r['genre']):10} {str(r['status'])[:4]:4} "
            f"{st_s:>3} {js_s:>6} {nm_s:>6} {tr.coach:3d} {tr.ctl_start:3d} {tr.ctl_reject:3d}  {_format_notes(tr)}"
        )
        effective = js if js is not None else nm
        if not r["trivial"] and ((effective is not None and float(effective) <= 0.0) or r["status"] != "ok"):
            zeros.append((r, tr))

    lines.append("\n--- Splits & Totals ---")
    all_n: list[float] = data["all_norm"]  # type: ignore[assignment]
    all_j: list[float] = data["all_json"]  # type: ignore[assignment]
    sp_n: dict[str, list[float]] = data["by_split_norm"]  # type: ignore[assignment]
    sp_j: dict[str, list[float]] = data["by_split_json"]  # type: ignore[assignment]
    if all_n or all_j:
        lines.append(_split_line(f"Overall ({len(all_j or all_n)}g)", all_n, all_j))
    if sp_n.get("14g") or sp_j.get("14g"):
        lines.append(_split_line("Core (14g)", sp_n.get("14g", []), sp_j.get("14g", [])))
    if sp_n.get("10g") or sp_j.get("10g"):
        lines.append(_split_line("Extra (10g)", sp_n.get("10g", []), sp_j.get("10g", [])))
    unseen_n: list[float] = data["unseen_norm"]  # type: ignore[assignment]
    if unseen_n and len(unseen_n) != len(all_n):
        lines.append(f"  Unseen norm mean ({len(unseen_n)}g): {statistics.fmean(unseen_n):.4f}")
    if data["menu_total"]:
        lines.append(f"  Menu-gated beaten idle: {data['menu_escaped']}/{data['menu_total']}")
    lines.append(
        f"  Telemetry: COACH={tot_ch} | CTL_START={tot_ctl} | CTL_REJECT={tot_rej} "
        f"| coach-menu={tot_cm} | TURN_EXIT={tot_te}"
    )

    by_genre: dict[str, list[float]] = data["by_genre"]  # type: ignore[assignment]
    if by_genre:
        lines.append("\n--- Genres (norm) ---")
        lines.extend(
            f"  {g:12} ({len(vals):2d}): {statistics.fmean(vals):.4f}"
            for g, vals in sorted(by_genre.items())
        )

    if zeros:
        lines.append(f"\n--- Zero / Non-OK Triage ({len(zeros)}) ---")
        for r, tr in zeros:
            raw_s = "-" if r["raw"] is None else f"{float(r['raw']):g}"
            lines.append(
                f"  {str(r['game']):24} [{r['split']}] raw={raw_s} COACH={tr.coach} CTL={tr.ctl_start} "
                f"start={tr.worked or '?'} last={tr.last_trace or '-'}"
            )
    return "\n".join(lines)


def format_sample_report(run_dir: Path) -> str:
    """Return formatted cadence, latency, and screen-stall stats for a gga.runner run."""
    episodes = sorted(run_dir.glob("*/episode.json"))
    if not episodes:
        raise FileNotFoundError(f"No episode.json files under {run_dir}")

    lines: list[str] = [
        f"=== Sample Run Telemetry: {run_dir.parent.name if run_dir.name == 'sample_results' else run_dir.name} ===",
        f"{'game':20} {'status':8} {'steps':>5} {'lag1%':>6} {'skip%':>6} "
        f"{'static%':>7} {'refus':>5} {'drop':>4} {'p50ms':>6} {'p95ms':>6} {'maxms':>6} {'spd':>5}",
    ]
    for ep_path in episodes:
        ep = json.loads(ep_path.read_text())
        steps_path = ep_path.with_name("steps.jsonl")
        latencies: list[float] = []
        skips = static = total = 0
        prev_sha: str | None = None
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
        lines.append(
            f"{ep.get('game', ep_path.parent.name):20} {ep.get('status', '?'):8} {total:5d} "
            f"{lag1_pct:5.1f}% {skip_pct:5.1f}% {static_pct:6.1f}% "
            f"{int(cadence.get('refused', 0)):5d} {int(cadence.get('dropped', 0)):4d} "
            f"{_percentile(latencies, 0.50):6.1f} {_percentile(latencies, 0.95):6.1f} "
            f"{(latencies[-1] if latencies else 0.0):6.1f} {speed:5.2f}"
        )
    return "\n".join(lines)


def _resolve_holdout_dir(path: Path) -> Path:
    return path / "holdout_results" if (path / "holdout_results").is_dir() else path


def format_compare_report(cur_path: Path, base_path: Path) -> str:
    """Compare two holdout runs per-game and across 24g / 14g / 10g splits."""
    cur_data = collect_holdout_data(_resolve_holdout_dir(cur_path))
    base_data = collect_holdout_data(_resolve_holdout_dir(base_path))
    cur_map = {str(r["game"]): r for r in cur_data["rows"]}  # type: ignore[arg-type]
    base_map = {str(r["game"]): r for r in base_data["rows"]}  # type: ignore[arg-type]
    games = sorted(set(cur_map) | set(base_map))

    lines: list[str] = [
        f"=== Comparison: {base_path.name} -> {cur_path.name} ===",
        f"{'game':24} {'split':5} {'base':>6} {'cur':>6} {'delta':>7} {'ch':>7} {'ctl':>7}",
    ]
    for g in games:
        b = base_map.get(g)
        c = cur_map.get(g)
        split = str((c or b)["split"])  # type: ignore[index]
        bs = None if b is None else (b["json_score"] if b["json_score"] is not None else b["norm"])
        cs = None if c is None else (c["json_score"] if c["json_score"] is not None else c["norm"])
        b_s = "   n/a" if bs is None else f"{float(bs):.3f}"
        c_s = "   n/a" if cs is None else f"{float(cs):.3f}"
        d_s = "    n/a" if (bs is None or cs is None) else f"{float(cs) - float(bs):+7.3f}"
        bt: TraceStats = b["trace"] if b else TraceStats()  # type: ignore[assignment]
        ct: TraceStats = c["trace"] if c else TraceStats()  # type: ignore[assignment]
        ch_s = f"{bt.coach}->{ct.coach}"
        ctl_s = f"{bt.ctl_start}->{ct.ctl_start}"
        lines.append(f"{g:24} {split:5} {b_s:>6} {c_s:>6} {d_s:>7} {ch_s:>7} {ctl_s:>7}")

    def _mean(vals: list[float]) -> float:
        return statistics.fmean(vals) if vals else 0.0

    lines.append("\n--- Split Deltas (JSON mean) ---")
    for name, b_list, c_list in (
        ("Overall 24g", base_data["all_json"], cur_data["all_json"]),
        ("Core 14g", base_data["by_split_json"].get("14g", []), cur_data["by_split_json"].get("14g", [])),  # type: ignore[union-attr]
        ("Extra 10g", base_data["by_split_json"].get("10g", []), cur_data["by_split_json"].get("10g", [])),  # type: ignore[union-attr]
    ):
        bm, cm = _mean(b_list), _mean(c_list)  # type: ignore[arg-type]
        lines.append(f"  {name:12}: {bm:.4f} -> {cm:.4f} ({cm - bm:+.4f})")
    return "\n".join(lines)


def build_run_report(run_dir: Path, kind: str = "auto") -> str:
    """Format complete holdout + sample summary text for any local or pulled Kaggle run."""
    if kind == "auto":
        kind = "sample" if list(run_dir.glob("*/episode.json")) else "holdout"
    sections: list[str] = []
    if kind == "sample":
        sections.append(format_sample_report(run_dir))
    elif (run_dir / "holdout_results").is_dir() or (run_dir / "sample_results").is_dir():
        h_dir = run_dir / "holdout_results"
        s_dir = run_dir / "sample_results"
        if h_dir.is_dir() and list(h_dir.glob("*.json")):
            sections.append(format_holdout_report(h_dir))
        if s_dir.is_dir() and list(s_dir.glob("*/episode.json")):
            sections.append(format_sample_report(s_dir))
    else:
        sections.append(format_holdout_report(run_dir))
    return "\n\n".join(sections)


def analyze_sample_run(run_dir: Path) -> None:
    """Print cadence, latency, and screen-stall stats for a gga.runner run."""
    print(format_sample_report(run_dir))


def analyze_holdout_run(run_dir: Path) -> None:
    """Print organized holdout summary table for a holdout run."""
    print(format_holdout_report(run_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Path to sample, holdout, or Kaggle run directory")
    parser.add_argument("--kind", choices=("auto", "sample", "holdout"), default="auto")
    parser.add_argument("--compare", type=Path, default=None, help="Optional baseline run directory to diff against")
    parser.add_argument("--write-summary", action="store_true", help="Write <run_dir>/SUMMARY.txt alongside stdout")
    args = parser.parse_args()

    text = build_run_report(args.run_dir, kind=args.kind)
    if args.compare is not None:
        text = text + "\n\n" + format_compare_report(args.run_dir, args.compare)
    print(text)
    if args.write_summary:
        (args.run_dir / "SUMMARY.txt").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
