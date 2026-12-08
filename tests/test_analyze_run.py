"""Unit tests for organized run analysis, trace summarization, and run comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "scripts"), str(_ROOT / "src"), str(_ROOT / "competition")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_run as ar


def _write_holdout_game(
    holdout_dir: Path,
    game: str,
    score: float,
    raw: float,
    err_lines: list[str],
    *,
    steps: int = 80,
) -> None:
    holdout_dir.mkdir(parents=True, exist_ok=True)
    (holdout_dir / f"{game}.json").write_text(
        json.dumps({
            "game": game,
            "steps": steps,
            "status": "ok",
            "action_error_count": 0,
            "score": score,
            "reading": {"state": "playing", "value": raw, "best_value": raw},
        })
    )
    (holdout_dir / f"{game}.err").write_text("\n".join(err_lines) + "\n")


def test_analyze_run_splits_traces_and_compare(tmp_path: Path) -> None:
    base = tmp_path / "base_run"
    cur = tmp_path / "cur_run"

    _write_holdout_game(
        base / "holdout_results",
        "pulse",
        0.5,
        10.0,
        ["[TRACE t=1.2s MENU on=0 worked='click 50%,20%']", "[TRACE t=18.0s COACH scr='a' act='x']"],
    )
    _write_holdout_game(
        base / "holdout_results",
        "cat_out",
        0.0,
        0.0,
        ["[TRACE t=1.0s MENU on=1 worked=None]", "[TRACE t=28.0s st=90 mode='act' act='[act] tap Space']"],
    )

    _write_holdout_game(
        cur / "holdout_results",
        "pulse",
        1.0,
        20.0,
        ["[TRACE t=1.2s MENU on=0 worked='click 50%,20%']", "[TRACE t=14.0s COACH scr='a' act='x']"],
    )
    _write_holdout_game(
        cur / "holdout_results",
        "cat_out",
        0.8,
        16.0,
        [
            "[TRACE t=1.0s MENU on=0 worked='tap Space']",
            "[TRACE t=10.5s CTL_START len=120]",
            "[TRACE t=10.5s COACH scr='Title' act='tap Enter']",
            "[TRACE t=10.7s st=20 mode='coach-menu' act='[coach-menu] tap Enter']",
        ],
    )

    report = ar.build_run_report(cur)
    assert "Core (14g)" in report
    assert "Extra (10g)" in report
    assert "Telemetry: COACH=2 | CTL_START=1 | CTL_REJECT=0 | coach-menu=1 | TURN_EXIT=0" in report
    assert "Zero / Non-OK Triage" not in report

    base_report = ar.build_run_report(base)
    assert "Zero / Non-OK Triage (1)" in base_report
    assert "cat_out" in base_report

    diff = ar.format_compare_report(cur, base)
    assert "0.500   1.000   +0.500" in diff or "+0.500" in diff
    assert "0.000   0.800   +0.800" in diff or "+0.800" in diff
    assert "Extra 10g" in diff and "+0.8000" in diff


def test_core_engine_suppresses_empty_coach_stats_print(capsys) -> None:
    from gga_agent import core_engine as ce

    saved = dict(ce.COACH_STATS)
    try:
        for k in list(ce.COACH_STATS):
            ce.COACH_STATS[k] = 0 if isinstance(ce.COACH_STATS[k], int) else 0.0
        ce.QwenAgent()
        out = capsys.readouterr().out
        assert "coach thinking so far" not in out
    finally:
        ce.COACH_STATS.update(saved)
