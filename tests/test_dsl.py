"""Unit tests for the 0-999 compact command DSL compiler."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "competition"))
sys.path.insert(0, str(ROOT / "src"))

from gga.protocol import validate  # noqa: E402
from gga_agent.dsl import compile_dsl, has_opposing_dirs  # noqa: E402


def test_dsl_compiles_and_validates_all_commands() -> None:
    w, h = 1600, 900
    cases = [
        "click 500 500",
        "click (500, 300)",
        "dblclick 450 450",
        "rclick 250 750",
        "clicks 480 520 8",
        "move 100 900 300",
        "hover 200 400 250",
        "drag 200 500 800 500",
        "swipe 100 200 600 200",
        "tap ArrowRight 4",
        "press Space 2",
        "Space",
        "hold ArrowRight 500; hold ArrowRight+Space 300; hold ArrowRight",
        "hold w+Mouse 610 340 600; hold d+Mouse 700 350",
        "wait 400",
        "type Hello",
        "ACT: click 999 0",
    ]
    for cmd in cases:
        act = compile_dsl(cmd, w, h, meta={"cmd": cmd})
        assert act is not None, f"Failed to parse: {cmd}"
        validate(act.tool, act.params, w, h)

    assert has_opposing_dirs("hold d 100; hold a 100")
    assert has_opposing_dirs("tap ArrowUp 1; hold ArrowDown 200")
    assert not has_opposing_dirs("hold d+Mouse 500 500")


def test_dsl_rejects_garbage_and_handles_skip() -> None:
    sk = compile_dsl("skip", 800, 600)
    assert sk is not None and sk.tool == "skip"
    assert compile_dsl("nonsense foobar", 800, 600) is None


def test_dsl_drops_opposing_keys_and_handles_ms_tap() -> None:
    act = compile_dsl("hold w+a+s+d+Space 500", 800, 600)
    assert act is not None
    keys = act.params["steps"][0]["keys"]
    assert not ("w" in keys and "s" in keys)
    assert not ("a" in keys and "d" in keys)
    assert "Space" in keys

    tap_ms = compile_dsl("tap ArrowLeft 500", 800, 600)
    assert tap_ms is not None
    assert len(tap_ms.params["steps"]) == 2
    assert tap_ms.params["steps"][0]["duration_ms"] == 500

    hold_rel = compile_dsl("hold Mouse 480 500 800; release Mouse", 800, 600)
    assert hold_rel is not None
    validate(hold_rel.tool, hold_rel.params, 800, 600)

    key_echo = compile_dsl("tap KEY Space 1; hold KEY ArrowRight 500", 800, 600)
    assert key_echo is not None
    assert key_echo.params["steps"][0]["keys"] == ["Space"]
    assert key_echo.params["steps"][2]["keys"] == ["ArrowRight"]


def test_dsl_scroll_and_clear() -> None:
    scr = compile_dsl("scroll 500 500 300", 800, 600)
    assert scr is not None and scr.tool == "scroll"
    assert scr.params["dy"] == 300
    validate(scr.tool, scr.params, 800, 600)

    clr_seq = compile_dsl("clear; type hello", 800, 600)
    assert clr_seq is not None and clr_seq.tool == "sequence"
    assert clr_seq.params["steps"][0]["keys"] == ["Control", "a"]
    validate(clr_seq.tool, clr_seq.params, 800, 600)
