"""Tests for AutoPILOT micro-controllers, pixel tracker, diff image, and stateful Coach."""
from __future__ import annotations

import io
import time

from PIL import Image, ImageDraw

from gga.protocol import Action, Observation
from gga_agent.agent import Agent
from gga_agent.autopilot import (
    CTL_MAX_ERR,
    CTL_STILL,
    Controller,
    CtlTracker,
    compile_controller,
    ctl_palette,
    ctl_view_from_bytes,
    extract_controller_source,
    trial_controller,
)
from gga_agent.perception import ScreenTrail, annotate_grid_999_jpeg, compute_visual_metrics, make_diff_image_jpeg
from gga_agent.vlm_client import CoachAdvice, CoachConvo, VLMManager, parse_coach_reply


def _scene_jpeg(
    *,
    width: int = 256,
    height: int = 256,
    player_xy: tuple[int, int] = (40, 128),
    goal_xy: tuple[int, int] = (200, 128),
    bg: tuple[int, int, int] = (15, 18, 28),
    hud_bar: bool = True,
) -> bytes:
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    if hud_bar:
        draw.rectangle([10, 8, 90, 20], fill=(150, 165, 200))
    px, py = player_xy
    gx, gy = goal_xy
    draw.rectangle([px - 8, py - 8, px + 8, py + 8], fill=(250, 250, 250))
    draw.rectangle([gx - 10, gy - 10, gx + 10, gy + 10], fill=(40, 230, 80))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_compile_controller_sandbox_rejects_unsafe_and_budget() -> None:
    good_src = extract_controller_source(
        """```python
def control(s):
    me = s.me() or s.nearest(s.find((250, 250, 250)), 500, 500)
    targets = s.find((40, 230, 80))
    if not me or not targets:
        return "DONE"
    t = s.nearest(targets, me)
    return "k Right" if t.x > me.x + 20 else "k Left"
```"""
    )
    assert good_src.startswith("def control")
    fn, err = compile_controller(good_src)
    assert fn is not None and err == ""

    unsafe_cases = [
        "import os\ndef control(s):\n    return 'k a'",
        "def control(s):\n    while True:\n        pass",
        "def control(s):\n    return open('/etc/passwd').read()",
        "def control(s):\n    return s.__dict__",
        "def control(s):\n    return eval('1+1')",
        "def helper(s):\n    return 'k a'",
        "def control(s):\n    if True return 'k a'",
    ]
    for bad in unsafe_cases:
        bad_fn, bad_err = compile_controller(bad)
        assert bad_fn is None and bad_err

    spin_fn, spin_err = compile_controller("def control(s):\n    for i in range(50000):\n        pass\n    return 'k a'")
    assert spin_fn is not None and spin_err == ""
    ctl = Controller(fn=spin_fn, src="spin", t0=0.0)
    view = ctl_view_from_bytes(_scene_jpeg())
    assert view is not None
    cmd, why = ctl.call(view, view, 0.2)
    assert cmd is None and "step limit" in why


def test_ctl_tracker_identifies_player_and_finds_colored_blobs() -> None:
    tracker = CtlTracker()
    prev_view = None
    # Simulate player box moving right/down/left/up in sync with keys across >= 11 frames.
    moves = [
        ("ArrowRight", (40, 128)),
        ("ArrowRight", (54, 128)),
        ("ArrowRight", (68, 128)),
        ("ArrowRight", (82, 128)),
        ("ArrowRight", (96, 128)),
        ("ArrowDown", (96, 142)),
        ("ArrowDown", (96, 156)),
        ("ArrowDown", (96, 170)),
        ("ArrowLeft", (82, 170)),
        ("ArrowLeft", (68, 170)),
        ("ArrowLeft", (54, 170)),
        ("ArrowUp", (54, 156)),
        ("ArrowRight", (68, 156)),
    ]
    t = 0.2
    cur_view = None
    for cmd, (px, py) in moves:
        prev_view = cur_view
        jpg = _scene_jpeg(player_xy=(px, py), goal_xy=(210, 160))
        cur_view = ctl_view_from_bytes(jpg)
        assert cur_view is not None
        tracker.update(cur_view, t, cmd=cmd, scene_change=False)
        t += 0.2

    me = tracker.me()
    assert me is not None
    # Final player position (68, 156) on 256px is ~265, 609 on 0-999 grid.
    assert abs(me.x - 265) <= 45 and abs(me.y - 609) <= 45
    pal = ctl_palette(cur_view, prev_view, tracker=tracker)
    assert "player (" in pal and "s.me()" in pal
    assert "40,230,80" in pal or "40,229,80" in pal or "moving now:" in pal


def test_parse_coach_reply_code_make_diff_and_coach_convo() -> None:
    raw = """SCREEN: gameplay
SCORE: 10
LEARNED: Green square is target
PLAN: Move toward green square
ACT: k Right
CODE:
```python
def control(s):
    g = s.find((40, 230, 80))
    return "k Right" if g else "DONE"
```"""
    parsed = parse_coach_reply(raw)
    assert parsed["SCREEN"] == "gameplay"
    assert parsed["ACT"] == "k Right"
    assert parsed["CODE"].startswith("def control(s):")
    assert "return 'k Right'" in parsed["CODE"] or 'return "k Right"' in parsed["CODE"]
    assert parse_coach_reply("SCREEN: m\nPLAN: p\nACT: s\nCODE: none")["CODE"] == "none"
    assert parse_coach_reply("SCREEN: m\nPLAN: p\nACT: s\nCODE: KEEP")["CODE"] == "keep"

    f1 = _scene_jpeg(player_xy=(40, 128), goal_xy=(200, 128))
    f2 = _scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128))
    diff_jpg = make_diff_image_jpeg(f1, f2)
    assert diff_jpg is not None and len(diff_jpg) > 200

    convo = CoachConvo(trim_tokens=500, keep_pairs=2)
    for i in range(4):
        msg = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": f"t={i}"}]}
        convo.add(msg, f"PLAN: p{i}", thought=f"think{i}", total_tokens=600)
    convo.maybe_trim("Brief")
    assert len(convo.messages) == 4
    assert convo.messages[0]["content"] == [{"type": "text", "text": "Brief\n(Earlier turns omitted; build on your prior conclusions.)\n\nt=2"}]


def test_agent_autopilot_closed_loop_override_keep_done_and_pause() -> None:
    agent = Agent()
    advice_queue: list[CoachAdvice] = []
    coach_payloads: list[dict[str, object]] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_payloads.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> object:
            return None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 0.0

    info = {
        "width": 256,
        "height": 256,
        "description": "Reach the green square",
        "controls": "Arrow keys",
        "remaining_s": 500.0,
        "fps": 20,
        "grid_frames": 4,
    }

    def _obs(
        px: int,
        gx: int,
        t_s: float,
        *,
        prog_left: float = 0.0,
    ) -> Observation:
        return Observation(
            image=_scene_jpeg(player_xy=(px, 128), goal_xy=(gx, 128)),
            elapsed_s=t_s,
            info=info,
            frames=[],
            program_left_s=prog_left,
            last_action={},
        )

    # Turn 1 establishes viewport & crop
    agent.step(_obs(40, 200, 0.2), [])

    # Coach delivers AutoPILOT code that chases green (40,230,80) vs white-ish player (250,250,250)
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="go right",
            plan="chase green",
            act_line="",
            game_index=1,
            elapsed_s=0.4,
            scene_hash="h",
            code_text=(
                "def control(s):\n"
                "    p = s.nearest(s.find((250, 250, 250)), 500, 500)\n"
                "    g = s.nearest(s.find((40, 230, 80)), p)\n"
                "    if abs(g.x - p.x) < 100:\n"
                "        return 'DONE'\n"
                "    return 'hold d' if g.x > p.x else 'hold a'\n"
            ),
        )
    )

    t0 = time.perf_counter()
    act2 = agent.step(_obs(50, 200, 0.4), [])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert act2.meta["mode"] == "controller"
    assert act2.meta["ctl"] == "hold d"
    assert act2.tool == "sequence"
    assert dt_ms < 100.0

    # Even with prog_left=1.2s, same command under CTL_RESEND_S uses ctl_keep skip
    act3 = agent.step(_obs(80, 200, 0.6, prog_left=1.2), [])
    assert act3.tool == "skip" and act3.meta["mode"] == "ctl_keep"

    # When target jumps to left of player, controller immediately overrides active sequence!
    act4 = agent.step(_obs(110, 30, 0.8, prog_left=1.0), [])
    assert act4.meta["mode"] == "controller"
    assert act4.meta["ctl"] == "hold a"

    # Returning DONE pauses controller cleanly and sets ctl_note
    act5 = agent.step(_obs(190, 200, 1.0, prog_left=0.8), [])
    assert agent._controller is not None and not agent._controller.on
    assert agent._controller.stopped == "DONE"
    assert act5.tool == "skip" and act5.meta["mode"] == "skip_running"

    # Immediate runtime error fails trial without overwriting existing paused controller;
    # deferred runtime error passes trial and pauses live controller after CTL_MAX_ERR errors.
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="1",
            learned="",
            plan="bad_now",
            act_line="",
            game_index=1,
            elapsed_s=1.2,
            scene_hash="h",
            code_text="def control(s):\n    return 123\n",
        )
    )
    agent.step(_obs(40, 200, 1.2), [])
    assert agent._controller is not None and agent._controller.stopped == "DONE"
    assert any("failed trial" in str(p.get("ctl_note", "")) for p in coach_payloads)

    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="1",
            learned="",
            plan="buggy",
            act_line="",
            game_index=1,
            elapsed_s=1.4,
            scene_hash="h",
            code_text=(
                "def control(s):\n"
                "    p = s.find((250, 250, 250))\n"
                "    return 123 if s.n >= 3 else ('hold d' if p else 'tap w')\n"
            ),
        )
    )
    for idx in range(3 + CTL_MAX_ERR):
        agent.step(_obs(40 + idx * 12, 200, 1.4 + idx * 0.2), [])
    assert agent._controller is not None and not agent._controller.on
    assert "errors" in agent._controller.stopped
    assert any(p.get("palette_report") and p.get("controller_status") for p in coach_payloads)

    # Identical frames CTL_STILL times pause a live controller automatically
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="1",
            learned="",
            plan="still test",
            act_line="",
            game_index=1,
            elapsed_s=3.2,
            scene_hash="h",
            code_text=(
                "def control(s):\n"
                "    return 'hold ArrowRight' if s.find((250, 250, 250)) else 'tap Space'\n"
            ),
        )
    )
    for k in range(CTL_STILL + 3):
        agent.step(_obs(60, 200, 3.2 + k * 0.2), [])
    assert agent._controller is not None and not agent._controller.on
    assert f"still {CTL_STILL}x" in agent._controller.stopped


def test_controller_rejects_opposing_dirs_and_respects_probe_gate() -> None:
    agent = Agent()
    advice_queue: list[CoachAdvice] = []
    coach_calls: list[float] = []
    coach_payloads: list[dict[str, object]] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(float(kwargs.get("elapsed_s", 0.0)))
            coach_payloads.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> object:
            return None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 0.0
    agent.coach_interval_s = 15.0
    agent.coach_ctl_interval_s = 6.0

    info = {
        "width": 256,
        "height": 256,
        "description": "Steer ship",
        "controls": "Arrow keys",
        "remaining_s": 500.0,
        "fps": 20,
        "grid_frames": 4,
    }
    # Immediate opposing directions fail trial; deferred opposing triggers runtime guard.
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="10",
            learned="steer",
            plan="go",
            act_line="",
            game_index=1,
            elapsed_s=2.0,
            scene_hash="h",
            code_text="def control(s):\n    return 'hold d 100; hold a 100'\n",
        )
    )
    agent.step(
        Observation(
            image=_scene_jpeg(player_xy=(40, 128), goal_xy=(200, 128)),
            elapsed_s=2.0,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert agent._controller is None
    assert any("opposing" in str(p.get("ctl_note", "")) for p in coach_payloads)

    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="10",
            learned="steer",
            plan="go",
            act_line="",
            game_index=1,
            elapsed_s=2.2,
            scene_hash="h",
            code_text=(
                "def control(s):\n"
                "    p = s.find((250, 250, 250))\n"
                "    return 'hold d 100; hold a 100' if s.n >= 3 else ('hold d' if p else 'hold a')\n"
            ),
        )
    )
    for idx in range(3 + CTL_MAX_ERR):
        ob = Observation(
            image=_scene_jpeg(player_xy=(40 + idx * 14, 128), goal_xy=(200, 128)),
            elapsed_s=2.2 + idx * 0.2,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        )
        agent.step(ob, [])
    assert agent._controller is not None and not agent._controller.on
    assert "opposing" in agent._controller.stopped

    # Mid-game after 15s (non-menu): probe_queue does not fire even if Actor gives None
    assert agent.lifecycle.state is not None
    agent.lifecycle.state.opening_escaped = True
    agent.lifecycle.state.probe_queue = ["Space", "Enter"]
    agent._last_moving_action = Action("sequence", {"steps": [{"keys": ["ArrowRight"], "duration_ms": 200}]}, {})
    ob_late = Observation(
        image=_scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128)),
        elapsed_s=18.0,
        info=info,
        frames=[],
        program_left_s=0.0,
        last_action={},
    )
    act_late = agent.step(ob_late, [])
    assert act_late.meta["mode"] == "repeat_moving"
    assert agent.lifecycle.state.probe_queue == ["Space", "Enter"]

    # Concurrent SGLang Coach triggers cleanly after t>=3.0s even if actor_busy and turn != 6,
    # and respects 6s cadence while controller runs.
    vlm2 = _FakeVLM()
    vlm2.actor_busy = True
    agent2 = Agent()
    agent2.vlm = vlm2  # type: ignore[assignment]
    agent2.actor_wait_s = 0.0
    agent2.coach_ctl_interval_s = 6.0
    agent2.coach_min_gap_s = 4.0
    for step_t in (1.0, 2.0, 4.0):
        ob_c = Observation(
            image=_scene_jpeg(player_xy=(80 + int(step_t * 10), 128), goal_xy=(200, 128)),
            elapsed_s=step_t,
            info=info,
            frames=[],
            program_left_s=0.8,
            last_action={},
        )
        agent2.step(ob_c, [])
    assert coach_calls and coach_calls[-1] == 4.0

    # ctl_min_elapsed_s gates premature controllers until t>=7s when s.me() isn't locked,
    # and a controller causing a scene_change death within 6s clears itself + sets ctl_note.
    agent2.ctl_min_elapsed_s = 7.0
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="",
            plan="premature",
            act_line="",
            game_index=1,
            elapsed_s=4.0,
            scene_hash="h",
            code_text="def control(s):\n    return 'hold ArrowLeft'\n",
        )
    )
    agent2.step(
        Observation(
            image=_scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128)),
            elapsed_s=4.2,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert agent2._controller is None
    assert "waiting for t>=7s" in (agent2.lifecycle.state.ctl_note if agent2.lifecycle.state else "")

    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="",
            plan="left wall",
            act_line="",
            game_index=1,
            elapsed_s=8.0,
            scene_hash="h",
            code_text="def control(s):\n    return 'hold ArrowLeft'\n",
        )
    )
    for idx in range(4):
        agent2.step(
            Observation(
                image=_scene_jpeg(player_xy=(120 - idx * 8, 128), goal_xy=(200, 128)),
                elapsed_s=8.0 + idx * 0.2,
                info=info,
                frames=[],
                program_left_s=0.0,
                last_action={},
            ),
            [],
        )
    assert agent2._controller is not None and agent2._controller.n >= 3
    # Trigger dramatic scene_change death with solid white flash frame
    agent2.step(
        Observation(
            image=_scene_jpeg(player_xy=(20, 20), goal_xy=(220, 220), bg=(235, 235, 235), hud_bar=False),
            elapsed_s=9.2,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert agent2._controller is None
    assert "died quickly" in (agent2.lifecycle.state.ctl_note if agent2.lifecycle.state else "")


def test_controller_loop_guard_idle_escape_and_hybrid_think(monkeypatch) -> None:
    agent = Agent()
    advice_queue: list[CoachAdvice] = []
    coach_calls: list[dict[str, object]] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> object:
            return None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 0.0
    agent.coach_interval_s = 3.5
    agent.ctl_min_elapsed_s = 7.0
    info = {
        "width": 256,
        "height": 256,
        "description": "Stay on green line",
        "controls": "Arrow keys",
        "remaining_s": 500.0,
        "fps": 20,
        "grid_frames": 4,
    }

    # Early turn (t < ctl_min_elapsed_s) launches fast non-thinking orientation Coach;
    # post-maturity turn launches thinking Coach.
    agent.step(
        Observation(
            image=_scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128)),
            elapsed_s=3.5,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert coach_calls and coach_calls[-1]["allow_think"] is False
    assert coach_calls[-1]["allow_code"] is False

    agent.step(
        Observation(
            image=_scene_jpeg(player_xy=(130, 128), goal_xy=(200, 128)),
            elapsed_s=7.2,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert len(coach_calls) >= 2 and coach_calls[-1]["allow_think"] is True
    assert coach_calls[-1]["allow_code"] is True

    # Routine active-controller turns stay non-thinking; non-controller post-maturity turns keep thinking.
    agent._maybe_launch_coach(
        agent.lifecycle.state,  # type: ignore[arg-type]
        Observation(
            image=_scene_jpeg(player_xy=(132, 128), goal_xy=(200, 128)),
            elapsed_s=15.0,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        compute_visual_metrics(
            _scene_jpeg(player_xy=(132, 128), goal_xy=(200, 128)),
            [],
            None,
            None,
        )[0],
        controller_active=True,
    )
    assert coach_calls[-1]["allow_think"] is False

    # 2x quick controller failures disable CODE in favor of Actor.
    agent._ctl_quick_deaths = 2
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="1",
            learned="",
            plan="blocked code",
            act_line="",
            game_index=1,
            elapsed_s=18.0,
            scene_hash="h",
            code_text="def control(s):\n    return 'hold ArrowLeft'\n",
        )
    )
    agent.step(
        Observation(
            image=_scene_jpeg(player_xy=(134, 128), goal_xy=(200, 128)),
            elapsed_s=20.0,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert agent._controller is None
    assert coach_calls[-1]["allow_code"] is False
    agent._ctl_quick_deaths = 0

    # Monotonic non-mouse repeat loop stops even when pixels move!
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="1",
            learned="",
            plan="bad loop",
            act_line="",
            game_index=1,
            elapsed_s=8.0,
            scene_hash="h",
            code_text="def control(s):\n    return 'hold ArrowRight'\n",
        )
    )
    for k in range(9):
        agent.step(
            Observation(
                image=_scene_jpeg(player_xy=(40 + k * 20, 128), goal_xy=(200, 128)),
                elapsed_s=8.0 + k * 0.2,
                info=info,
                frames=[],
                program_left_s=0.0,
                last_action={},
            ),
            [],
        )
    assert agent._controller is not None and not agent._controller.on
    assert "stuck_repeat" in agent._controller.stopped

    # Controller returning "" when idle (prog_left <= 0.20) yields to Actor after 3 ticks.
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="1",
            learned="",
            plan="idle test",
            act_line="",
            game_index=1,
            elapsed_s=12.0,
            scene_hash="h",
            code_text="def control(s):\n    return ''\n",
        )
    )
    modes: list[str] = []
    for k in range(4):
        act = agent.step(
            Observation(
                image=_scene_jpeg(player_xy=(60 + k * 15, 128), goal_xy=(200, 128)),
                elapsed_s=12.0 + k * 0.2,
                info=info,
                frames=[],
                program_left_s=0.0,
                last_action={},
            ),
            [],
        )
        modes.append(str(act.meta.get("mode")))
    assert modes[:2] == ["ctl_keep", "ctl_keep"]
    assert modes[2] != "ctl_keep"

    # Verify VLMManager._chat_coach respects allow_think flag cleanly.
    monkeypatch.setenv("GGA_VLM_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("GGA_COACH_THINK_TOKENS", "700")
    monkeypatch.setenv("GGA_COACH_MAX_TOKENS", "500")
    monkeypatch.setenv("GGA_COACH_STATEFUL", "1")
    mgr = VLMManager()
    seen_payloads: list[dict[str, object]] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, object]:
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "SCREEN: play\nSCORE: 1\nLEARNED: ok\nPLAN: go\nACT: tap Space 1\nCODE: none"
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }

    class _FakeClient:
        def post(self, url: str, json: dict[str, object], timeout: float) -> _FakeResp:
            seen_payloads.append(json)
            return _FakeResp()

    mgr._client = _FakeClient()  # type: ignore[assignment]
    mgr._chat_coach("sys", "brief", [{"type": "text", "text": "obs"}], "head", allow_think=False)
    mgr._chat_coach("sys", "brief", [{"type": "text", "text": "obs"}], "head", allow_think=True)
    assert seen_payloads[0]["chat_template_kwargs"]["enable_thinking"] is False  # type: ignore[index]
    assert seen_payloads[0]["max_tokens"] == 500
    assert seen_payloads[1]["chat_template_kwargs"]["enable_thinking"] is True  # type: ignore[index]
    assert seen_payloads[1]["max_tokens"] == 1200


def test_quick_death_without_me_lock_disables_code() -> None:
    agent = Agent()
    advice_queue: list[CoachAdvice] = []
    coach_calls: list[dict[str, object]] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> object:
            return None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 0.0
    agent.ctl_min_elapsed_s = 7.0
    info = {
        "width": 256,
        "height": 256,
        "description": "Stay on green line",
        "controls": "Arrow keys",
        "remaining_s": 500.0,
        "fps": 20,
        "grid_frames": 4,
    }
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="go",
            plan="run ctl",
            act_line="",
            game_index=1,
            elapsed_s=8.0,
            scene_hash="h",
            code_text="def control(s):\n    return 'tap ArrowRight' if s.t % 2 == 0 else 'tap ArrowUp'\n",
        )
    )
    for k in range(3):
        agent.step(
            Observation(
                image=_scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128)),
                elapsed_s=8.0 + k * 0.2,
                info=info,
                frames=[],
                program_left_s=0.0,
                last_action={},
            ),
            [],
        )
    assert agent._ctl_tracker.me() is None
    assert agent._controller is not None and agent._controller.n == 3
    agent.step(
        Observation(
            image=_scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128), bg=(235, 35, 35)),
            elapsed_s=9.0,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={},
        ),
        [],
    )
    assert agent._ctl_quick_deaths >= 2
    assert agent._controller is None
    assert coach_calls and coach_calls[-1]["allow_code"] is False


def test_v33_trial_controller_normalize_code_and_coach_act_guard() -> None:
    import numpy as np

    # 1. ScreenTrail standalone helper still detects 2-step A -> B -> A -> B cycle cleanly.
    trail = ScreenTrail()
    vec_a = np.zeros(64, dtype=np.float32)
    vec_b = np.full(64, 40.0, dtype=np.float32)
    trail.observe(0.0, vec_a, "")
    trail.observe(0.3, vec_b, "tap ArrowRight 1")
    trail.observe(0.6, vec_a, "tap ArrowLeft 1")
    trail.observe(0.9, vec_b, "tap ArrowRight 1")
    assert trail.route(1.0) == ""
    trail.observe(1.2, vec_a, "tap ArrowLeft 1")
    assert trail.route(1.3) == "tap ArrowRight 1 -> tap ArrowLeft 1"
    trail.clear()
    assert trail.route(1.3) == ""

    # 2. trial_controller: rejects pure literal keyboard loops & bad DSL,
    #    accepts Mouse/click, s.t/s.n state-based, and pixel-branching controllers.
    samples = []
    for t, px in [(0.2, 40), (0.6, 110), (1.0, 180)]:
        view = ctl_view_from_bytes(_scene_jpeg(player_xy=(px, 128)))
        assert view is not None
        samples.append((t, view))
    tracker = CtlTracker()

    const_src = 'def control(s):\n    return "hold ArrowRight"'
    const_fn, err = compile_controller(const_src)
    assert const_fn is not None and err == ""
    assert "constant open-loop" in trial_controller(const_fn, const_src, samples, tracker, 256, 256)

    mouse_src = 'def control(s):\n    return "click 500 500"'
    mouse_fn, _ = compile_controller(mouse_src)
    assert mouse_fn is not None
    assert trial_controller(mouse_fn, mouse_src, samples, tracker, 256, 256) == ""

    timed_src = "def control(s):\n    return 'hold ArrowRight' if s.t >= 0 else 'tap Space'"
    timed_fn, _ = compile_controller(timed_src)
    assert timed_fn is not None
    assert trial_controller(timed_fn, timed_src, samples, tracker, 256, 256) == ""

    reactive_src = (
        "def control(s):\n"
        "    p = s.nearest(s.find((250, 250, 250)), 500, 500)\n"
        "    return 'tap ArrowLeft' if (p and p.x > 400) else 'tap ArrowRight'"
    )
    react_fn, err2 = compile_controller(reactive_src)
    assert react_fn is not None and err2 == ""
    assert trial_controller(react_fn, reactive_src, samples, tracker, 256, 256) == ""

    same_branch_src = (
        "def control(s):\n"
        "    p = s.nearest(s.find((250, 250, 250)), 500, 500)\n"
        "    return 'tap ArrowLeft' if (p and p.x > 900) else 'tap ArrowRight'"
    )
    same_fn, err3 = compile_controller(same_branch_src)
    assert same_fn is not None and err3 == ""
    assert trial_controller(same_fn, same_branch_src, samples, tracker, 256, 256) == ""

    bad_dsl_src = 'def control(s):\n    return "bogus_cmd 999"'
    bad_fn, _ = compile_controller(bad_dsl_src)
    assert bad_fn is not None
    assert trial_controller(bad_fn, bad_dsl_src, samples, tracker, 256, 256)

    # 3. normalize_code bare fence fallback inside parse_coach_reply.
    raw_bare_fence = (
        "SCREEN: gameplay\n"
        "SCORE: 10\n"
        "LEARNED: green dot moves right\n"
        "PLAN: chase green\n"
        "ACT: tap ArrowRight 1\n"
        "```python\n"
        "def control(s):\n"
        "    return 'tap Space'\n"
        "```\n"
    )
    parsed = parse_coach_reply(raw_bare_fence)
    assert parsed["CODE"].startswith("def control(s):")
    assert "tap Space" in parsed["CODE"]

    # 4. Actor 1024px grid preserves fine resolution for 1600x1000 screens.
    big_img = Image.new("RGB", (1600, 1000), (20, 30, 40))
    big_buf = io.BytesIO()
    big_img.save(big_buf, format="JPEG", quality=90)
    actor_jpg = annotate_grid_999_jpeg(big_buf.getvalue(), max_side=1024, quality=88)
    with Image.open(io.BytesIO(actor_jpg)) as im:
        assert max(im.size) == 1024

    # 5. Agent.step v33: trial() blocks blind loop, keeps v29 1-img static calls,
    #    allows coach_act on non-static same-scene, and drops stale coach_act across scene_change.
    agent = Agent()
    advice_queue: list[CoachAdvice] = []
    actor_calls: list[dict[str, object]] = []
    coach_calls: list[dict[str, object]] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            actor_calls.append(dict(kwargs))
            return True

        def pop_actor_decision(self, game_index: int) -> object:
            return None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 0.0
    agent.ctl_min_elapsed_s = 0.0
    info = {
        "width": 256,
        "height": 256,
        "description": "Chase green",
        "controls": "Arrow keys",
        "remaining_s": 500.0,
        "fps": 20,
        "grid_frames": 4,
    }

    jpg1 = _scene_jpeg(player_xy=(40, 128), goal_xy=(200, 128))
    jpg2 = _scene_jpeg(player_xy=(110, 128), goal_xy=(200, 128))
    jpg3 = _scene_jpeg(player_xy=(180, 128), goal_xy=(200, 128))
    jpg_menu = _scene_jpeg(bg=(190, 30, 30), player_xy=(128, 128), goal_xy=(128, 40), hud_bar=False)

    agent.step(Observation(image=jpg1, elapsed_s=0.2, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    agent.step(Observation(image=jpg2, elapsed_s=0.6, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    agent.step(Observation(image=jpg3, elapsed_s=1.0, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert len(agent._ctl_samples) == 3

    # Trial rejects constant keyboard loop & forwards ctl_note to Coach
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="x",
            plan="move right",
            act_line="tap ArrowRight 1",
            game_index=1,
            elapsed_s=1.2,
            scene_hash="h",
            code_text=const_src,
        )
    )
    act_c = agent.step(Observation(image=jpg3, elapsed_s=1.4, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert agent._controller is None
    assert any("failed trial" in str(c.get("ctl_note", "")) for c in coach_calls)
    # coach_act fires even when step_diff >= 1.2 if scene didn't change; let's test animated same-scene!
    assert act_c.meta["mode"] == "coach_act"

    # Stale _pending_coach_act queued during an active sequence is discarded cleanly after scene_change
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="x",
            plan="old",
            act_line="tap ArrowUp 1",
            game_index=1,
            elapsed_s=1.6,
            scene_hash="h",
            code_text="none",
        )
    )
    agent.step(Observation(image=jpg3, elapsed_s=1.6, info=info, frames=[], program_left_s=0.8, last_action={}), [])
    assert agent._pending_coach_act is not None
    act_sc = agent.step(Observation(image=jpg_menu, elapsed_s=2.0, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert act_sc.meta["mode"] != "coach_act"

    # Settled static turn sends 1 image only (v29 speed/clarity behavior)
    agent.step(Observation(image=jpg_menu, elapsed_s=2.4, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    agent.step(Observation(image=jpg_menu, elapsed_s=2.8, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert actor_calls[-1]["prev_image_bytes"] is None
    assert "cycle_warning" not in actor_calls[-1]

    # Controller scene_change pauses controller and CODE: keep resumes cleanly
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="x",
            plan="chase",
            act_line="",
            game_index=1,
            elapsed_s=3.0,
            scene_hash="h",
            code_text=reactive_src,
        )
    )
    for i in range(6):
        agent.step(
            Observation(image=[jpg1, jpg2, jpg3][i % 3], elapsed_s=3.2 + i * 1.3, info=info, frames=[], program_left_s=0.0, last_action={}),
            [],
        )
    assert agent._controller is not None and agent._controller.on
    agent.step(Observation(image=jpg_menu, elapsed_s=11.0, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert agent._controller is not None and not agent._controller.on and agent._controller.stopped == "scene_change"

    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="resume",
            plan="keep going",
            act_line="",
            game_index=1,
            elapsed_s=11.4,
            scene_hash="h",
            code_text="keep",
        )
    )
    agent.step(Observation(image=jpg1, elapsed_s=11.6, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert agent._controller is not None and agent._controller.on


def test_v34_velocity_lead_fast_single_img_and_opening_repeat_escape() -> None:
    from gga_agent.autopilot import CtlState
    from gga_agent.dsl import compile_dsl
    from gga_agent.vlm_client import ActorDecision

    # 1. CtlTracker velocity tracking + moving_velocities() + CtlState.lead()
    tracker = CtlTracker()
    prev_v = None
    cur_v = None
    for idx, gx in enumerate((80, 100, 120, 140)):
        prev_v = cur_v
        cur_v = ctl_view_from_bytes(_scene_jpeg(player_xy=(40, 200), goal_xy=(gx, 120)))
        assert cur_v is not None
        tracker.update(cur_v, 0.2 * (idx + 1), cmd="", scene_change=False)

    assert cur_v is not None
    vel_str = tracker.moving_velocities()
    assert "moves (+" in vel_str
    pal = ctl_palette(cur_v, prev_v, tracker=tracker)
    assert "velocities (/0.2s):" in pal

    st = CtlState(cur_v, prev_v, {}, 0.8, 3, "", tracker=tracker)
    foes = st.find((40, 230, 80))
    assert foes
    lx, ly = st.lead(foes[0], 0.2)
    assert foes[0].x + 30 <= lx <= foes[0].x + 100
    assert abs(ly - foes[0].y) <= 10
    # Extreme lead horizon is clamped to <= +100 grid units
    lx_far, _ = st.lead(foes[0], 5.0)
    assert lx_far <= foes[0].x + 100

    # 2. Moving turns > 3 with noop_streak == 0 stay 1-img fast (prev_image_bytes is None),
    #    and static opening repeat >= 3 escapes cleanly at static_steps >= 8.
    agent = Agent()
    actor_calls: list[dict[str, object]] = []
    actor_queue: list[ActorDecision] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> None:
            return None

        def trigger_coach(self, **kwargs: object) -> bool:
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            actor_calls.append(dict(kwargs))
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            return actor_queue.pop(0) if actor_queue else None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 999.0
    info = {
        "width": 256,
        "height": 256,
        "description": "Blast enemies",
        "controls": "Click PLAY, Arrow keys",
        "remaining_s": 500.0,
        "fps": 20,
        "grid_frames": 4,
    }
    img_a = _scene_jpeg(bg=(20, 30, 50), player_xy=(40, 128), goal_xy=(200, 128))
    img_b = _scene_jpeg(bg=(45, 30, 50), player_xy=(180, 128), goal_xy=(60, 128))
    for i in range(6):
        im = img_a if i % 2 == 0 else img_b
        agent.step(Observation(image=im, elapsed_s=0.2 * (i + 1), info=info, frames=[], program_left_s=0.0, last_action={}), [])
    # Turn 2..3 (step_diff >= 1.2) and turn 6 (large diff / every 3rd launch) include prev;
    # gentle moving turns outside % 3 keep 1-img speed.
    assert len(actor_calls) == 6
    assert actor_calls[1]["prev_image_bytes"] is not None
    assert actor_calls[5]["prev_image_bytes"] is not None
    img_a2 = _scene_jpeg(bg=(20, 30, 50), player_xy=(65, 128), goal_xy=(200, 128))
    img_a3 = _scene_jpeg(bg=(20, 30, 50), player_xy=(90, 128), goal_xy=(200, 128))
    agent.step(Observation(image=img_a2, elapsed_s=1.4, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    agent.step(Observation(image=img_a3, elapsed_s=1.6, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert actor_calls[-1]["prev_image_bytes"] is None

    # Opening repeat escape: static screen + 3 identical repeated Actor clicks escapes by static_steps>=8
    agent2 = Agent()
    agent2.vlm = _FakeVLM()  # type: ignore[assignment]
    agent2.actor_wait_s = 0.0
    agent2.actor_moving_wait_s = 0.0
    agent2.coach_min_gap_s = 999.0
    modes: list[str] = []
    for i in range(10):
        actor_queue.append(
            ActorDecision(
                action=compile_dsl("click 500 500", 256, 256),  # type: ignore[arg-type]
                summary="click 500 500",
                game_index=1,
                elapsed_s=0.2 * (i + 1),
                created_wall_t=0.0,
                latency_s=0.05,
            )
        )
        act = agent2.step(Observation(image=img_a, elapsed_s=0.2 * (i + 1), info=info, frames=[], program_left_s=0.0, last_action={}), [])
        modes.append(str((act.meta or {}).get("mode", "")))
    assert any(m.startswith(("opener", "unstuck")) for m in modes)

def test_v44_ctl_blobs_sparse_parity_and_draft_view() -> None:
    """Verify sparse cell-DFS blob parity on non-multiple masks and draft-scaled sprite view."""
    import numpy as np
    from gga_agent.autopilot import CTL_SIDE, ctl_blobs

    h, w = 53, 79
    img = np.zeros((h, w, 3), dtype=np.int16)
    static = np.zeros((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=bool)
    # Single-component diagonal-8-connected patch across cell boundary (exercises comp_id == 1 path).
    mask[3, 3] = True
    mask[4, 4] = True
    mask[5, 4] = True
    img[mask] = (210, 80, 40)
    static[3:6, 3:5] = True

    assert ctl_blobs(mask, limit=0) == []
    assert ctl_blobs(np.zeros((h, w), dtype=bool)) == []
    single = ctl_blobs(mask, min_n=2, img=img, static=static)
    assert len(single) == 1
    assert single[0].n == 3
    assert single[0].rgb == (210, 80, 40)
    assert single[0].static is True
    assert single[0].x0 == int(3 * (1000.0 / w))
    assert single[0].y1 == max(0, int((5 + 1) * (1000.0 / h)) - 1)

    # Multi-component mask including a 1px speckle filtered by min_n=2 (comp_id > 1 path).
    mask[30:35, 50:55] = True
    img[30:35, 50:55] = (30, 220, 90)
    mask[10, 70] = True
    multi = ctl_blobs(mask, limit=10, min_n=2, img=img, static=static)
    assert len(multi) == 2
    assert multi[0].n == 25 and multi[0].rgb == (30, 220, 90) and multi[0].static is False
    assert multi[1] == single[0]

    # Verify high-resolution draft decode retains sprite contrast and supports crop_box.
    canvas = Image.new("RGB", (1280, 720), (10, 20, 40))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([620, 340, 648, 368], fill=(250, 35, 35))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=90)
    jpg = buf.getvalue()

    view = ctl_view_from_bytes(jpg)
    assert view is not None
    assert max(view.shape[:2]) <= CTL_SIDE
    red_px = (view[..., 0] > 180) & (view[..., 1] < 80)
    assert int(red_px.sum()) >= 4

    cropped = ctl_view_from_bytes(jpg, crop_box=(600, 320, 720, 420))
    assert cropped is not None and cropped.shape == (100, 120, 3)


def test_v47_convo_trim_and_turn_mode_mouse_gate_settle() -> None:
    """Verify CoachConvo strips oldest images cleanly at 8k budget and gates MODE: turns to mouse-only screens."""
    convo = CoachConvo(trim_tokens=8000, keep_pairs=2)
    m1 = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img1"}}, {"type": "text", "text": "t=3s"}]}
    m2 = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img2"}}, {"type": "text", "text": "t=15s"}]}
    convo.add(m1, "SCREEN: play\nPLAN: p1\nACT: click 10 10", thought="t1", total_tokens=4000)
    convo.add(m2, "SCREEN: play\nPLAN: p2\nACT: click 20 20", thought="t2", total_tokens=8500)
    convo.maybe_trim("Brief")
    assert len(convo.messages) == 4
    assert convo.messages[0]["content"] == [{"type": "text", "text": "t=3s"}]
    assert len(convo.messages[2]["content"]) == 2
    assert convo.messages[1].get("reasoning_content") == "t1" and convo.messages[3].get("reasoning_content") == "t2"

    ag = Agent()
    coach_calls: list[dict[str, object]] = []
    advice_queue: list[CoachAdvice] = []

    class _VLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> None:
            return None

    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.ctl_min_elapsed_s = 7.0
    ag.coach_min_gap_s = 6.0
    ag.coach_interval_s = 15.0
    img = _scene_jpeg()
    kb_mouse_info = {"width": 256, "height": 256, "description": "Sliding puzzle", "controls": "Click tiles or use arrow keys"}
    mouse_only_info = {"width": 256, "height": 256, "description": "Turn puzzle", "controls": "Click tiles to swap. No keyboard."}

    # 1. Keyboard+mouse puzzle stays live even when Coach suggests MODE: turns
    advice_queue.append(
        CoachAdvice(
            screen_state="playing puzzle",
            score_text="0",
            learned="",
            plan="click tile",
            act_line="click 600 400",
            game_index=1,
            elapsed_s=7.2,
            scene_hash="h",
            mode_line="turns",
        )
    )
    a1 = ag.step(Observation(image=img, elapsed_s=7.2, info=kb_mouse_info, frames=[]), [])
    assert ag._turn_hold is False
    assert (a1.meta or {}).get("mode") != "turn_coach"

    # 2. Mouse-only MODE: turns pauses Actor, plays Coach ACT once, waits settle, then re-triggers Thinking Coach
    ag2 = Agent()
    ag2.vlm = _VLM()  # type: ignore[assignment]
    ag2.actor_wait_s = 0.0
    ag2.actor_moving_wait_s = 0.0
    ag2.ctl_min_elapsed_s = 7.0
    ag2.coach_min_gap_s = 6.0
    ag2.coach_interval_s = 15.0
    ag2.step(Observation(image=img, elapsed_s=7.2, info=mouse_only_info, frames=[]), [])
    advice_queue.append(
        CoachAdvice(
            screen_state="playing puzzle",
            score_text="1",
            learned="clicked red tile",
            plan="click blue",
            act_line="click 600 400",
            game_index=1,
            elapsed_s=8.0,
            scene_hash="h",
            mode_line="turns",
        )
    )
    a2 = ag2.step(Observation(image=img, elapsed_s=8.0, info=mouse_only_info, frames=[(7.8, img), (8.0, img)]), [])
    assert ag2._turn_hold is True
    assert (a2.meta or {}).get("mode") == "turn_coach" and a2.tool == "sequence"
    turn_until = ag2._turn_until
    assert turn_until is not None

    calls_before = len(coach_calls)
    a3 = ag2.step(Observation(image=img, elapsed_s=8.4, info=mouse_only_info, frames=[(8.2, img), (8.4, img)]), [])
    assert (a3.meta or {}).get("mode") == "turn_wait"
    assert len(coach_calls) == calls_before

    for k in range(3):
        a4 = ag2.step(
            Observation(
                image=img,
                elapsed_s=turn_until + 0.1 * k,
                info=mouse_only_info,
                frames=[(turn_until, img), (turn_until + 0.1 * k, img)],
            ),
            [],
        )
        assert (a4.meta or {}).get("mode") == "turn_wait"
    assert len(coach_calls) > calls_before and coach_calls[-1]["allow_think"] is True

    # 3. Switching back to MODE: live cleanly exits turn mode
    advice_queue.append(
        CoachAdvice(
            screen_state="playing live",
            score_text="5",
            learned="enemies moving",
            plan="shoot",
            act_line="hold ArrowRight 500",
            game_index=1,
            elapsed_s=turn_until + 0.5,
            scene_hash="h",
            mode_line="live",
        )
    )
    ag2.step(Observation(image=img, elapsed_s=turn_until + 0.5, info=mouse_only_info, frames=[]), [])
    assert ag2._turn_hold is False


def test_v51_trap_wasd_apostrophe_and_ctl_idle_exit() -> None:
    """Verify trap-key exclusion, WASD 'a' & apostrophe parsing, and 15-tick idle controller auto-exit."""
    import numpy as np
    from gga_agent.autopilot import Controller
    from gga_agent.perception import compute_visual_metrics
    from gga_agent.protocol_utils import extract_candidate_keys, extract_trap_keys

    c_puzzle = "Click a tile or use the arrow keys or W, A, S, D. Escape toggles help and Space resets."
    assert set(extract_trap_keys(c_puzzle)) == {"Escape", "Space"}
    cands = extract_candidate_keys(c_puzzle)
    assert all(k in cands for k in ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "w", "a", "s", "d"))
    assert "Space" not in cands and "Escape" not in cands

    c_kat = "Press any key to begin. The arrow keys change the hero's direction, Space drops a bomb and Enter teleports."
    kat_cands = extract_candidate_keys(c_kat)
    assert "s" not in kat_cands and "Space" in kat_cands and "Enter" in kat_cands

    ag = Agent()
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    img = _scene_jpeg()
    st, _, _ = ag.lifecycle.update(Observation(image=img, elapsed_s=0.2, info={"width": 256, "height": 256, "controls": c_puzzle}, frames=[]))
    assert "Space" in st.avoid_keys
    for _ in range(10):
        act = ag._opener_or_unstuck_action(st, Observation(image=img, elapsed_s=0.4, info={"width": 256, "height": 256, "controls": c_puzzle}, frames=[]), {})
        assert (act.params or {}).get("key") != "Space"

    # Idle controller returning "" stops itself at idle_ticks >= 15
    ag_ctl = Agent()
    st2, _, _ = ag_ctl.lifecycle.update(Observation(image=img, elapsed_s=0.2, info={"width": 256, "height": 256, "controls": "Arrows"}, frames=[]))
    ag_ctl._ctl_cur = np.zeros((64, 64, 3), dtype=np.uint8)
    ag_ctl._ctl_prev = np.ones((64, 64, 3), dtype=np.uint8) * 15
    ag_ctl._controller = Controller(fn=lambda s: "", src="def control(s): return ''", t0=0.2)
    for i in range(15):
        obs = Observation(image=img, elapsed_s=0.4 + 0.2 * i, info={"width": 256, "height": 256, "controls": "Arrows"}, frames=[], program_left_s=0.0)
        vis, _ = compute_visual_metrics(img, [], None, None)
        ag_ctl._step_controller(st2, obs, vis, {})
    assert ag_ctl._controller.on is False and ag_ctl._controller.stopped == "idle"


def test_v52_intro_wait_gates_tracker_and_triggers_post_intro_coach() -> None:
    """Declared pre-play intro delays sprite tracking and CODE unlock until intro + 1.5s."""
    coach_calls: list[dict[str, object]] = []
    advice_queue: list[CoachAdvice] = []

    class _VLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> None:
            return None

    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.ctl_min_elapsed_s = 7.0
    ag.coach_min_gap_s = 6.0
    ag.coach_interval_s = 15.0
    img = _scene_jpeg()
    intro_info = {
        "width": 256,
        "height": 256,
        "description": "8s intro cinematic then explore planet.",
        "controls": "Use arrows",
    }

    # During intro (t=4.0 and t=7.2 < 8.0), sprite tracker & CODE unlock stay gated
    ag.step(Observation(image=img, elapsed_s=4.0, info=intro_info, frames=[]), [])
    assert ag.lifecycle.state is not None and ag.lifecycle.state.intro_wait_s == 8.0
    assert ag._ctl_unlock_s(ag.lifecycle.state) == 9.5
    assert ag._ctl_cur is None
    assert len(coach_calls) == 1
    assert coach_calls[-1]["allow_code"] is False
    assert coach_calls[-1]["allow_think"] is False

    advice_queue.append(
        CoachAdvice(
            screen_state="intro",
            score_text="0",
            learned="intro playing",
            plan="wait",
            act_line="tap ArrowRight 1",
            code_text="def control(s):\n    return 'tap ArrowRight 1'",
            game_index=1,
            elapsed_s=7.2,
            scene_hash="h",
        )
    )
    ag.step(Observation(image=img, elapsed_s=7.2, info=intro_info, frames=[]), [])
    assert ag._controller is None
    assert ag._ctl_cur is None
    # Note: ctl_alert launched Coach at 7.2, still with allow_code=False because 7.2 < 9.5
    assert coach_calls[-1]["allow_code"] is False

    # After intro ends (t=8.5 >= 8.0), sprite tracker begins sampling, still waiting for 9.5s unlock
    ag.step(Observation(image=img, elapsed_s=8.5, info=intro_info, frames=[]), [])
    assert ag._ctl_cur is not None

    # Once t >= intro_wait_s + 1.5 (= 9.5) and since_last >= 2.5 (10.0 - 7.2 = 2.8), post-intro Coach triggers
    ag.step(Observation(image=img, elapsed_s=10.0, info=intro_info, frames=[]), [])
    assert ag._post_intro_coached is True
    assert coach_calls[-1]["allow_code"] is True
    assert coach_calls[-1]["allow_think"] is True

    # Games with no declared intro retain default 7.0s ctl_min_elapsed_s
    ag.step(Observation(image=img, elapsed_s=0.5, info={"width": 256, "height": 256, "controls": "Arrows"}, frames=[]), [])
    assert ag.lifecycle.state.intro_wait_s == 0.0
    assert ag._ctl_unlock_s(ag.lifecycle.state) == 7.0


def test_v54_guards_keep_menu_gate_turns_and_convo_budget() -> None:
    """Verify crashed controller keep guard, CTL_STILL=6, CoachConvo(8k,2), and directional turn gate."""
    from gga_agent.autopilot import CTL_STILL, Controller
    from gga_agent.vlm_client import ActorDecision

    assert CTL_STILL == 6
    assert CoachConvo().trim_tokens == 8000 and CoachConvo().keep_pairs == 2

    advice_queue: list[CoachAdvice] = []
    actor_queue: list[ActorDecision] = []

    class _VLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            return actor_queue.pop(0) if actor_queue else None

    img = _scene_jpeg()
    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.ctl_min_elapsed_s = 0.0
    ag.coach_min_gap_s = 999.0

    # 1. Controller stopped by still frames cannot be resurrected by CODE: keep
    hot_info = {"width": 256, "height": 256, "description": "Strategy builder", "controls": "Click tiles to build; press 1, 2, Space."}
    ag.step(Observation(image=img, elapsed_s=0.2, info=hot_info, frames=[]), [])
    ag._controller = Controller(fn=lambda s: "hold ArrowRight", src="def control(s): return 'hold ArrowRight'", t0=0.4)
    for k in range(CTL_STILL + 3):
        ag.step(Observation(image=img, elapsed_s=0.6 + 0.2 * k, info=hot_info, frames=[]), [])
    assert ag._controller is not None and not ag._controller.on and "still" in ag._controller.stopped

    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="died",
            plan="resume",
            act_line="",
            game_index=1,
            elapsed_s=2.5,
            scene_hash="h",
            code_text="keep",
        )
    )
    ag.step(Observation(image=img, elapsed_s=2.6, info=hot_info, frames=[]), [])
    assert ag._controller is not None and not ag._controller.on
    assert ag.lifecycle.state is not None and "cannot resume" in ag.lifecycle.state.ctl_note

    # 2. Directional-only MODE: turns gate allows mouse+hotkey turns but blocks WASD/Arrow sliding games
    ag._controller = None
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="2",
            learned="hotkey strategy",
            plan="click tile",
            act_line="click 400 400",
            game_index=1,
            elapsed_s=3.0,
            scene_hash="h",
            mode_line="turns",
        )
    )
    a_turn = ag.step(Observation(image=img, elapsed_s=3.0, info=hot_info, frames=[]), [])
    assert ag._turn_hold is True and (a_turn.meta or {}).get("mode") == "turn_coach"

    # 3. Menu screen CoachAdvice refuses to install controller CODE
    advice_queue.append(
        CoachAdvice(
            screen_state="main menu",
            score_text="0",
            learned="menu",
            plan="click start",
            act_line="click 500 500",
            game_index=1,
            elapsed_s=3.2,
            scene_hash="h",
            code_text="def control(s):\n    return 'tap Space'",
        )
    )
    ag.step(Observation(image=img, elapsed_s=3.2, info=hot_info, frames=[]), [])
    assert ag._controller is None and "menu screen" in ag.lifecycle.state.ctl_note

    ag_wasd = Agent()
    ag_wasd.vlm = _VLM()  # type: ignore[assignment]
    ag_wasd.actor_wait_s = 0.0
    ag_wasd.actor_moving_wait_s = 0.0
    ag_wasd.coach_min_gap_s = 999.0
    wasd_info = {"width": 256, "height": 256, "description": "15-puzzle", "controls": "Click a tile or use W, A, S, D."}
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="1",
            learned="slide",
            plan="click",
            act_line="click 400 400",
            game_index=1,
            elapsed_s=3.2,
            scene_hash="h",
            mode_line="turns",
        )
    )
    ag_wasd.step(Observation(image=img, elapsed_s=3.2, info=wasd_info, frames=[]), [])
    assert ag_wasd._turn_hold is False

    # 4. VLM Actor remains in control (no blind reflex hijack) on dead-here discrete actions below stagnant_repeat
    ag_click = Agent()
    ag_click.vlm = _VLM()  # type: ignore[assignment]
    ag_click.actor_wait_s = 0.0
    ag_click.actor_moving_wait_s = 0.0
    ag_click.coach_min_gap_s = 999.0
    mouse_info = {"width": 256, "height": 256, "description": "Click puzzle", "controls": "Use mouse clicks."}
    actor_queue.append(
        ActorDecision(
            action=Action("click", {"x": 115, "y": 115}, {}),
            summary="click 450 450",
            game_index=1,
            elapsed_s=5.0,
            created_wall_t=time.monotonic(),
            latency_s=0.1,
        )
    )
    act_vlm = ag_click.step(Observation(image=img, elapsed_s=5.0, info=mouse_info, frames=[]), [])
    assert (act_vlm.meta or {}).get("mode") == "vlm_actor"


def test_v55_fast_warmup_explicit_dir_grid_and_oscillation_unstuck() -> None:
    """Verify non-thinking warmup, explicit 4-way grid gate on MODE: turns, and live 2-action oscillation break."""
    from gga_agent.vlm_client import ActorDecision

    coach_calls: list[dict[str, object]] = []
    actor_calls: list[dict[str, object]] = []
    advice_queue: list[CoachAdvice] = []
    actor_queue: list[ActorDecision] = []

    class _VLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            actor_calls.append(dict(kwargs))
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            return actor_queue.pop(0) if actor_queue else None

    img = _scene_jpeg()

    # 1. Warmup Coach stays allow_think=False at t=3.5 even if noop_streak=7 (<12)
    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.ctl_min_elapsed_s = 7.0
    pan_info = {"width": 256, "height": 256, "description": "Strategy map", "controls": "Click map tiles; Left/Right arrows pan camera."}
    st, _, _ = ag.lifecycle.update(Observation(image=img, elapsed_s=0.2, info=pan_info, frames=[]))
    st.noop_streak = 7
    ag.step(Observation(image=img, elapsed_s=3.5, info=pan_info, frames=[]), [])
    assert coach_calls and coach_calls[-1]["allow_think"] is False

    # 2. Mouse + Left/Right pan keys allow MODE: turns (only explicit 4-way arrow/WASD grids block it)
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="0",
            learned="mouse build",
            plan="click",
            act_line="click 400 400",
            game_index=1,
            elapsed_s=4.0,
            scene_hash="h",
            mode_line="turns",
        )
    )
    a_turn = ag.step(Observation(image=img, elapsed_s=4.0, info=pan_info, frames=[]), [])
    assert ag._turn_hold is True and (a_turn.meta or {}).get("mode") == "turn_coach"

    # 3. Oscillation streak warns Actor at >=4 and breaks live stalemate at opening_escaped + noop>=10 + osc>=6
    ag2 = Agent()
    ag2.vlm = _VLM()  # type: ignore[assignment]
    ag2.actor_wait_s = 0.0
    ag2.actor_moving_wait_s = 0.0
    ag2.coach_min_gap_s = 999.0
    mouse_info = {"width": 256, "height": 256, "description": "Puzzle", "controls": "Click targets"}
    ag2.step(Observation(image=img, elapsed_s=0.2, info=mouse_info, frames=[]), [])
    st2 = ag2.lifecycle.state
    assert st2 is not None
    st2.opening_escaped = True
    st2.static_steps = 5
    st2.noop_streak = 4
    st2.action_history = ["vlm:click 490 600", "vlm:click 490 650"] * 2
    ag2._maybe_launch_actor(st2, Observation(image=img, elapsed_s=6.0, info=mouse_info, frames=[]), 0.1, "sk")
    assert actor_calls and actor_calls[-1]["repeat_count"] == 4
    assert "click 490 650" in str(actor_calls[-1]["last_dsl"])

    st2.noop_streak = 10
    st2.action_history = ["vlm:click 490 600", "vlm:click 490 650"] * 3
    act_osc = ag2.step(Observation(image=img, elapsed_s=8.0, info=mouse_info, frames=[(7.8, img), (8.0, img)]), [])
    assert (act_osc.meta or {}).get("mode") != "vlm_actor"
    assert st2.noop_streak == 0









def test_v56_wide_gap_coach_frames_reload_and_dual_track_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent as entry_agent
    from gga_agent.perception import make_diff_image_jpeg

    # 1. Verify make_diff_image_jpeg renders gridded CHANGES image at higher resolution.
    im_a = Image.new("RGB", (256, 256), (20, 20, 30))
    buf_a = io.BytesIO()
    im_a.save(buf_a, format="JPEG", quality=92)
    img_a = buf_a.getvalue()
    im_b = Image.new("RGB", (256, 256), (20, 20, 30))
    for px in range(100, 140):
        for py in range(100, 140):
            im_b.putpixel((px, py), (240, 60, 60))
    buf_b = io.BytesIO()
    im_b.save(buf_b, format="JPEG", quality=92)
    img_b = buf_b.getvalue()
    diff_jpg = make_diff_image_jpeg(img_a, img_b, draw_grid=True)
    assert diff_jpg is not None and len(diff_jpg) > 1000

    # 2. Verify wide-gap frame selection (~8s, ~3s, NOW), score/reflect propagation, and reload preservation.
    coach_calls: list[dict[str, object]] = []
    actor_calls: list[dict[str, object]] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float):
            return None

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0):
            return None

        def trigger_actor(self, **kw: object) -> bool:
            actor_calls.append(kw)
            return True

        def trigger_coach(self, **kw: object) -> bool:
            coach_calls.append(kw)
            return True

    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 0.0
    ag.coach_interval_s = 1.0
    info = {
        "width": 256,
        "height": 256,
        "title": "Demo Arena",
        "genre": "Action",
        "description": "Unseen action test",
        "controls": "Use WASD and Mouse",
    }
    for t_el in (0.2, 5.2, 8.6):
        ag.step(Observation(image=img_a, elapsed_s=t_el, info=info, frames=[]), [])
    st = ag.lifecycle.state
    assert st is not None
    assert st.title == "Demo Arena" and st.genre == "Action"
    ag.vlm.pop_coach_advice = lambda gi, el: CoachAdvice(  # type: ignore[method-assign]
        screen_state="game_over",
        score_text="420",
        learned="Dash dodges laser.",
        plan="Keep moving left.",
        act_line="tap Space 1",
        game_index=gi,
        elapsed_s=el,
        scene_hash="h",
        reflect_line="cause: cornered by boss; change: stay near center",
    )
    ag.step(Observation(image=img_b, elapsed_s=9.0, info=info, frames=[]), [])
    assert st.score_history and st.score_history[-1][1] == "420"
    assert st.reflections == ["cause: cornered by boss; change: stay near center"]
    ag.vlm.pop_coach_advice = lambda gi, el: None  # type: ignore[method-assign]
    ag._maybe_launch_coach(st, Observation(image=img_b, elapsed_s=10.5, info=info, frames=[]), ag._update_crop(st, img_b) or type("V", (), {"frame_hash": "x", "is_scene_change": False, "screen_key": "sk", "step_diff": 2.0})())  # type: ignore[arg-type]
    assert coach_calls
    last_cc = coach_calls[-1]
    assert last_cc["title"] == "Demo Arena" and last_cc["genre"] == "Action"
    assert last_cc["prev_age_s"] is not None and float(last_cc["prev_age_s"]) >= 2.0  # type: ignore[arg-type]
    assert last_cc["reflections"] == ["cause: cornered by boss; change: stay near center"]

    # Reload inside same game keeps LEARNED + reflections + score_history.
    ag.step(
        Observation(
            image=img_a,
            elapsed_s=11.0,
            info=info,
            frames=[],
            last_action={"dropped": [{"code": "reload"}]},
        ),
        [],
    )
    assert "Dash dodges laser." in st.coach_notes
    assert st.reflections == ["cause: cornered by boss; change: stay near center"]
    assert st.score_history and st.score_history[-1][1] == "420"

    # 3. Verify pure-generalist core clean of game names + DispatchAgent routing respects flag.
    from pathlib import Path

    core_dir = Path(__file__).resolve().parent.parent / "src" / "gga_agent"
    forbidden = ("asteroid_capitalist", "blarglike", "cavebots", "off_line")
    for py_file in core_dir.rglob("*.py"):
        txt = py_file.read_text()
        for tok in forbidden:
            assert tok not in txt, f"{tok} found in pure-generalist core {py_file}"

    monkeypatch.setenv("GGA_ENABLE_SAMPLE_SOLVERS", "1")
    wrapper = entry_agent.Agent(fallback=ag)
    off_obs = Observation(
        image=img_a,
        elapsed_s=0.1,
        info={"game_id": "off_line", "description": "Stay on the green line to preserve health", "width": 640, "height": 640},
        frames=[],
    )
    wrapper._select_solver(off_obs)
    assert wrapper.active_sample_game == "off_line"

    unseen_obs = Observation(
        image=img_a,
        elapsed_s=0.1,
        info={"game_id": "totally_unseen", "description": "Brand new unseen game", "width": 640, "height": 640},
        frames=[],
    )
    assert wrapper._select_solver(unseen_obs) is ag
    assert wrapper.active_sample_game is None

    monkeypatch.setenv("GGA_ENABLE_SAMPLE_SOLVERS", "0")
    assert wrapper._select_solver(off_obs) is ag


def test_v57_protocol_scroll_wait_and_24_game_holdout_list() -> None:
    from pathlib import Path
    from gga_agent.protocol_utils import controls_intro_wait_s, controls_mention_mouse

    assert controls_mention_mouse("W, A, S, D move; K attacks.", "Stay off lines that scroll left.") is False
    assert controls_mention_mouse("Use scroll wheel to zoom.", "") is True
    assert controls_intro_wait_s("On title screen wait one second, then press Space.") == 1.0

    runner_src = (Path(__file__).resolve().parent.parent / "kaggle" / "submission_runner.py").read_text()
    for gid in ("cat_out", "backspace_figadore", "gauntlet_13c", "stay_off_the_line", "super_section"):
        assert gid in runner_src


def test_v58_a387_pixel_verified_stall_guard_and_live_turn_exit() -> None:
    import pytest

    coach_calls: list[dict[str, object]] = []
    actor_calls: list[dict[str, object]] = []
    advice_queue: list[CoachAdvice] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            return None

        def trigger_coach(self, **kw: object) -> bool:
            coach_calls.append(dict(kw))
            return True

        def trigger_actor(self, **kw: object) -> bool:
            actor_calls.append(dict(kw))
            return True

    img_a = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    img_drift = _scene_jpeg(bg=(45, 50, 55), player_xy=(128, 128))
    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 0.0
    ag.ctl_min_elapsed_s = 7.0
    info = {"width": 256, "height": 256, "description": "Arcade test", "controls": "Click to act."}

    # 1. Coach at t=3.2 snapshots request frame.
    ag.step(Observation(image=img_a, elapsed_s=0.2, info=info, frames=[]), [])
    ag.step(Observation(image=img_a, elapsed_s=3.2, info=info, frames=[]), [])
    assert coach_calls
    assert ag._coach_req_snap is not None and ag._coach_req_snap[0] == pytest.approx(3.2)

    # 2. Pixel-verified stall guard accepts exact match, then one-use prevents replay.
    st = ag.lifecycle.state
    assert st is not None
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="click target",
            plan="click",
            act_line="click 500 500",
            game_index=1,
            elapsed_s=5.0,
            scene_hash="h",
            mode_line="live",
        )
    )
    st.noop_streak = 4
    n_actor_before = len(actor_calls)
    a_ok = ag.step(Observation(image=img_a, elapsed_s=5.2, info=info, frames=[]), [])
    assert (a_ok.meta or {}).get("mode") == "coach_act"
    assert len(actor_calls) == n_actor_before  # guarded stall recovery runs BEFORE calling Actor
    assert ag._pending_coach_act is None  # one-use consumed

    # 3. Rejects advice when screen drifted >= 2.1 (even < scene_thresh 18) OR request age > 12s.
    ag._coach_req_snap = (6.0, st.crop_box, st.last_frame_vec.copy())
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="x",
            plan="y",
            act_line="click 300 300",
            game_index=1,
            elapsed_s=8.0,
            scene_hash="h",
            mode_line="live",
        )
    )
    a_drift = ag.step(Observation(image=img_drift, elapsed_s=8.2, info=info, frames=[]), [])
    assert (a_drift.meta or {}).get("mode") != "coach_act"

    ag._coach_req_snap = (1.0, st.crop_box, st.last_frame_vec.copy())
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="x",
            plan="y",
            act_line="click 300 300",
            game_index=1,
            elapsed_s=15.0,
            scene_hash="h",
            mode_line="live",
        )
    )
    a_old = ag.step(Observation(image=img_drift, elapsed_s=15.2, info=info, frames=[]), [])
    assert (a_old.meta or {}).get("mode") != "coach_act"

    # 4. Transient animation past turn_until+0.8 keeps MODE: turns; 4 consecutive live frames past +1.8 exit turns.
    advice_queue.append(
        CoachAdvice(
            screen_state="play",
            score_text="0",
            learned="x",
            plan="y",
            act_line="click 400 400",
            game_index=1,
            elapsed_s=16.0,
            scene_hash="h",
            mode_line="turns",
        )
    )
    a_t = ag.step(Observation(image=img_drift, elapsed_s=16.0, info=info, frames=[]), [])
    assert ag._turn_hold is True and (a_t.meta or {}).get("mode") == "turn_coach"
    assert ag._turn_until is not None
    # Single animation frame right after turn_until+0.8s must NOT abort genuine turn resolution.
    a_anim = ag.step(Observation(image=img_a, elapsed_s=float(ag._turn_until) + 0.8, info=info, frames=[]), [])
    assert ag._turn_hold is True and (a_anim.meta or {}).get("mode") == "turn_wait"
    # 4 consecutive high-diff live frames past turn_until + 1.8s auto-exit stale MODE: turns.
    t_live = float(ag._turn_until) + 1.9
    for idx in range(4):
        frame_img = img_drift if idx % 2 == 0 else img_a
        a_live = ag.step(Observation(image=frame_img, elapsed_s=t_live + idx * 0.2, info=info, frames=[]), [])
    assert ag._turn_hold is False and (a_live.meta or {}).get("mode") != "turn_wait"


def test_v59_cooldown_noop_clear_and_controls_parsing() -> None:
    from gga_agent.agent import Agent
    from gga_agent.lifecycle import GameState
    from gga_agent.protocol_utils import extract_candidate_keys

    # 1. Phrasal particles & spatial words don't create bogus keys, and clause-initial 'A <verb>' keeps 'a'.
    rot_keys = extract_candidate_keys("Press Space. A turns clockwise and D counter-clockwise.")
    assert "a" in rot_keys and "d" in rot_keys and "Space" in rot_keys
    flight_keys = extract_candidate_keys("A or X speeds up and Z slows down. Left and right arrows rotate.")
    assert "a" in flight_keys and "x" in flight_keys and "z" in flight_keys
    assert "ArrowUp" not in flight_keys and "ArrowDown" not in flight_keys
    toggle_keys = extract_candidate_keys("Click or tap to switch space.", "Switch between two spaces to dodge.")
    assert "Space" not in toggle_keys
    prose_keys = extract_candidate_keys("A bridge crosses the gap; click to extend a plank.")
    assert "a" not in prose_keys

    # 2. Startup cooldown NOOPs recorded <2.2s are cleared once at >=2.2s when still on opening screen.
    st = GameState(
        game_index=1,
        description="Action",
        controls="Press Enter to start.",
        width=256,
        height=256,
        candidate_keys=["Enter"],
        uses_mouse=False,
    )
    st.record_action("vlm:tap Enter", "title_sk")
    st.record_effect(0.4, 0.0, False, screen_key="title_sk")
    st.record_action("vlm:tap Space", "title_sk")
    st.record_effect(0.6, 0.0, False, screen_key="title_sk")
    assert "tap Enter" in st.screen_noops.get("title_sk", [])
    st.record_action("vlm:tap Enter", "title_sk")
    st.record_effect(2.3, 0.0, False, screen_key="title_sk")
    # Prior <2.2s Enter ban was cleared at 2.3s (only latest tap Space from t=0.6s shifted in at t=2.3s).
    assert "tap Enter" not in st.screen_noops.get("title_sk", [])

    # 3. Pre-Actor _take_verified_coach_act intercepts static repeats but NOT live moving steering repeats.
    actor_calls: list[dict[str, object]] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float):
            return None

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0):
            return None

        def trigger_actor(self, **kw: object) -> bool:
            actor_calls.append(dict(kw))
            return True

        def trigger_coach(self, **kw: object) -> bool:
            return True

    img_a = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    img_b = _scene_jpeg(bg=(20, 25, 30), player_xy=(160, 128))
    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    info = {"width": 256, "height": 256, "description": "Steer", "controls": "Move cursor"}
    ag.step(Observation(image=img_a, elapsed_s=0.2, info=info, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None
    gst.opening_escaped = True
    gst.action_history = ["vlm:move 600 400"] * 5
    gst.noop_streak = 0
    ag._pending_coach_act = (Action("wait", {"duration_ms": 200}, {"mode": "coach_act"}), "wait 200", 1.0, gst.crop_box, None, False)
    n_before = len(actor_calls)
    ag.step(Observation(image=img_b, elapsed_s=1.4, info=info, frames=[]), [])
    assert len(actor_calls) == n_before + 1  # moving repeat went to Actor, not pre-Actor stall guard

    # Now static screen (img_b again) with rep_count=5 -> intercepted BEFORE calling Actor.
    gst.action_history = ["vlm:move 600 400"] * 5
    ag._pending_coach_act = (Action("wait", {"duration_ms": 200}, {"mode": "coach_act"}), "wait 200", 1.4, gst.crop_box, None, False)
    n_static_before = len(actor_calls)
    st_act = ag.step(Observation(image=img_b, elapsed_s=1.6, info=info, frames=[]), [])
    assert len(actor_calls) == n_static_before
    assert (st_act.meta or {}).get("mode") == "coach_act"


def test_v60_trace_stderr_env_gate(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from gga_agent.agent import Agent

    img = _scene_jpeg(bg=(15, 20, 25), player_xy=(128, 128))
    info = {"width": 256, "height": 256, "title": "Trace Demo", "description": "Demo", "controls": "Space"}

    monkeypatch.delenv("GGA_TRACE_STDERR", raising=False)
    ag_quiet = Agent()
    ag_quiet.step(Observation(image=img, elapsed_s=0.1, info=info, frames=[]), [])
    assert capsys.readouterr().err == ""

    monkeypatch.setenv("GGA_TRACE_STDERR", "1")
    ag_trace = Agent()
    ag_trace.step(Observation(image=img, elapsed_s=0.1, info=info, frames=[]), [])
    err_txt = capsys.readouterr().err
    assert "[TRACE init]" in err_txt and "[TRACE t=0.1s] STEP" in err_txt


def test_v61_live_effects_unstuck_stale_actor_and_opposing_trim() -> None:
    from gga_agent.agent import Agent
    from gga_agent.lifecycle import GameState
    from gga_agent.vlm_client import ActorDecision, parse_actor_reply

    # 1. parse_actor_reply strips self-canceling opposing second clause in Actor output.
    parsed = parse_actor_reply("hold d 600; hold a 600", 800, 600)
    assert parsed is not None
    act_clean, summary = parsed
    assert "a" not in (act_clean.params["steps"][0].get("keys") or [])
    assert summary == "hold d 600"

    # 2. Live record_effect tracks working vs dead inputs + untried keys without wiping across moves.
    st = GameState(
        game_index=1,
        description="Action",
        controls="WASD move, E pickup, Q dash",
        width=256,
        height=256,
        candidate_keys=["w", "a", "s", "d", "e", "q"],
        uses_mouse=False,
        opening_escaped=True,
    )
    for idx in range(4):
        st.record_action("vlm:hold w 800", "sk")
        st.record_effect(3.0 + idx * 0.4, 0.3, False, screen_key="sk")
    st.record_effect(4.8, 0.3, False, screen_key="sk")
    assert st.dead_inputs() == []
    st.record_action("vlm:hold d 600", "sk")
    st.record_effect(5.0, 0.3, False, screen_key="sk")
    st.record_effect(5.2, 3.8, False, screen_key="sk")
    assert "d" in st.responsive_keys()
    assert any(d.startswith("w(") for d in st.dead_inputs())
    assert "q" in st.untried_keys() and "w" not in st.untried_keys()
    assert "dead=w(" in st.effect_summary()

    # 3. Dead-click static screen triggers hover/drag exploration even with rep_count==1,
    #    and stale pre-scene Actor replies are discarded cleanly.
    img_a = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    queued_decs: list[ActorDecision] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float):
            return None

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0):
            return queued_decs.pop(0) if queued_decs else None

        def trigger_actor(self, **kw: object) -> bool:
            return True

        def trigger_coach(self, **kw: object) -> bool:
            return True

    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    mouse_info = {"width": 256, "height": 256, "description": "Dodge", "controls": "Click/move"}
    ag.step(Observation(image=img_a, elapsed_s=0.2, info=mouse_info, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None
    gst.opening_escaped = True
    gst.score_history = [(2.0, "0"), (5.0, "-200")]
    assert "SCORE DROPPING (0 -> -200)" in ag._score_dropping_alert(gst)

    for k in range(6):
        gst.record_action(f"vlm:click {400 + k * 20} 500", "sk2")
        gst.record_effect(3.0 + k * 0.2, 0.2, False, screen_key="sk2")
    gst.record_effect(4.2, 0.2, False, screen_key="sk2")
    gst.static_steps = 11
    gst.noop_streak = 11
    gst.turn = 8  # next step makes turn=9 (turn % 3 == 0)
    act_sweep = ag.step(Observation(image=img_a, elapsed_s=6.0, info=mouse_info, frames=[]), [])
    assert (act_sweep.meta or {}).get("mode") in ("reflex_move", "reflex_drag", "reflex_key")

    # Stale dec (elapsed_s <= _min_actor_frame_s after opener/scene change) is dropped cleanly.
    ag._min_actor_frame_s = 7.0
    stale_dec = ActorDecision(
        action=Action("press_key", {"key": "Space"}, {}),
        summary="tap Space 1",
        game_index=1,
        elapsed_s=6.8,
        created_wall_t=time.monotonic(),
        latency_s=0.2,
    )
    fresh_dec = ActorDecision(
        action=Action("press_key", {"key": "ArrowRight"}, {}),
        summary="tap ArrowRight 1",
        game_index=1,
        elapsed_s=7.2,
        created_wall_t=time.monotonic(),
        latency_s=0.2,
    )
    queued_decs.extend([stale_dec, fresh_dec])
    assert ag._pop_fresh_actor(gst) is None
    got_fresh = ag._pop_fresh_actor(gst)
    assert got_fresh is not None and got_fresh.summary == "tap ArrowRight 1"


def test_v62_no_hijack_controller_keyed_and_playing_escape() -> None:
    from gga_agent.agent import Agent
    from gga_agent.autopilot import Controller
    from gga_agent.lifecycle import GameState
    from gga_agent.vlm_client import ActorDecision, CoachAdvice

    # 1. Low-diff game with no >=2.0% working peer never marks active controls DEAD.
    low_st = GameState(
        game_index=1,
        description="Dark minimalist shooter",
        controls="Click to shoot",
        width=256,
        height=256,
        candidate_keys=[],
        uses_mouse=True,
        opening_escaped=True,
    )
    for idx in range(5):
        low_st.record_action(f"vlm:click {300 + idx * 10} 300", "sk")
        low_st.record_effect(2.0 + idx * 0.3, 0.5, False, screen_key="sk")
    low_st.record_effect(3.8, 0.5, False, screen_key="sk")
    assert low_st.dead_inputs() == []

    # 2. Coach screen_state="playing" unlocks opening_escaped, and keyed game is NOT hijacked at noop=11.
    img_a = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    advice_q: list[CoachAdvice] = []
    actor_q: list[ActorDecision] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float):
            return advice_q.pop(0) if advice_q else None

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0):
            return actor_q.pop(0) if actor_q else None

        def trigger_actor(self, **kw: object) -> bool:
            return True

        def trigger_coach(self, **kw: object) -> bool:
            return True

    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    keyed_info = {"width": 256, "height": 256, "description": "Steer lane", "controls": "ArrowUp/ArrowDown steer"}
    ag.step(Observation(image=img_a, elapsed_s=0.2, info=keyed_info, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None
    assert gst.opening_escaped is False

    advice_q.append(
        CoachAdvice(
            screen_state="playing",
            score_text="1",
            learned="moving",
            plan="steer",
            act_line="tap ArrowUp 1",
            game_index=1,
            elapsed_s=4.0,
            scene_hash="h",
            mode_line="live",
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=4.2, info=keyed_info, frames=[]), [])
    assert gst.opening_escaped is True

    gst.static_steps = 11
    gst.noop_streak = 11
    gst.turn = 8  # turn becomes 9 (% 3 == 0)
    actor_q.append(
        ActorDecision(
            action=Action("press_key", {"key": "ArrowUp"}, {}),
            summary="tap ArrowUp 1",
            game_index=1,
            elapsed_s=5.8,
            created_wall_t=time.monotonic(),
            latency_s=0.2,
        )
    )
    act_keyed = ag.step(Observation(image=img_a, elapsed_s=6.0, info=keyed_info, frames=[]), [])
    assert (act_keyed.meta or {}).get("mode") == "vlm_actor"

    # 3. Running AutoPILOT controller is NEVER preempted by Section 1 opener/reflex unstuck.
    gst.opening_escaped = False
    gst.static_steps = 15
    gst.noop_streak = 15
    gst.turn = 13  # turn becomes 14 (% 2 == 0)
    ag._controller = Controller(fn=lambda s: "hold ArrowRight", src="def control(s): return 'hold ArrowRight'", t0=6.0)
    act_ctl = ag.step(Observation(image=img_a, elapsed_s=6.2, info=keyed_info, frames=[]), [])
    assert not str((act_ctl.meta or {}).get("mode", "")).startswith(("opener", "reflex"))
    assert "ArrowRight" in str(act_ctl.params)


def test_v63_gameover_regex_pause_trap_and_early_probe() -> None:
    from gga_agent.agent import _MENU_SCREEN_RE, Agent
    from gga_agent.lifecycle import GameState
    from gga_agent.vlm_client import ActorDecision, CoachAdvice

    assert _MENU_SCREEN_RE.search("game_over") is not None
    assert _MENU_SCREEN_RE.search("pause_menu") is not None

    # 1. Early (<2.2s) step_diff >= 1.5 records into probe_stats so real inputs aren't masked.
    st_early = GameState(
        game_index=1,
        description="Switch",
        controls="Click",
        width=256,
        height=256,
        candidate_keys=[],
        uses_mouse=True,
        opening_escaped=False,
    )
    st_early.record_action("vlm:click 500 500", "sk")
    st_early.record_effect(0.6, 0.9, False, screen_key="sk")
    st_early.record_action("vlm:click 500 500", "sk")
    st_early.record_effect(1.0, 2.6, False, screen_key="sk")
    assert st_early.probe_stats["click"].max_diff == 2.6
    assert st_early.dead_inputs() == []

    img_a = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    advice_q: list[CoachAdvice] = []
    actor_q: list[ActorDecision] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float):
            return advice_q.pop(0) if advice_q else None

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0):
            return actor_q.pop(0) if actor_q else None

        def trigger_actor(self, **kw: object) -> bool:
            return True

        def trigger_coach(self, **kw: object) -> bool:
            return True

    # 2. Coach scr="game_over" with mode="turns" must NOT engage _turn_hold.
    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    info_m = {"width": 256, "height": 256, "description": "Bridge", "controls": "Click to act."}
    ag.step(Observation(image=img_a, elapsed_s=0.2, info=info_m, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None
    gst.opening_escaped = True
    advice_q.append(
        CoachAdvice(
            screen_state="game_over",
            score_text="1",
            learned="lost",
            plan="restart",
            act_line="click 500 488",
            game_index=1,
            elapsed_s=5.0,
            scene_hash="h",
            mode_line="turns",
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=5.2, info=info_m, frames=[]), [])
    assert ag._turn_hold is False

    # 3. Pause-trap detection on paused screen swaps subsequent cached Space into non-pause key.
    ag2 = Agent()
    ag2.vlm = _VLM()  # type: ignore[assignment]
    ag2.actor_wait_s = 0.0
    ag2.actor_moving_wait_s = 0.0
    ag2.coach_min_gap_s = 999.0
    tube_info = {"width": 256, "height": 256, "description": "Tube", "controls": "Press Space to start, A/D turn."}
    ag2.step(Observation(image=img_a, elapsed_s=0.2, info=tube_info, frames=[]), [])
    gst2 = ag2.lifecycle.state
    assert gst2 is not None
    gst2.opening_escaped = True
    actor_q.append(
        ActorDecision(
            action=Action("press_key", {"key": "Space"}, {}),
            summary="tap Space 1",
            game_index=1,
            elapsed_s=10.0,
            created_wall_t=time.monotonic(),
            latency_s=0.1,
        )
    )
    ag2.step(Observation(image=img_a, elapsed_s=10.2, info=tube_info, frames=[]), [])
    advice_q.append(
        CoachAdvice(
            screen_state="paused",
            score_text="0",
            learned="paused overlay",
            plan="unpause",
            act_line="tap d 1",
            game_index=1,
            elapsed_s=10.4,
            scene_hash="h",
            mode_line="live",
        )
    )
    ag2.step(Observation(image=img_a, elapsed_s=10.4, info=tube_info, frames=[]), [])
    assert "Space" in gst2.pause_keys and "Space" in gst2.avoid_keys

    # Clear coach_notes back to playing so active-play pause guard intercepts stale tap Space 1.
    gst2.coach_notes = "[playing | score=0] LEARNED: a/d turn | PLAN: turn"
    actor_q.append(
        ActorDecision(
            action=Action("press_key", {"key": "Space"}, {}),
            summary="tap Space 1",
            game_index=1,
            elapsed_s=10.5,
            created_wall_t=time.monotonic(),
            latency_s=0.1,
        )
    )
    act_guarded = ag2.step(Observation(image=img_a, elapsed_s=10.6, info=tube_info, frames=[]), [])
    assert (act_guarded.meta or {}).get("mode") == "pause_guard"
    assert "Space" not in str(act_guarded.params)

    # 4. Already-escaped game with vlm_ready=True does NOT drain probe_queue mid-play.
    gst2.probe_queue = ["Backspace"]
    act_no_probe = ag2.step(Observation(image=img_a, elapsed_s=10.8, info=tube_info, frames=[]), [])
    assert (act_no_probe.meta or {}).get("mode") != "probe"
    assert gst2.probe_queue == ["Backspace"]


def test_v64_pause_overlay_scrub_and_zero_score_playing_gate() -> None:
    from gga_agent.agent import Agent
    from gga_agent.vlm_client import ActorDecision, CoachAdvice

    img_a = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    img_b = _scene_jpeg(bg=(80, 90, 100), player_xy=(40, 40))
    advice_q: list[CoachAdvice] = []
    actor_q: list[ActorDecision] = []

    class _VLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float):
            return advice_q.pop(0) if advice_q else None

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0):
            return actor_q.pop(0) if actor_q else None

        def trigger_actor(self, **kw: object) -> bool:
            return True

        def trigger_coach(self, **kw: object) -> bool:
            return True

    ag = Agent()
    ag.vlm = _VLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    info = {"width": 256, "height": 256, "description": "Tube", "controls": "Press Space to start, A/D turn."}
    ag.step(Observation(image=img_a, elapsed_s=0.2, info=info, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None

    # 1. Static zero-score "playing" backdrop (static_steps >= 4) does NOT mark a start menu as escaped.
    gst.static_steps = 6
    advice_q.append(
        CoachAdvice(
            screen_state="playing — hero on backdrop",
            score_text="POINTS: 0",
            learned="click start",
            plan="click",
            act_line="click 500 500",
            game_index=1,
            elapsed_s=5.0,
            scene_hash="h0",
            mode_line="live",
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=5.2, info=info, frames=[]), [])
    assert gst.opening_escaped is False

    # Dynamic low-static playing (static_steps < 4) OR positive score unlocks opening_escaped.
    advice_q.append(
        CoachAdvice(
            screen_state="playing",
            score_text="0",
            learned="moving",
            plan="click",
            act_line="click 500 500",
            game_index=1,
            elapsed_s=5.6,
            scene_hash="h0b",
            mode_line="live",
        )
    )
    gst.static_steps = 2
    ag.step(Observation(image=img_a, elapsed_s=5.8, info=info, frames=[]), [])
    assert gst.opening_escaped is True
    gst.opening_escaped = False

    # Positive score also unlocks opening_escaped even on high static_steps.
    gst.static_steps = 8
    advice_q.append(
        CoachAdvice(
            screen_state="playing",
            score_text="12",
            learned="moving",
            plan="steer",
            act_line="tap d 1",
            game_index=1,
            elapsed_s=6.0,
            scene_hash="h1",
            mode_line="live",
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=6.2, info=info, frames=[]), [])
    assert gst.opening_escaped is True

    # 2. Paused overlay allows one unpause Space on static pause screen, then blocks repeats
    #    (even if a directional key ran after Space), scrubs [paused], and picks directional keys first.
    info_x = {"width": 256, "height": 256, "description": "Tube", "controls": "Press Space to start, A/D turn, X shield."}
    gst.candidate_keys = ["Space", "Backspace", "a", "d", "x"]
    actor_q.append(
        ActorDecision(
            action=Action("press_key", {"key": "Space"}, {}),
            summary="tap Space 1",
            game_index=1,
            elapsed_s=7.0,
            created_wall_t=time.monotonic(),
            latency_s=0.1,
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=7.1, info=info_x, frames=[]), [])
    actor_q.append(
        ActorDecision(
            action=Action("press_key", {"key": "a"}, {}),
            summary="hold a 300",
            game_index=1,
            elapsed_s=7.15,
            created_wall_t=time.monotonic(),
            latency_s=0.1,
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=7.2, info=info_x, frames=[]), [])
    gst.static_steps = 3
    advice_q.append(
        CoachAdvice(
            screen_state="paused — PAUSE text visible",
            score_text="12",
            learned="paused",
            plan="unpause",
            act_line="wait 200",
            game_index=1,
            elapsed_s=7.4,
            scene_hash="h2",
            mode_line="live",
        )
    )
    ag.step(Observation(image=img_a, elapsed_s=7.4, info=info_x, frames=[]), [])
    assert ag._paused_overlay is True and "Space" in gst.pause_keys

    # First Space on static pause screen is allowed once to unpause.
    actor_q.append(
        ActorDecision(
            action=Action("press_key", {"key": "Space"}, {}),
            summary="tap Space 1",
            game_index=1,
            elapsed_s=7.6,
            created_wall_t=time.monotonic(),
            latency_s=0.1,
        )
    )
    act1 = ag.step(Observation(image=img_a, elapsed_s=7.8, info=info_x, frames=[]), [])
    assert (act1.meta or {}).get("mode") == "vlm_actor"

    # Immediate repeat Space (<3s) is intercepted and rotates directional keys (a/d, never x).
    for step_t in (8.0, 8.2, 8.3):
        actor_q.append(
            ActorDecision(
                action=Action("press_key", {"key": "Space"}, {}),
                summary="tap Space 1",
                game_index=1,
                elapsed_s=step_t - 0.05,
                created_wall_t=time.monotonic(),
                latency_s=0.1,
            )
        )
        act2 = ag.step(Observation(image=img_a, elapsed_s=step_t, info=info_x, frames=[]), [])
        assert (act2.meta or {}).get("mode") == "pause_guard"
        assert act2.params["steps"][0]["keys"] in (["a"], ["d"])

    # Visual transition >= 2.5 clears _paused_overlay and scrubs stale [paused] header.
    ag.step(Observation(image=img_b, elapsed_s=8.4, info=info_x, frames=[]), [])
    assert ag._paused_overlay is False
    assert gst.coach_notes.startswith("[resumed]")


def test_v66_kv_prefix_pending_code_keep_running_and_untried_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v66 KV trim/think preservation, deferred non-intro CODE install, keep-when-running, and stalled untried probe."""
    from gga_agent.lifecycle import ProbeRecord

    # 1. VLMManager env-driven 24k trim budget & keep-prefix thinking continuity
    monkeypatch.setenv("GGA_VLM_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("GGA_COACH_THINK_TOKENS", "700")
    monkeypatch.setenv("GGA_COACH_MAX_TOKENS", "500")
    monkeypatch.setenv("GGA_COACH_TRIM_TOKENS", "24000")
    monkeypatch.setenv("GGA_COACH_KEEP_PREFIX_THINK", "1")
    monkeypatch.setenv("GGA_COACH_STATEFUL", "1")
    mgr = VLMManager()
    assert mgr._coach_convo.trim_tokens == 24000
    seen_payloads: list[dict[str, object]] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, object]:
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "SCREEN: playing\nSCORE: 1\nLEARNED: ok\nPLAN: go\nACT: tap Space 1\nCODE: keep",
                            "reasoning_content": "brief check",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }

    class _FakeClient:
        def post(self, url: str, json: dict[str, object], timeout: float) -> _FakeResp:
            seen_payloads.append(json)
            return _FakeResp()

    mgr._client = _FakeClient()  # type: ignore[assignment]
    mgr._chat_coach("sys", "brief", [{"type": "text", "text": "obs1"}], "head", allow_think=False)
    mgr._chat_coach("sys", "brief", [{"type": "text", "text": "obs2"}], "head", allow_think=True)
    mgr._chat_coach("sys", "brief", [{"type": "text", "text": "obs3"}], "head", allow_think=False)
    assert seen_payloads[0]["chat_template_kwargs"]["enable_thinking"] is False  # type: ignore[index]
    assert seen_payloads[1]["chat_template_kwargs"]["enable_thinking"] is True  # type: ignore[index]
    assert seen_payloads[2]["chat_template_kwargs"]["enable_thinking"] is True  # type: ignore[index]

    # 2. Deferred early CODE install on non-intro game & keep while already running on low-diff frames
    advice_queue: list[CoachAdvice] = []
    coach_calls: list[dict[str, object]] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_queue.pop(0) if advice_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> None:
            return None

    ag = Agent()
    ag.vlm = _FakeVLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.ctl_min_elapsed_s = 7.0
    ag.coach_min_gap_s = 999.0

    img = _scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128))
    info = {"width": 256, "height": 256, "description": "Action", "controls": "Arrow keys, Space or X to shoot"}
    ag.step(Observation(image=img, elapsed_s=0.2, info=info, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None
    gst.opening_escaped = True
    gst.noop_streak = 14
    # Turn 1 orientation stays allow_think=False even if noop_streak >= 12
    ag._maybe_launch_coach(
        gst,
        Observation(image=img, elapsed_s=3.2, info=info, frames=[]),
        compute_visual_metrics(img, [], None, None)[0],
    )
    assert coach_calls and coach_calls[-1]["allow_think"] is False

    # Early t<7s CODE stays gated without deferred install; once t>=7s active controller keeps running on low-diff frames
    ctl_src = "def control(s):\n    return 'hold ArrowRight' if int(s.t * 10) % 2 == 0 else 'hold ArrowLeft'\n"
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="10",
            learned="moving",
            plan="dodge",
            act_line="",
            code_text=ctl_src,
            game_index=1,
            elapsed_s=5.4,
            scene_hash="h1",
        )
    )
    ag.step(Observation(image=img, elapsed_s=5.4, info=info, frames=[]), [])
    assert ag._controller is None
    assert "waiting for t>=7s" in gst.ctl_note

    ag.step(Observation(image=img, elapsed_s=7.1, info=info, frames=[]), [])
    assert ag._controller is None

    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="10",
            learned="moving",
            plan="dodge",
            act_line="",
            code_text=ctl_src,
            game_index=1,
            elapsed_s=7.4,
            scene_hash="h1",
        )
    )
    ag.step(Observation(image=img, elapsed_s=7.4, info=info, frames=[]), [])
    assert ag._controller is not None and ag._controller.on is True
    assert gst.ctl_note == ""

    # CODE: keep on already-running controller must stay valid even if static_steps >= 2
    gst.static_steps = 5
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="20",
            learned="scoring",
            plan="continue",
            act_line="",
            code_text="keep",
            game_index=1,
            elapsed_s=11.0,
            scene_hash="h2",
        )
    )
    ag.step(Observation(image=img, elapsed_s=11.0, info=info, frames=[]), [])
    assert ag._controller is not None and ag._controller.on is True
    assert gst.ctl_note == ""

    # Duplicate identical score reports >=3s apart still append & trigger stalled probe right away
    gst.score_history.clear()
    gst.probe_stats.clear()
    gst.pending_probe = None
    gst.active_probe = None
    gst.probe_stats["ArrowLeft"] = ProbeRecord(action_label="ArrowLeft", attempts=5, total_diff=12.0, max_diff=3.0)
    advice_queue.append(CoachAdvice(screen_state="playing", score_text="0, LIFE 3", learned="", plan="go", act_line="", code_text="none", game_index=1, elapsed_s=12.0, scene_hash="h3"))
    ag.step(Observation(image=img, elapsed_s=12.0, info=info, frames=[]), [])
    advice_queue.append(CoachAdvice(screen_state="playing", score_text="0, LIFE 3", learned="", plan="go", act_line="", code_text="none", game_index=1, elapsed_s=15.5, scene_hash="h4"))
    stalled_act = ag.step(Observation(image=img, elapsed_s=15.5, info=info, frames=[]), [])
    assert len(gst.score_history) == 2

    # 3. Stalled zero/negative score untried key probe (prefers non-directional keys first)
    assert (stalled_act.meta or {}).get("mode") == "stalled_untried_probe"
    k1 = stalled_act.params["steps"][0]["keys"][0]
    assert k1 in ("x", "Space")
    gst.probe_stats[k1] = ProbeRecord(action_label=k1, attempts=1, total_diff=0.5, max_diff=0.5)
    gst.pending_probe = None
    gst.score_history = [(4.0, "0"), (15.5, "-400")]
    stalled_act2 = ag.step(Observation(image=img, elapsed_s=21.0, info=info, frames=[]), [])
    assert (stalled_act2.meta or {}).get("mode") == "stalled_untried_probe"
    k2 = stalled_act2.params["steps"][0]["keys"][0]
    assert k2 in ("x", "Space") and k2 != k1

    # Positive score or unknown '?' never triggers stalled untried probe
    gst.score_history = [(4.0, "10"), (12.0, "20")]
    assert ag._maybe_probe_stalled_untried(gst, Observation(image=img, elapsed_s=21.5, info=info, frames=[]), {}, confirmed_menu=False) is None
    gst.score_history = [(4.0, "?"), (12.0, "?")]
    assert ag._maybe_probe_stalled_untried(gst, Observation(image=img, elapsed_s=21.5, info=info, frames=[]), {}, confirmed_menu=False) is None

    # 4. MenuMemory never replays known pause_keys or replays while _paused_overlay is active
    ag._menu_memory.reset()
    ag._menu_memory.observe(img, 0.4, Action("press_key", {"key": "Space", "hold_ms": 100}, {}), "tap Space 1", is_static=True, is_scene_change=False, confirmed_menu=True)
    ag._menu_memory.observe(img, 1.0, Action("press_key", {"key": "Space", "hold_ms": 100}, {}), "tap Space 1", is_static=False, is_scene_change=True, confirmed_menu=False)
    gst.pause_keys = ["Space"]
    gst.opening_escaped = True
    gst.coach_notes = "[playing | score=0] LEARNED: Space caused paused menu | PLAN: move"
    act_pause_skip = ag.step(Observation(image=img, elapsed_s=22.0, info=info, frames=[]), [])
    assert (act_pause_skip.meta or {}).get("mode") != "menu_replay"

    # 5. Pause guard enforces >=3.0s cooldown even when _paused_overlay is False and ignores "paused" in LEARNED
    from types import SimpleNamespace
    from gga_agent.agent import _MENU_SCREEN_RE

    ag._pause_unpause_t = 22.0
    ag._paused_overlay = False
    gst.static_steps = 5
    act_space_blocked, m_blocked, _ = ag._guard_pause_action(
        gst,
        Observation(image=img, elapsed_s=22.5, info=info, frames=[]),
        SimpleNamespace(is_static=True),  # type: ignore[arg-type]
        Action("press_key", {"key": "Space"}, {}),
        "vlm_actor",
        "vlm:tap Space 1",
        {},
        confirmed_menu=True,
    )
    assert m_blocked == "pause_guard" and act_space_blocked.tool != "press_key"
    assert not _MENU_SCREEN_RE.search(gst.coach_notes.split("]", 1)[0].split("|", 1)[0])

    # 6. Pure-mouse game (candidate_keys=[]) defers Turn-1 CODE and installs at t>=7s
    mouse_info = {"width": 256, "height": 256, "description": "Pick items", "controls": "Click targets."}
    ag_m = Agent()
    ag_m.vlm = _FakeVLM()  # type: ignore[assignment]
    ag_m.actor_wait_s = 0.0
    ag_m.actor_moving_wait_s = 0.0
    ag_m.coach_min_gap_s = 999.0
    ag_m.ctl_min_elapsed_s = 7.0
    ag_m.step(Observation(image=img, elapsed_s=0.2, info=mouse_info, frames=[]), [])
    mgst = ag_m.lifecycle.state
    assert mgst is not None and not mgst.candidate_keys
    mgst.opening_escaped = True
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="0",
            learned="click items",
            plan="move",
            act_line="",
            code_text="def control(s):\n    return 'click 500 500'\n",
            game_index=1,
            elapsed_s=5.0,
            scene_hash="hm1",
        )
    )
    ag_m.step(Observation(image=img, elapsed_s=5.2, info=mouse_info, frames=[]), [])
    assert ag_m._pending_coach_code is not None and ag_m._controller is None
    ag_m.step(Observation(image=img, elapsed_s=7.2, info=mouse_info, frames=[]), [])
    assert ag_m._controller is not None and ag_m._controller.on is True

    # 7. CODE: keep when no controller is active respects Coach's choice (no nagging ctl_note)
    ag_m._controller = None
    ag_m._pending_coach_code = None
    mgst.ctl_note = ""
    advice_queue.append(
        CoachAdvice(
            screen_state="playing",
            score_text="-400",
            learned="crashed",
            plan="recover",
            act_line="tap Space 1",
            code_text="keep",
            game_index=1,
            elapsed_s=10.0,
            scene_hash="hm2",
        )
    )
    ag_m.step(Observation(image=img, elapsed_s=10.2, info=mouse_info, frames=[]), [])
    assert mgst.ctl_note == ""

    # 8. Quick-death CODE lockout persists under 60s and cleanly unlocks after 60s cooldown on long episodes
    ag_m._record_ctl_quick_death(20.0, 2)
    assert ag_m._ctl_quick_deaths == 2 and ag_m._ctl_disabled_s == 20.0
    assert ag_m._maybe_refresh_ctl_cooldown(mgst, 79.9) is False
    assert ag_m._ctl_quick_deaths == 2
    assert ag_m._maybe_refresh_ctl_cooldown(mgst, 80.0) is True
    assert ag_m._ctl_quick_deaths == 0 and ag_m._ctl_disabled_s == -999.0
    assert "cooldown expired" in mgst.ctl_note

    # 9. Multi-step coach_act unpause sets pause cooldown so follow-up Actor tap Space is blocked, and compound Space+d is guarded
    gst.pause_keys = ["Space"]
    ag._paused_overlay = True
    ag._pause_unpause_t = -10.0
    coach_unpause = Action(
        "sequence",
        {"steps": [{"keys": ["Space"], "duration_ms": 80}, {"keys": ["d"], "duration_ms": 500}]},
        {"mode": "coach_act", "dsl": "tap Space 1; hold d 500"},
    )
    cu_act, _, _ = ag._guard_pause_action(
        gst,
        Observation(image=img, elapsed_s=24.0, info=info, frames=[]),
        SimpleNamespace(is_static=True),  # type: ignore[arg-type]
        coach_unpause,
        "coach_act",
        "coach_act",
        {},
        confirmed_menu=True,
    )
    assert cu_act is coach_unpause and ag._pause_unpause_t == 24.0
    follow_act, follow_mode, _ = ag._guard_pause_action(
        gst,
        Observation(image=img, elapsed_s=24.2, info=info, frames=[]),
        SimpleNamespace(is_static=True),  # type: ignore[arg-type]
        Action("press_key", {"key": "Space"}, {}),
        "vlm_actor",
        "vlm:tap Space 1",
        {},
        confirmed_menu=True,
    )
    assert follow_mode == "pause_guard" and follow_act.tool != "press_key"
    # Even if pause_keys has not learned the key yet, coach_act while _paused_overlay stamps _pause_unpause_t in _dispatch
    gst.pause_keys = []
    ag._paused_overlay = True
    ag._pause_unpause_t = -10.0
    ag._dispatch(
        gst,
        Observation(image=img, elapsed_s=25.0, info=info, frames=[]),
        compute_visual_metrics(img, [], None, None)[0],
        Action("sequence", {"steps": [{"keys": ["p"], "duration_ms": 80}]}, {"mode": "coach_act", "dsl": "tap p 1"}),
        launch_coach=False,
    )
    assert ag._pause_unpause_t == 25.0

    # 10. post_maturity_ctl_due triggers Turn 2 at since_last>=3.5 when coach_min_gap_s=6.0 (unless 999 test override)
    ag_fast = Agent()
    ag_fast.vlm = _FakeVLM()  # type: ignore[assignment]
    ag_fast.coach_min_gap_s = 6.0
    ag_fast.ctl_min_elapsed_s = 7.0
    ag_fast.step(Observation(image=img, elapsed_s=0.2, info=info, frames=[]), [])
    fgst = ag_fast.lifecycle.state
    assert fgst is not None
    ag_fast._last_coach_req_s = 3.5
    coach_calls.clear()
    ag_fast._maybe_launch_coach(
        fgst,
        Observation(image=img, elapsed_s=7.1, info=info, frames=[]),
        compute_visual_metrics(img, [], None, None)[0],
    )
    assert coach_calls and coach_calls[-1]["allow_code"] is True


def test_v72_claude_audit_mouse_probe_oscillation_convo_and_scene_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v72 Claude-audited fixes: scene_change tracker reset, transient error CoachConvo preservation, mouse/decline/dir probes, and 2-cycle/20s controller eject."""
    import httpx
    from gga_agent.autopilot import Controller
    from gga_agent.vlm_client import CoachAdvice, VLMManager

    # 1. CtlTracker clears me_ref and _me across scene_change so stale hero locks don't persist
    tr = CtlTracker()
    v1 = ctl_view_from_bytes(_scene_jpeg(player_xy=(80, 128), goal_xy=(200, 128)))
    assert v1 is not None
    tr.update(v1, 1.0, cmd="")
    tr.me_ref = {"x": 80, "y": 128, "rgb": (255, 255, 255)}
    tr._me = (1.0, tr.me_ref)
    tr.update(v1, 2.0, cmd="", scene_change=True)
    assert tr.me_ref is None and tr._me == (None, None)

    # 2. Transient timeout / 503 preserves CoachConvo tokens & history; 413 forces trim
    monkeypatch.setenv("GGA_VLM_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("GGA_COACH_STATEFUL", "1")
    mgr = VLMManager()
    mgr._coach_convo.messages = [
        {"role": "user", "content": [{"type": "text", "text": "t1"}]},
        {"role": "assistant", "content": "PLAN: p1"},
    ]
    mgr._coach_convo.tokens = 1234

    class _TimeoutClient:
        def post(self, *args: object, **kwargs: object) -> object:
            raise httpx.ReadTimeout("slow")

    mgr._client = _TimeoutClient()  # type: ignore[assignment]
    assert mgr._chat_coach("sys", "brief", [{"type": "text", "text": "t2"}], "head", allow_think=False) is None
    assert mgr._coach_convo.tokens == 1234

    class _TooLargeClient:
        def post(self, *args: object, **kwargs: object) -> object:
            req = httpx.Request("POST", "http://127.0.0.1:9999/v1/chat/completions")
            resp = httpx.Response(413, request=req)
            raise httpx.HTTPStatusError("too large", request=req, response=resp)

    mgr._client = _TooLargeClient()  # type: ignore[assignment]
    assert mgr._chat_coach("sys", "brief", [{"type": "text", "text": "t3"}], "head", allow_think=False) is None
    assert mgr._coach_convo.tokens == 10**9

    # 3. Declining positive score triggers untried probe & alternates to directional key after 2 non-dir probes
    ag = Agent()
    ag.vlm._client = None  # offline unit test
    info_k = {"width": 256, "height": 256, "description": "Flight", "controls": "Arrows, x, z, b"}
    img = _scene_jpeg(player_xy=(120, 128), goal_xy=(200, 128))
    ag.step(Observation(image=img, elapsed_s=0.2, info=info_k, frames=[]), [])
    st = ag.lifecycle.state
    assert st is not None
    st.opening_escaped = True
    st.candidate_keys = ["ArrowDown", "ArrowRight", "x", "z", "b"]
    st.score_history = [(4.0, "100"), (11.0, "50")]
    p1 = ag._maybe_probe_stalled_untried(st, Observation(image=img, elapsed_s=12.0, info=info_k, frames=[]), {}, confirmed_menu=False)
    p2 = ag._maybe_probe_stalled_untried(st, Observation(image=img, elapsed_s=17.0, info=info_k, frames=[]), {}, confirmed_menu=False)
    p3 = ag._maybe_probe_stalled_untried(st, Observation(image=img, elapsed_s=22.0, info=info_k, frames=[]), {}, confirmed_menu=False)
    assert p1 is not None and p1.params["steps"][0]["keys"][0] in ("x", "z", "b")
    assert p2 is not None and p2.params["steps"][0]["keys"][0] in ("x", "z", "b")
    assert p3 is not None and p3.params["steps"][0]["keys"][0] in ("ArrowDown", "ArrowRight")

    # 4. Pure-mouse game (candidate_keys=[]) probes viewport-scaled drag/hover/click patterns at noop_streak >= 20
    info_m = {"width": 256, "height": 256, "description": "Scroller", "controls": "Move/click mouse."}
    ag_m = Agent()
    ag_m.step(Observation(image=img, elapsed_s=0.2, info=info_m, frames=[]), [])
    mst = ag_m.lifecycle.state
    assert mst is not None and not mst.candidate_keys
    mst.opening_escaped = True
    mst.noop_streak = 24
    mst.score_history = [(4.0, "0"), (11.0, "0")]
    mp = ag_m._maybe_probe_stalled_untried(mst, Observation(image=img, elapsed_s=12.0, info=info_m, frames=[]), {}, confirmed_menu=False)
    assert mp is not None and (mp.meta or {}).get("mode") == "stalled_mouse_probe"
    assert all(0 <= s.get("x", 0) < 256 and 0 <= s.get("y", 0) < 256 for s in mp.params["steps"])

    # 5. Controller catches stagnant A->B->A->B oscillation & 20s no-progress jitter stall, sparing scoring oscillators
    advice_q: list[CoachAdvice] = []

    class _CtlVLM:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float) -> CoachAdvice | None:
            return advice_q.pop(0) if advice_q else None

        def trigger_coach(self, **kwargs: object) -> bool:
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0) -> None:
            return None

    ag_c = Agent()
    ag_c.vlm = _CtlVLM()  # type: ignore[assignment]
    ag_c.ctl_min_elapsed_s = 0.0
    ag_c.coach_min_gap_s = 999.0
    ag_c.step(Observation(image=img, elapsed_s=0.2, info=info_k, frames=[]), [])
    cst = ag_c.lifecycle.state
    assert cst is not None
    cst.opening_escaped = True
    osc_src = "def control(s):\n    return 'tap ArrowRight' if s.n % 2 == 0 else 'tap ArrowLeft'\n"
    advice_q.append(
        CoachAdvice(
            screen_state="playing",
            score_text="0",
            learned="osc",
            plan="loop",
            act_line="",
            code_text=osc_src,
            game_index=1,
            elapsed_s=2.0,
            scene_hash="ho",
        )
    )
    img_jitter = _scene_jpeg(player_xy=(125, 128), goal_xy=(200, 128))
    for k in range(18):
        if ag_c._controller is not None and not ag_c._controller.on:
            break
        cst.noop_streak = 20
        ag_c.step(
            Observation(
                image=img if k % 2 == 0 else img_jitter,
                elapsed_s=2.0 + k * 0.2,
                info=info_k,
                frames=[],
            ),
            [],
        )
    assert ag_c._controller is not None and not ag_c._controller.on
    assert "stuck_oscillating" in ag_c._controller.stopped

    # Controller stuck with intermittent 1-pixel still frames over >20s ejects cleanly via stalled 20s
    ctl = Controller(fn=lambda s: "", src="def control(s): return ''", t0=10.0)
    assert ctl.last_progress == 10.0
    ctl.n = 2
    ctl.still = 2
    ag_c._controller = ctl
    ag_c._ctl_cur = v1
    ag_c._ctl_prev = v1
    res = ag_c._step_controller(cst, Observation(image=img, elapsed_s=31.0, info=info_k, frames=[]), compute_visual_metrics(img, [], None, None)[0], {})
    assert res is None and ctl.on is False and "stalled 20s" in ctl.stopped

    # Controller emitting a learned pause key is blocked without pausing gameplay; scoring >6s repeat adds 0 quick_deaths
    cst.pause_keys = ["Space"]
    cst.opening_escaped = True
    ctl_pause = Controller(fn=lambda s: "tap Space 1", src="def control(s): return 'tap Space 1'", t0=10.0)
    ag_c._controller = ctl_pause
    ag_c._ctl_cur = v1
    ag_c._ctl_prev = None
    assert ag_c._step_controller(cst, Observation(image=img, elapsed_s=11.0, info=info_k, frames=[]), compute_visual_metrics(img, [], None, None)[0], {}) is None
    assert "pause key blocked" in ctl_pause.err and "learned pause key" in cst.ctl_note

    ag_c._ctl_quick_deaths = 0
    cst.pause_keys = []
    cst.score_history = [(10.0, "50"), (25.0, "180")]
    ctl_win = Controller(fn=lambda s: "tap ArrowRight", src="def control(s): return 'tap ArrowRight'", t0=10.0)
    ctl_win.same_n = 7
    ctl_win.last = "tap ArrowRight"
    ag_c._controller = ctl_win
    assert ag_c._step_controller(cst, Observation(image=img, elapsed_s=26.0, info=info_k, frames=[]), compute_visual_metrics(img, [], None, None)[0], {}) is None
    assert ctl_win.stopped == "stuck_repeat 8x" and ag_c._ctl_quick_deaths == 0


def test_v75_helper_def_extraction_and_coach_knobs(monkeypatch) -> None:
    from gga_agent.vlm_client import ACTOR_SYSTEM_PROMPT, AUTOPILOT_COACH_PROMPT, VLMManager

    src = extract_controller_source(
        """Here is your controller:
```python
STEP_TOL = 20

def helper_pick(p, targets):
    return min(targets, key=lambda b: abs(b.x - p.x))

def control(s):
    p = s.me()
    ts = s.find((40, 230, 80))
    if not p or not ts:
        return ''
    t = helper_pick(p, ts)
    return 'hold ArrowRight' if t.x > p.x + STEP_TOL else 'hold ArrowLeft'
```
ACT: none"""
    )
    assert "def helper_pick" in src and "STEP_TOL = 20" in src and "def control(s):" in src
    fn, err = compile_controller(src)
    assert fn is not None and err == ""

    assert "Turn-based/grid games:" in ACTOR_SYSTEM_PROMPT
    assert "Turn-based/grid games:" in AUTOPILOT_COACH_PROMPT

    monkeypatch.setenv("GGA_COACH_KEEP_PAIRS", "3")
    monkeypatch.setenv("GGA_COACH_TRIM_TOKENS", "40000")
    vm = VLMManager()
    assert vm._coach_convo.keep_pairs == 3 and vm._coach_convo.trim_tokens == 40000


def test_v76_claude_worktree_and_deadlock_fixes(monkeypatch) -> None:
    import time
    from gga_agent.agent import Agent
    from gga_agent.perception import MenuMemory
    from gga_agent.vlm_client import CoachAdvice, VLMManager

    # 1. reset_epoch preserves keep_pairs=3, and pop_coach_advice default lag accepts >45s think replies
    monkeypatch.setenv("GGA_COACH_KEEP_PAIRS", "3")
    vm = VLMManager()
    vm.reset_epoch()
    assert vm._coach_convo.keep_pairs == 3
    vm._latest_coach = CoachAdvice(
        screen_state="playing",
        score_text="10",
        learned="l",
        plan="p",
        act_line="tap d 1",
        game_index=1,
        elapsed_s=10.0,
        scene_hash="h",
    )
    assert vm.pop_coach_advice(1, cur_elapsed_s=70.0) is not None

    # 2. Coach suggesting tap Space 1 on an initially paused overlay must NOT mislearn Space into pause_keys/avoid_keys,
    #    and pause_guard_streak >= 4 on a static frozen screen breaks [resumed] header-wipe deadlocks.
    img = _scene_jpeg(bg=(20, 25, 30), player_xy=(128, 128))
    advice_q: list[CoachAdvice] = []

    class _VLM2:
        configured = True
        enable_autopilot = True
        coach_stateful = True
        actor_busy = False
        coach_busy = False
        total_ok = 1
        total_calls = 1
        last_error = ""
        def check_ready(self) -> bool: return True
        def reset_epoch(self) -> None: pass
        def trigger_coach(self, *a, **k) -> bool: return False
        def trigger_actor(self, *a, **k) -> bool: return False
        def pop_actor_decision(self, gi: int): return None
        def pop_coach_advice(self, gi: int, el: float): return advice_q.pop(0) if advice_q else None

    ag = Agent()
    ag.vlm = _VLM2()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    info = {"width": 256, "height": 256, "description": "Shooter", "controls": "Arrow keys and Space"}
    ag.step(Observation(image=img, elapsed_s=0.2, info=info, frames=[]), [])
    gst = ag.lifecycle.state
    assert gst is not None
    gst.opening_escaped = True
    advice_q.append(
        CoachAdvice(
            screen_state="paused",
            score_text="0",
            learned="paused",
            plan="unpause",
            act_line="tap Space 1",
            game_index=1,
            elapsed_s=5.0,
            scene_hash="h",
            mode_line="live",
        )
    )
    act_unp = ag.step(Observation(image=img, elapsed_s=5.2, info=info, frames=[]), [])
    assert "Space" not in gst.pause_keys and "Space" not in gst.avoid_keys
    assert "Space" in str(act_unp.params)

    # Even if Space IS in pause_keys and [resumed] scrubbed confirmed_menu, streak>=4 static freeze lets Space through.
    gst.pause_keys = ["Space"]
    gst.coach_notes = "[resumed | score=0]"
    gst.static_steps = 8
    gst.noop_streak = 8
    ag._paused_overlay = False
    ag._pause_unpause_t = 10.0
    ag._pause_guard_streak = 4
    _, vec0 = compute_visual_metrics(img, [], None, None)
    vis_s, _ = compute_visual_metrics(img, [], vec0, vec0)
    unp2, mode2, _ = ag._guard_pause_action(
        gst,
        Observation(image=img, elapsed_s=15.0, info=info, frames=[]),
        vis_s,
        Action("press_key", {"key": "Space"}, {}),
        "vlm_actor",
        "tap Space 1",
        {},
        False,
    )
    assert mode2 == "vlm_actor" and "Space" in str(unp2.params)

    # 3. _install_controller_source dry-runs on fallback current view even when _ctl_samples is empty
    ag._ctl_samples.clear()
    ok = ag._install_controller_source(
        gst,
        Observation(image=img, elapsed_s=16.0, info=info, frames=[]),
        "def control(s):\n    return undefined_var_xyz",
    )
    assert ok is False and "failed trial" in gst.ctl_note

    # 4. CtlTracker._match preserves vel across single ambiguous frames
    from gga_agent.autopilot import Blob
    tr = CtlTracker()
    tr.tracks = [{"id": 1, "x": 100.0, "y": 100.0, "n": 40, "rgb": (250, 250, 250), "blob": Blob(100, 100, 10, 10, 40, 95, 95, 105, 105, 250, 250, 250, False), "seen": 1.0, "sv": (50.0, 0.0), "vel": (50.0, 0.0), "hist": []}]
    tr.t = 1.2
    tr.shift = (0.0, 0.0, 0.0)
    b1 = Blob(110, 100, 10, 10, 40, 105, 95, 115, 105, 250, 250, 250, False)
    b2 = Blob(114, 100, 10, 10, 40, 109, 95, 119, 105, 250, 250, 250, False)
    tr._match([b1, b2], (0.0, 0.0))
    assert "vel" in tr.tracks[0]

    # 5. MenuMemory boomerang breaks after 2 quick revisits (<=8s)
    mm = MenuMemory()
    menu_img = _scene_jpeg(bg=(10, 10, 20), player_xy=(60, 60), goal_xy=(60, 180), hud_bar=True)
    play_img = _scene_jpeg(bg=(120, 40, 40), player_xy=(200, 200), goal_xy=(220, 40), hud_bar=False)
    mm.learn_menu(menu_img, 4.0, static_steps=4)
    mm.observe(menu_img, 4.2, None, is_static=True, confirmed_menu=True)
    mm.menus[0].worked = (Action("click", {"x": 10, "y": 10}, {}), "click 10 10")
    assert mm.next_replay(5) is not None
    mm.observe(play_img, 5.0, None, is_static=False)
    mm.observe(menu_img, 6.0, None, is_static=True, confirmed_menu=True)
    assert mm.next_replay(8) is not None
    mm.observe(play_img, 7.0, None, is_static=False)
    mm.observe(menu_img, 8.0, None, is_static=True, confirmed_menu=True)
    assert mm.force_coach is True and mm.menus[0].worked is None


def test_v77_timer_scores_turns_wait_and_speed_fixes() -> None:
    import time
    from gga_agent.agent import Agent
    from gga_agent.dsl import compile_dsl
    from gga_agent.lifecycle import GameState
    from gga_agent.perception import compute_visual_metrics
    from gga_agent.vlm_client import ActorDecision, AUTOPILOT_COACH_PROMPT, CoachAdvice, VLMManager

    # 1. Countdown timers do not fake falling scores, while '(best 167)' keeps the high-water score.
    st_timer = GameState(game_index=1, width=256, height=256, description="Puzzle", controls="Click tiles", candidate_keys=[], uses_mouse=True)
    st_timer.noop_streak = 3
    st_timer.score_history = [(4.0, "27s left"), (12.0, "23s left"), (20.0, "8s left")]
    assert Agent._parse_numeric_scores(st_timer) == []
    assert Agent._score_dropping_alert(st_timer) == ""

    st_best = GameState(game_index=1, width=256, height=256, description="Racer", controls="Space", candidate_keys=["Space"], uses_mouse=False)
    st_best.score_history = [(10.0, "60"), (20.0, "18 (best 167)")]
    assert Agent._parse_numeric_scores(st_best) == [60.0, 167.0]
    assert Agent._score_dropping_alert(st_best) == ""

    # 2. Single wait DSL is clamped <=2500ms so hallucinated waits cannot lock out long windows.
    w_act = compile_dsl("wait 8000", 800, 600)
    assert w_act is not None and w_act.params["steps"][0]["duration_ms"] == 2500

    # 3. AUTOPILOT_COACH_PROMPT keeps concise thinking instruction & VLMManager exposes Event wait_for_actor.
    assert "Keep internal thinking brief (<300 words)" in AUTOPILOT_COACH_PROMPT
    vm = VLMManager()
    assert vm.wait_for_actor(0.01) is True

    # 4. Turn-1 Coach stays allow_think=False even when elapsed >= ctl_min_elapsed_s (3.0), while
    #    Turn-2+ with coach_notes enables thinking, and MODE: turns accepts mouse clicks when Arrow/WASD never worked.
    coach_calls: list[dict[str, object]] = []
    advice_q: list[CoachAdvice] = []
    actor_q: list[ActorDecision] = []

    class _FakeVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False
        enable_autopilot = True
        coach_stateful = True

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def wait_for_actor(self, timeout_s: float) -> bool:
            return True

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> CoachAdvice | None:
            return advice_q.pop(0) if advice_q else None

        def trigger_coach(self, **kwargs: object) -> bool:
            coach_calls.append(dict(kwargs))
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            return actor_q.pop(0) if actor_q else None

    img_static = _scene_jpeg(bg=(20, 25, 30), player_xy=(120, 120), goal_xy=(190, 120))
    img_jumped = _scene_jpeg(bg=(70, 90, 120), player_xy=(60, 180), goal_xy=(210, 60))
    ag = Agent()
    ag.vlm = _FakeVLM()  # type: ignore[assignment]
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.ctl_min_elapsed_s = 3.0
    ag.coach_min_gap_s = 0.0
    ag.coach_interval_s = 1.0
    info_mixed = {
        "width": 256,
        "height": 256,
        "description": "Sliding tiles",
        "controls": "Click tiles or use w a s d ArrowUp ArrowDown ArrowLeft ArrowRight",
    }
    ag.step(Observation(image=img_static, elapsed_s=0.2, info=info_mixed, frames=[]), [])
    ag.step(Observation(image=img_static, elapsed_s=3.4, info=info_mixed, frames=[]), [])
    assert coach_calls and coach_calls[-1]["allow_think"] is False

    # Turn-2 with coach_notes unlocks deep think, while 4-way grid controls keep live speed.
    advice_q.append(
        CoachAdvice(
            screen_state="playing",
            score_text="27s left",
            learned="click slides tiles",
            plan="click adjacent tile",
            act_line="click 620 370",
            game_index=1,
            elapsed_s=3.4,
            scene_hash="h",
            mode_line="turns",
        )
    )
    act_turn = ag.step(Observation(image=img_static, elapsed_s=5.0, info=info_mixed, frames=[]), [])
    assert (act_turn.meta or {}).get("mode") != "turn_coach" and ag._turn_hold is False
    ag.step(Observation(image=img_static, elapsed_s=6.0, info=info_mixed, frames=[]), [])
    assert len(coach_calls) >= 2 and coach_calls[-1]["allow_think"] is True

    # 5. Static-to-active transition (>=4.5% diff after static_steps>=1) invalidates stale pre-transition Actor click.
    ag2 = Agent()
    ag2.vlm = _FakeVLM()  # type: ignore[assignment]
    ag2.actor_wait_s = 0.0
    ag2.actor_moving_wait_s = 0.0
    ag2.coach_min_gap_s = 999.0
    info_mouse = {"width": 256, "height": 256, "description": "Bridge game", "controls": "Click or hold mouse"}
    ag2.step(Observation(image=img_static, elapsed_s=0.2, info=info_mouse, frames=[]), [])
    ag2.step(Observation(image=img_static, elapsed_s=0.6, info=info_mouse, frames=[]), [])
    stale_pre_jump = ActorDecision(
        action=Action("click", {"x": 128, "y": 128}, {}),
        summary="click 500 500",
        game_index=1,
        elapsed_s=0.6,
        created_wall_t=time.monotonic(),
        latency_s=0.2,
    )
    actor_q.append(stale_pre_jump)
    act_after = ag2.step(Observation(image=img_jumped, elapsed_s=1.0, info=info_mouse, frames=[]), [])
    assert ag2._min_actor_frame_s >= 0.98
    assert (act_after.meta or {}).get("dsl") != "click 500 500"

    # 6. Mouse probe unlocks at turn>=18 & noop_streak>=20 even if opening_escaped stayed False.
    st_mouse = ag2.lifecycle.state
    assert st_mouse is not None
    st_mouse.opening_escaped = False
    st_mouse.turn = 20
    st_mouse.noop_streak = 20
    ag2._last_untried_probe_s = -999.0
    probe_act = ag2._maybe_probe_stalled_untried(
        st_mouse,
        Observation(image=img_static, elapsed_s=8.0, info=info_mouse, frames=[]),
        {},
        confirmed_menu=False,
    )
    assert probe_act is not None and (probe_act.meta or {}).get("mode") == "stalled_mouse_probe"
