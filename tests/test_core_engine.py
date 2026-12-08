"""Unit tests for StartStepAgent / QwenAgent / o1 core engine fixes."""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "competition"), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gga.protocol import Observation, ToolSpec


def _jpeg_from_arr(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _solid_jpeg(rgb: tuple[int, int, int], box: tuple[int, int, int, int, tuple[int, int, int]] | None = None) -> bytes:
    arr = np.full((180, 320, 3), rgb, dtype=np.uint8)
    if box is not None:
        x0, y0, x1, y1, col = box
        arr[y0:y1, x0:x1] = col
    return _jpeg_from_arr(arr)


def _tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="sequence",
            description="Run sequence",
            parameters={
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "maxItems": 200,
                        "items": {
                            "type": "object",
                            "properties": {
                                "keys": {"type": "array"},
                                "buttons": {"type": "array"},
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                                "duration_ms": {"type": "integer", "maximum": 10000},
                            },
                        },
                    }
                },
            },
        ),
        ToolSpec(name="click", description="Click", parameters={"type": "object", "properties": {"x": {}, "y": {}}}),
        ToolSpec(name="press_key", description="Key", parameters={"type": "object", "properties": {"key": {}}}),
        ToolSpec(name="wait", description="Wait", parameters={"type": "object", "properties": {"duration_ms": {}, "release_inputs": {}}}),
    ]


def _obs(elapsed_s: float, img: bytes, controls: str = "Press Space to start", desc: str = "Test game", last_action=None) -> Observation:
    return Observation(
        image=img,
        elapsed_s=elapsed_s,
        frames=[],
        last_action=last_action or {"ok": True},
        info={
            "width": 640,
            "height": 360,
            "controls": controls,
            "description": desc,
            "remaining_s": max(0.0, 600.0 - elapsed_s),
        },
    )


def test_v78_start_candidates_avoids_blind_clicks_on_hold_mouse_only():
    from gga_agent.o1.o1_actions import start_candidates

    hold_cands = [o.label for o in start_candidates("Hold the mouse button (or touch) to grow something and release to lay it down.")]
    assert "tap Space" in hold_cands
    assert all(not c.startswith("click ") for c in hold_cands)

    click_start = [o.label for o in start_candidates("Click NEW GAME to start. Hold the mouse button to drag.")]
    assert any(c.startswith("click ") for c in click_start)

    click_anywhere = [o.label for o in start_candidates("Click or tap to switch.")]
    assert any(c.startswith("click ") for c in click_anywhere)


def test_v78_menu_flicker_hysteresis_and_worked_validation():
    from gga_agent.o1.o1_agent import TwoTierAgent
    from gga_agent.o1.o1_actions import Option
    from gga_agent.o1.o1_perception import Scene

    class _DummyPicker:
        def new_game(self):
            pass

        def pick(self, options, ctx):
            return 0

    menu_img = _solid_jpeg((15, 15, 30), (80, 40, 240, 140, (240, 200, 40)))
    # One-frame flicker (e.g. blank flash) followed by return to menu must not break on_menu or set worked
    flash_img = _solid_jpeg((240, 240, 240))
    # Genuine gameplay screen (different layout & distance >= 0.03)
    play_img = _solid_jpeg((40, 90, 150), (10, 10, 60, 160, (20, 220, 80)))

    ag = TwoTierAgent(None, _DummyPicker())
    ag._new_game({"controls": "Click to start"})
    cand = Option("click 50%,50%", "click", target=(0.5, 0.5))

    ag.steps = 1
    ag._menu_state(_obs(0.2, menu_img), Scene(menu_img))
    assert ag.on_menu is True

    # Simulate sending a start candidate, then 1 flicker frame, then menu again
    ag.last_candidate = cand
    ag.menu_cand_used = True
    ag._menu_state(_obs(0.4, flash_img), Scene(flash_img))
    assert ag.on_menu is True  # single flicker kept on_menu
    assert ag.worked is None

    ag._menu_state(_obs(0.6, menu_img), Scene(menu_img))
    assert ag.on_menu is True
    assert ag.worked is None

    # Now two genuine off-menu frames confirm menu_left and set worked
    ag._menu_state(_obs(0.8, play_img), Scene(play_img))
    assert ag.on_menu is True  # 1st off-menu frame waits for confirmation
    ag._menu_state(_obs(1.0, play_img), Scene(play_img))
    assert ag.on_menu is False
    assert ag.worked is not None and ag.worked.label == "click 50%,50%"


def test_v78_start_step_yields_when_coach_reads_playing_and_reengages_on_gameover(monkeypatch):
    from gga_agent import core_engine as oc

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "hold d")

    menu_img = _solid_jpeg((15, 15, 30), (80, 40, 240, 140, (240, 200, 40)))
    # Sparse gameplay frame sharing >= 60% of opening ink (would stay on_menu=1 for 15s before v78)
    sparse_play = _solid_jpeg((15, 15, 30), (80, 40, 240, 140, (240, 200, 40)))
    real_play = _solid_jpeg((30, 120, 40), (10, 10, 60, 60, (250, 50, 50)))

    ag = oc.StartStepAgent()
    tools = _tools()
    # Initial steps probe via start step
    ag.step(_obs(0.2, menu_img), tools)
    ag.step(_obs(0.4, menu_img), tools)
    assert ag.gemma.steps == 0

    # Coach inspects at t=4.0s and reads active playing screen
    ag.gemma.notes = "SCREEN: Playing active level"
    ag.gemma.notes_asked_t = 4.0
    act = ag.step(_obs(4.6, sparse_play), tools)
    # Should yield immediately to QwenAgent (no longer stuck probing up to 15s!)
    assert ag.gemma.steps == 1
    assert act.tool == "sequence"

    # Leave menu genuinely for 2+ steps during real play
    ag.step(_obs(5.0, real_play), tools)
    ag.step(_obs(5.2, real_play), tools)
    assert ag.on_menu is False

    # Past opening window (t=17s): moving overlap with opening (rainbow_dash/pulse bug) must NOT hijack
    # unless Coach explicitly reads menu.
    ag.step(_obs(17.0, menu_img), tools)
    assert ag.on_menu is True
    ag.step(_obs(17.2, menu_img), tools)
    assert ag.gemma.mode != "start" and ag.previous != ag.candidates[0].label

    # When Coach reports a game_over/menu screen at t>15s, StartStepAgent restarts immediately
    ag.gemma.notes = "SCREEN: game over retry"
    before_gemma_steps = ag.gemma.steps
    ag.step(_obs(20.4, menu_img), tools)
    if ag.steps % 2 == 0:
        assert ag.gemma.steps == before_gemma_steps

    # Dark < MIN_INK static loading screen without captured opening still triggers candidate probes
    ag_load = oc.StartStepAgent()
    dark_loading = _solid_jpeg((0, 0, 0), (10, 10, 14, 14, (240, 240, 240)))
    for i in range(6):
        ag_load.step(_obs(0.2 * (i + 1), dark_loading, controls="Press Space or x to start"), _tools())
    assert ag_load.menus == []
    assert ag_load.gemma.steps == 4
    assert ag_load.previous in ("tap Space", "tap x", "tap a")


def test_v80_controller_protected_on_menu_overlap(monkeypatch):
    from gga_agent import core_engine as oc

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "hold d")
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)

    ag = oc.StartStepAgent()
    tools = _tools()
    menu_img = _solid_jpeg((15, 15, 30), (80, 40, 240, 140, (240, 200, 40)))
    # Arena with >=60% layout overlap with opening (like pulse), plus active sprite movement
    play_overlap = _solid_jpeg((15, 15, 30), (80, 40, 210, 140, (240, 200, 40)))

    ag.step(_obs(0.2, menu_img), tools)
    ag.step(_obs(16.0, play_overlap), tools)
    ag.gemma._ctl_advice("CODE:\n```python\ndef control(s):\n    return 'hold Mouse 450 450'\n```")
    assert ag.gemma.ctl is not None and ag.gemma.ctl.on

    # Running Controller must NOT be stopped when opening screen overlaps during active play
    act = ag.step(_obs(25.6, menu_img), tools)
    assert ag.gemma.ctl.on is True
    assert ag.gemma.mode == "ctl" and act is not None


def test_v78_polarity_flip_does_not_kill_controller(monkeypatch):
    from gga_agent import core_engine as oc

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "hold d")

    ag = oc.QwenAgent()
    tools = _tools()
    dark = _solid_jpeg((10, 10, 10), (130, 70, 180, 110, (40, 180, 250)))
    light = _solid_jpeg((245, 245, 245), (130, 70, 180, 110, (215, 75, 5)))  # exact polarity inversion
    completely_new = _solid_jpeg((40, 200, 90), (20, 120, 300, 170, (200, 30, 30)))

    ag.step(_obs(1.0, dark), tools)
    ag._ctl_advice("CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```")
    assert ag.ctl is not None and ag.ctl.on

    # Polarity flip must NOT stop Controller
    ag.step(_obs(1.2, light), tools)
    assert ag.ctl is not None and ag.ctl.on, "polarity inversion must not kill running controller"
    assert ag.frozen == 0

    # Genuine unrelated scene change MUST still stop Controller
    ag.step(_obs(1.4, completely_new), tools)
    assert not ag.ctl.on


def test_v78_turn_hold_exits_on_sustained_live_motion(monkeypatch):
    from gga_agent import core_engine as oc

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "hold Mouse 500 500 500")

    ag = oc.QwenAgent()
    tools = _tools()
    f0 = _solid_jpeg((20, 20, 20))
    f_move1 = _solid_jpeg((20, 20, 20), (40, 20, 260, 140, (220, 220, 220)))
    f_move2 = _solid_jpeg((20, 20, 20), (10, 80, 200, 170, (60, 210, 240)))

    ag.step(_obs(1.0, f0), tools)
    ag._turn_advice({"MODE": "turns", "ACT": "click 500 500"})
    assert ag.turn_hold is True

    # Plays turn move
    act = ag.step(_obs(1.2, f0), tools)
    assert act.tool in ("click", "sequence")
    assert ag.turn_until is not None

    # After turn_until passes, 4 consecutive live moving frames (>2.5% diff) exit turn_hold
    frames = [f_move1, f_move2, f_move1, f_move2]
    for idx, img in enumerate(frames):
        t = ag.turn_until + 0.2 * (idx + 1)
        ag.step(_obs(t, img), tools)
    assert ag.turn_hold is False

    # Menu/mode-card SCREEN in turns mode must NOT lock Actor into turn_hold
    ag._turn_advice({"SCREEN": "Title screen with mode cards", "MODE": "turns", "ACT": "click 143 530"})
    assert ag.turn_hold is False

    # Subtle (>TURN_LIVE_EPS=0.008) sustained live motion after TURN_QUIET_S also exits turn_hold
    ag._turn_advice({"SCREEN": "Playing level", "MODE": "turns", "ACT": "click 500 500"})
    assert ag.turn_hold is True
    ag.step(_obs(20.0, f0), tools)
    subtle_a = _solid_jpeg((15, 25, 40), (100, 100, 200, 200, (240, 240, 240)))
    subtle_b = _solid_jpeg((15, 25, 40), (108, 108, 208, 208, (240, 240, 240)))
    for idx, img in enumerate((subtle_a, subtle_b, subtle_a, subtle_b)):
        t = ag.turn_until + oc.TURN_QUIET_S + 0.2 * (idx + 1)
        ag.step(_obs(t, img), tools)
    assert ag.turn_hold is False


def test_v78_ctl_compile_indented_import_and_timings():
    from gga_agent import core_engine as oc

    fn, err = oc.ctl_compile("def control(s):\n    import math\n    return 'hold ArrowRight'\n")
    assert fn is not None and err == ""

    fn2, err2 = oc.ctl_compile("def control(s):\n    if s.t < 1:\n        import math\n    return 'wait 100'\n")
    assert fn2 is not None and err2 == ""

    assert oc.FlashNextBackend.timing["ACT_SECONDS"] == 0.25
    assert oc.FlashNextBackend.timing["PLAN_EVERY_S"] == 15.0
    assert oc.PROBE_OPEN_S == 15.0
    assert oc.BIG_CHANGE == 0.22
    assert oc.TURN_SETTLE_S == 0.8
    assert oc.TURN_SETTLE_MAX_S == 3.0
    assert oc._TB_TIP in oc.SYSTEM_ACT and oc._TB_TIP in oc.SYSTEM_PLAN
    assert "<350 words" not in oc.SYSTEM_PLAN
    assert oc.COACH_THINK == 2000
    assert oc.COACH_THINK_FAST == 1300
    assert oc.FlashNextBackend.timing["PLAN_MAX_TOKENS"] == 1000
    assert oc.CONVO_TRIM_AT == 44000
    assert oc.CONVO_KEEP_PAIRS == 3

    # Single-digit key parsing (e.g., lane hotkeys 'tap 2' / 'hold 2 400')
    d_tap = oc.parse_program("tap 2")
    assert len(d_tap) == 1 and d_tap[0]["op"] == "tap" and d_tap[0]["key"] == "2" and d_tap[0]["n"] == 1
    d_tap_n = oc.parse_program("tap 2 3")
    assert len(d_tap_n) == 1 and d_tap_n[0]["op"] == "tap" and d_tap_n[0]["key"] == "2" and d_tap_n[0]["n"] == 3
    d_hold = oc.parse_program("hold 2 400")
    assert len(d_hold) == 1 and d_hold[0]["op"] == "hold" and d_hold[0]["keys"] == ["2"] and d_hold[0]["ms"] == 400

    import numpy as np
    st = oc.CtlState(np.zeros((8, 8, 3), dtype=np.uint8), None, {}, 0.0, 0, None)
    b1 = oc._make_point(100, 200)
    b2 = oc._make_point(400, 600)
    assert abs(st.dist(b1, b2) - 500.0) < 1e-6
    assert abs(st.dist(b1, 400, 600) - 500.0) < 1e-6
    assert abs(st.dist(100, 200, b2) - 500.0) < 1e-6
    assert abs(st.dist(100, 200, 400, 600) - 500.0) < 1e-6

    ops = oc.parse_program("hold left_button 500 500 600")
    assert len(ops) == 1 and ops[0]["buttons"] == ["left"] and ops[0]["ms"] == 600


def test_v92_menu_blocks_ctl_and_empty_keep_survives_5s(monkeypatch):
    from gga_agent import core_engine as oc

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "click 146 530")

    ag = oc.QwenAgent()
    tools = _tools()
    f0 = _solid_jpeg((15, 15, 25), (100, 100, 220, 140, (250, 200, 50)))
    f1 = _solid_jpeg((15, 15, 25), (100, 100, 220, 140, (50, 200, 250)))
    ag.step(_obs(1.0, f0), tools)

    # SCREEN: Title screen must block installing CODE controller so ACT click can play immediately
    ag._read_advice(
        "SCREEN: Title screen of Sopwith homage\nSCORE: ?\nMODE: live\nACT: click 146 530\n"
        "CODE:\n```python\ndef control(s):\n    return ''\n```",
        1.0,
    )
    assert ag.ctl is None
    assert ag.coach_menu_ops is not None and ag.coach_menu_ops[0]["op"] == "click"
    act_menu = ag.step(_obs(1.2, f0), tools)
    assert ag.mode == "coach-menu" and ag.coach_menu_ops is None and act_menu.tool == "click"
    ag.step(_obs(1.4, f1), tools)
    assert ag.mode == "act"

    # Active play installs controller; returning '' > 5s keeps it alive
    ag._read_advice(
        "SCREEN: Game running on neon track\nSCORE: 100\nMODE: live\nACT: tap Space\n"
        "CODE:\n```python\ndef control(s):\n    return ''\n```",
        2.0,
    )
    assert ag.ctl is not None and ag.ctl.on
    for i in range(6):
        t = 3.0 + i * 1.5
        img = f0 if i % 2 == 0 else f1
        ag.step(_obs(t, img), tools)
    assert ag.ctl is not None and ag.ctl.on

    # GAME OVER SCREEN stops active controller instead of installing a replacement over retry button
    ag._read_advice(
        "SCREEN: GAME OVER banner, score 100\nSCORE: 100\nMODE: live\nACT: click 324 935\n"
        "CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```",
        11.0,
    )
    assert ag.ctl.on is False


def test_v78_entrypoint_agent_sample_and_unseen_routing(monkeypatch):
    import agent as entry_agent
    from gga_agent import core_engine as oc

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: False)
    ag = entry_agent.Agent()
    assert isinstance(ag.fallback, oc.StartStepAgent)

    # Pure generalist path when sample solvers disabled
    monkeypatch.setenv("GGA_ENABLE_SAMPLE_SOLVERS", "0")
    obs = _obs(0.2, _solid_jpeg((10, 10, 10), (50, 50, 150, 120, (250, 250, 250))))
    act = ag.step(obs, _tools())
    assert act is not None


def test_v78_mock_http_sglang_end_to_end(monkeypatch):
    import json
    import threading
    import time as _time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from gga_agent import core_engine as oc

    seen = {"coach": 0, "actor": 0, "warmup": 0, "preserve": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n))
            sys_msg = body["messages"][0]["content"]
            if "Reply with one word." in sys_msg:
                seen["warmup"] += 1
                resp = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 1}}
            elif "expert video-game player and coach" in sys_msg:
                seen["coach"] += 1
                seen["preserve"].append((body.get("chat_template_kwargs") or {}).get("preserve_thinking"))
                content = (
                    "SCREEN: playing shooter\n"
                    "SCORE: 100\n"
                    "LEARNED: arrow keys move\n"
                    "PLAN: track moving enemy\n"
                    "MODE: live\n"
                    "ACT: hold ArrowRight 300\n"
                    "CODE:\n```python\ndef control(s):\n    import math\n    return 'hold ArrowRight'\n```"
                )
                resp = {
                    "choices": [{"message": {"content": content, "reasoning_content": "brief thoughts"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 60, "prompt_tokens_details": {"cached_tokens": 200}},
                }
            else:
                seen["actor"] += 1
                resp = {"choices": [{"message": {"content": "hold ArrowRight"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 200, "completion_tokens": 5}}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}"
        monkeypatch.setattr(oc, "FLASH_URL", url)
        mgr = oc.BackendManager()
        mgr.flash = oc.FlashNextBackend(url, "flashnext")
        coach = oc.BackgroundCoach(oc.FlashNextBackend(url, "flashnext"))
        monkeypatch.setattr(oc, "MANAGER", mgr)
        monkeypatch.setattr(oc, "BACKGROUND_COACH", coach)

        ag = oc.StartStepAgent()
        tools = _tools()
        menu_img = _solid_jpeg((15, 15, 30), (80, 40, 240, 140, (240, 200, 40)))
        play_img = _solid_jpeg((30, 100, 40), (10, 20, 70, 80, (240, 60, 60)))

        # Step 1 triggers warmup + opening start step
        a1 = ag.step(_obs(0.2, menu_img), tools)
        assert a1 is not None
        # Step 2..3 transition into play and let background coach start & finish
        ag.step(_obs(0.4, play_img), tools)
        ag.step(_obs(0.6, play_img), tools)
        # Wait up to 3s for background coach future to finish
        deadline = _time.time() + 3.0
        while ag.gemma.pending_plan is not None and not ag.gemma.pending_plan[0].done() and _time.time() < deadline:
            _time.sleep(0.02)
        act_ctl = ag.step(_obs(1.0, play_img), tools)
        assert act_ctl is not None
        assert ag.gemma.ctl is not None and ag.gemma.ctl.on
        assert seen["warmup"] == 4
        assert seen["coach"] >= 1
        assert all(p is True for p in seen["preserve"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_v95_routine_turn_uses_fast_think_budget(monkeypatch):
    from gga_agent import core_engine as oc

    qa = oc.QwenAgent()
    img = _solid_jpeg((20, 40, 60))
    qa.frames.append((1.0, img))
    qa.frames.append((2.0, img))
    qa.prev_small = oc._small(Image.open(io.BytesIO(img)))

    # Turn 1 (convo.turns == 0) always keeps None -> full COACH_THINK (2000)
    req1 = qa._plan_request({"description": "Turn puzzle"}, 2.0, None)
    assert req1[6] is None

    # Steady-state routine turn after Coach already answered uses COACH_THINK_FAST (1300)
    qa.convo.turns = 1
    qa.turn_hold = True
    qa.turn_moves = 1
    qa.turn_live = 0.0
    req2 = qa._plan_request({"description": "Turn puzzle"}, 5.0, None)
    assert req2[6] == oc.COACH_THINK_FAST

    # Scene change (big_before newer than plan_t) restores full COACH_THINK (None)
    qa.plan_t = 3.0
    qa.big_before = (2.5, img, 4.0)
    req3 = qa._plan_request({"description": "Turn puzzle"}, 6.0, None)
    assert req3[6] is None

    # Active warning/freeze also restores full COACH_THINK (None)
    qa.frozen = 3
    req4 = qa._plan_request({"description": "Turn puzzle"}, 8.0, None)
    assert req4[6] is None

    # Verify FlashNextBackend passes budget -> max_tokens and uses 150s timeout in _converse / _think_plan
    be = oc.FlashNextBackend("http://127.0.0.1:1", "flashnext")
    seen_calls = []

    def fake_post_full(body, timeout):
        seen_calls.append((body["max_tokens"], timeout))
        return ({"message": {"content": "SCREEN: board\nACT: click 100 100", "reasoning_content": "ok"}}, {"prompt_tokens": 10, "completion_tokens": 5})

    monkeypatch.setattr(be, "_post_full", fake_post_full)
    be.generate(*req1)
    be.generate(*req2)
    assert seen_calls == [(3000, 150), (2300, 150)]

