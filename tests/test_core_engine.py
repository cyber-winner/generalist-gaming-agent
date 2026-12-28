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

    assert oc.FlashNextBackend.timing["ACT_SECONDS"] == 0.0
    assert oc.FlashNextBackend.timing["PLAN_EVERY_S"] == 15.0
    assert oc.PROBE_OPEN_S == 15.0
    assert oc.BIG_CHANGE == 0.28
    assert oc.TURN_SETTLE_S == 0.8
    assert oc.TURN_SETTLE_MAX_S == 3.0
    assert oc._TB_TIP in oc.SYSTEM_ACT and oc._TB_TIP in oc.SYSTEM_PLAN
    assert "<350 words" not in oc.SYSTEM_PLAN
    assert oc.COACH_THINK == 2000
    assert oc.V34_COACH_CACHE_FB is False
    assert oc.V34_DRAG_FIX is True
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


def test_v96_lead_blob_and_protocol_drag_scroll_and_cache_fb(monkeypatch):
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    # 1) s.lead() returns a Blob supporting both .x/.y attribute access and tuple unpacking
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    tr = oc.CtlTracker()
    blob = oc.Blob(250, 400, 20, 20, 40, 240, 390, 260, 410, 240, 50, 50, False)
    tr.tracks = [{"seen": 2.0, "x": 250, "y": 400, "rgb": (240, 50, 50), "velocity": (100.0, -50.0), "blob": blob, "n": 40, "hist": []}]
    tr.t = 2.0
    tr.view = arr
    st = oc.CtlState(arr, None, {}, 2.0, 1, None, tracker=tr)
    p = st.lead(blob, 0.2)
    assert isinstance(p, oc.Blob)
    assert p.x == 270 and p.y == 390
    px, py = p
    assert (px, py) == (270, 390)
    assert p[0] == 270 and p[1] == 390

    # 2) Compiler.single emits drag matching competition protocol ['x', 'y', 'x2', 'y2'] and drops dy==0 scroll
    comp = oc.Compiler(800, 600, oc.ToolTable(proto_tools(800, 600)), (100, 100))
    drag_act = comp.single({"op": "drag", "xy": (100, 200), "xy2": (500, 600)})
    assert drag_act is not None and drag_act.tool == "drag"
    assert {"x", "y", "x2", "y2"} <= set(drag_act.params)
    assert "x1" not in drag_act.params and "y1" not in drag_act.params
    assert comp.single({"op": "scroll", "xy": (500, 500), "dy": 0}) is None
    scr_act = comp.single({"op": "scroll", "xy": (500, 500), "dy": 240})
    assert scr_act is not None and scr_act.tool == "scroll" and scr_act.params["dy"] == 240
    # Smooth drag segmentation in sequence (V34_DRAG_FIX)
    seq_act = comp.sequence([{"op": "drag", "xy": (50, 50), "xy2": (750, 550)}])
    assert seq_act.tool == "sequence" and len(seq_act.params["steps"]) >= 12

    # 3) Legacy coach fallback (V34_COACH_CACHE_FB=False) appends analysis to prompt without extra assistant partial turn
    be = oc.FlashNextBackend("http://127.0.0.1:1", "flashnext")
    calls = []

    def fake_post_full(body, timeout):
        last_content = body["messages"][-1]["content"]
        has_unfinished = isinstance(last_content, list) and any("YOUR ANALYSIS SO FAR" in p.get("text", "") for p in last_content)
        calls.append((len(body["messages"]), body["messages"][-1]["role"], body["chat_template_kwargs"]["enable_thinking"], has_unfinished))
        if len(calls) == 1:
            return ({"message": {"content": "", "reasoning_content": "partial trace"}, "finish_reason": "length"}, {"prompt_tokens": 50, "completion_tokens": 100})
        return ({"message": {"content": "SCREEN: arena\nACT: tap Space"}, "finish_reason": "stop"}, {"prompt_tokens": 60, "completion_tokens": 12})

    monkeypatch.setattr(be, "_post_full", fake_post_full)
    convo = oc.CoachConvo()
    out = be.generate("sys", [Image.new("RGB", (64, 64), (10, 20, 30))], "initial prompt", "SCREEN:", 1000, "plan", None, convo)
    assert oc.V34_COACH_CACHE_FB is False
    assert "SCREEN: arena" in out
    assert calls == [(2, "user", True, False), (2, "user", False, True)]


def test_v101_reload_reset_markdown_advice_and_bare_ctl():
    from gga_agent import core_engine as oc

    ag = oc.Agent()
    img = _solid_jpeg((20, 30, 40), (80, 60, 220, 120, (240, 200, 50)))
    ag.step(_obs(5.0, img), _tools())
    ag.gemma.notes = "SCREEN: space arena\nLEARNED: W shoots"
    ag.gemma.convo.turns = 2
    ag.gemma.convo.messages = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
    ag.gemma.pending_plan = ("fut", ag.gemma.game_epoch)

    # Reload/relaunch resets cleanly via _new_game (matching v94/v82/ozertuu/goodpjw2008) so stale plans cannot trap menus
    ag.step(_obs(5.2, img, last_action={"ok": False, "dropped": [{"code": "reload"}]}), _tools())
    assert ag.gemma.convo.turns == 0
    assert ag.gemma.notes == ""
    assert ag.gemma.pending_plan is None

    # Markdown bullets/bold & bare def control(s) without CODE: header parse cleanly; fenced lines inside code block do not leak
    sample_out = (
        "- **screen**: **Active wave**\n"
        "* **learned**: Move left/right\n"
        "* **plan**: Dodge red shots\n"
        "```python\nPLAN: fake line inside fence\ndef control(s):\n    return 'tap Space'\n```"
    )
    ag.gemma.last_elapsed = 6.0
    ag.gemma._read_advice(sample_out, 6.0, allow_actions=True, asked_t=5.5)
    assert "Active wave" in ag.gemma.notes
    assert "Dodge red shots" in ag.gemma.notes
    assert "fake line" not in ag.gemma.notes
    assert ag.gemma.ctl is not None and ag.gemma.ctl.on


def test_v101_convo_44k_screen_is_menu_and_flash_ctl_resume(monkeypatch):
    from gga_agent import core_engine as oc

    # 1) Proven 44k/3 convo trim & clean negation-guarded _screen_is_menu (no REFLECT bloat or 2-frame actor overhead)
    assert oc.CONVO_TRIM_AT == 44000 and oc.CONVO_KEEP_PAIRS == 3
    assert "REFLECT:" not in oc.SYSTEM_PLAN
    assert not hasattr(oc.QwenAgent, "_stall_inputs")
    assert oc._screen_is_menu("Title already passed; gameplay running.") is False
    assert oc._screen_is_menu("No longer on the start screen, combat active.") is False
    assert oc._screen_is_menu("Title screen of neon shooter.") is True

    # 2) Temporary flash > BIG_CHANGE stops controller ('scene change'), then auto-resumes when arena returns
    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "hold ArrowRight")

    ag = oc.QwenAgent()
    tools = _tools()
    arena = _solid_jpeg((20, 30, 50), (100, 80, 180, 140, (240, 200, 40)))
    flash = _solid_jpeg((40, 220, 90), (0, 0, 320, 90, (240, 40, 210)))
    ag.step(_obs(1.0, arena), tools)
    ag._ctl_advice("CODE:\n```python\ndef control(s):\n    return 'hold ArrowRight'\n```")
    assert ag.ctl is not None and ag.ctl.on

    ag.step(_obs(1.2, flash), tools)
    assert ag.ctl is not None and not ag.ctl.on and ag.ctl.stopped == "scene change"

    # Returning to original arena within 0.4-10s resumes the controller automatically
    ag.step(_obs(1.8, arena), tools)
    assert ag.ctl is not None and ag.ctl.on
    assert any("auto-resume" in ev for ev in ag.ctl_events)


def test_v102_open_probe_limit_and_known_retry(monkeypatch):
    from gga_agent import core_engine as oc

    # 1) Candidate-scaled opening limit frees small-candidate games at 4.0s while covering 13 click candidates (6.5s)
    assert oc._open_probe_limit([]) == 4.0
    assert oc._open_probe_limit(["a", "b"]) == 4.0
    assert abs(oc._open_probe_limit(list(range(13))) - 6.5) < 1e-6

    # 2) Known-menu Game Over past open_probe_s: clicks proven self.worked ONCE after static_steps>=2, then stops blocking VLM
    ag = oc.Agent()
    menu_im = _solid_jpeg((15, 15, 35), (80, 70, 240, 110, (240, 220, 60)))
    play_im = _solid_jpeg((60, 140, 220), (140, 90, 200, 150, (255, 80, 40)))
    tools = _tools()

    # Step through opening menu -> exit to play screen -> set self.worked
    ag.step(_obs(0.2, menu_im), tools)
    a_start = ag.step(_obs(0.4, menu_im), tools)
    assert a_start.tool != "skip"
    assert ag.worked is None
    # Two off-menu frames clear on_menu and record self.worked
    ag.step(_obs(0.6, play_im), tools)
    ag.step(_obs(0.8, play_im), tools)
    assert ag.worked is not None and not ag.on_menu

    # Mock VLM to detect if StartStepAgent hands off instead of looping
    vlm_calls = []
    monkeypatch.setattr(ag.gemma, "step", lambda o, t: (vlm_calls.append(o.elapsed_s), oc.Action("skip"))[1])
    ag.gemma.notes = "SCREEN: Active rainbow track gameplay"

    # Past open_probe_s (e.g. t=24.4s), returning to Game Over menu waits until static_steps >= 2 & >=0.4s
    ag.step(_obs(24.4, menu_im), tools)  # static_steps = 0, el-menu_since = 0.0 -> falls through to gemma
    assert ag.on_menu and ag.start_index == 0
    ag.step(_obs(24.6, menu_im), tools)  # static_steps = 1, el-menu_since = 0.2 -> falls through to gemma
    assert len(vlm_calls) == 2

    # At t=24.8s..25.0s (static_steps >= 2, >=0.4s on menu), known_retry fires self.worked ONCE
    fired = []
    for t in (24.8, 25.0):
        act = ag.step(_obs(t, menu_im), tools)
        if ag.previous == ag.worked.label and act.tool != "skip":
            fired.append(t)
    assert len(fired) == 1 and ag.start_index == 1

    # Subsequent steps while still on menu (start_index=1) hand back to VLM cleanly without looping
    vlm_before = len(vlm_calls)
    ag.step(_obs(25.2, menu_im), tools)
    assert len(vlm_calls) == vlm_before + 1


def test_v103_vllm_nemotron_support(monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from PIL import Image
    from gga_agent import core_engine as oc

    backend = oc.FlashNextBackend("http://127.0.0.1:8001/v1", "nemotron-3.5-super-vl")
    im = Image.new("RGB", (64, 40), (30, 40, 50))

    # Default SGLang kwargs remain unchanged
    monkeypatch.delenv("GGA_VLM_ENGINE", raising=False)
    assert backend._coach_chat_kwargs(True) == {"enable_thinking": True, "preserve_thinking": True}
    assert backend._extract_thought({"reasoning_content": "  rc  "}) == "rc"

    # vLLM 0.34.0 mode parses msg['reasoning'] and preserves prior-turn thinking for prefix cache
    monkeypatch.setenv("GGA_VLM_ENGINE", "vllm")
    assert backend._coach_chat_kwargs(True) == {"enable_thinking": True, "truncate_history_thinking": False}
    assert backend._extract_thought({"reasoning": "  nemotron trace  "}) == "nemotron trace"

    seen_bodies = []

    def _fake_post_full(body, timeout):
        seen_bodies.append(body)
        return (
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "SCREEN: Active\nSCORE: 5\nLEARNED: - ok\nPLAN: - go\nMODE: coach\nACT: hold Right 200\nCODE:\n",
                    "reasoning": "analyzed frames",
                },
            },
            {"prompt_tokens": 1200, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 800}},
        )

    monkeypatch.setattr(backend, "_post_full", _fake_post_full)
    convo = oc.CoachConvo()
    before_chars = oc.COACH_STATS["think_chars"]
    out = backend._converse(convo, "sys", [im], "obs", "", 700)
    assert "SCREEN: Active" in out
    assert seen_bodies[0]["chat_template_kwargs"] == {"enable_thinking": True, "truncate_history_thinking": False}
    assert oc.COACH_STATS["think_chars"] >= before_chars + len("analyzed frames")
    assert convo.messages[-1]["reasoning_content"] == "analyzed frames"

    # deploy_kaggle _build_kernel_metadata switches cleanly without mutating kaggle/kernel-metadata.json
    root = Path(__file__).resolve().parents[1]
    base_meta = json.loads((root / "kaggle" / "kernel-metadata.json").read_text())
    spec = importlib.util.spec_from_file_location("deploy_kaggle", root / "scripts" / "deploy_kaggle.py")
    dk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dk)
    nem_meta = dk._build_kernel_metadata(
        base_meta,
        slot="a",
        dataset_id="cyberwinner/gga-agent-code",
        title="GGA Agent Runner",
        kernel_id="cyberwinner/gga-agent-runner",
        vlm="nemotron",
    )
    assert "debmalya84/vllm-0-34-0-wheels-py313" in nem_meta["dataset_sources"]
    assert nem_meta["kernel_sources"] == []
    assert nem_meta["model_sources"] == ["hcfighting/nemotron-3-5-super-vl-120b-a12b-nvfp4/Transformers/original/1"]
    assert "ozertuu/gga-sglang-cache-builder" in base_meta["kernel_sources"]


def test_v104_dual_model_routing_and_actor_frames(monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from PIL import Image
    from gga_agent import core_engine as oc

    backend = oc.FlashNextBackend(
        "http://127.0.0.1:8001",
        "actor",
        coach_url="http://127.0.0.1:8002",
        coach_model="coach",
    )
    assert backend._coach_chat_kwargs(True) == {"enable_thinking": True, "preserve_thinking": True}

    calls = []

    def _fake_post_full(body, timeout):
        calls.append((backend._endpoint(), body))
        return (
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "SCREEN: Active\nSCORE: 1\nLEARNED: - ok\nPLAN: - go\nMODE: coach\nACT: tap Space\nCODE:\n",
                    "reasoning": "checked dual coach",
                },
            },
            {"prompt_tokens": 500, "completion_tokens": 30},
        )

    monkeypatch.setattr(backend, "_post_full", _fake_post_full)
    convo = oc.CoachConvo()
    im = Image.new("RGB", (64, 40), (30, 40, 50))
    backend._converse(convo, "sys", [im], "obs", "", 700)
    assert calls[0][0] == "http://127.0.0.1:8002"
    assert calls[0][1]["model"] == "coach"
    assert calls[0][1]["chat_template_kwargs"] == {"enable_thinking": True, "preserve_thinking": True}

    # Actor frame downscaling + 2-frame motion views
    monkeypatch.setenv("GGA_ACTOR_IMG_SIDE", "640")
    monkeypatch.setenv("GGA_ACTOR_FRAMES", "2")
    ag = oc.Agent()
    tools = _tools()
    f0 = _solid_jpeg((40, 80, 120), (100, 100, 220, 180, (255, 220, 60)))
    f1 = _solid_jpeg((40, 80, 120), (140, 100, 260, 180, (255, 220, 60)))
    ag.step(_obs(0.2, f0), tools)
    ag.step(_obs(0.5, f1), tools)
    big_frame = Image.new("RGB", (1280, 720), (40, 40, 40))
    views = ag.gemma._actor_views(big_frame, 0.5)
    assert len(views) == 2
    assert all(max(v.size) <= 640 for v in views)
    prompt2 = ag.gemma._act_prompt({"description": "demo", "controls": "arrows"}, 0.5, None, None, len(views))
    assert "2 recent frames" in prompt2

    # Verify BACKGROUND_COACH inherits COACH_URL / COACH_MODEL_NAME cleanly
    import importlib
    monkeypatch.setenv("GGA_VLM_URL", "http://127.0.0.1:8001/v1")
    monkeypatch.setenv("GGA_VLM_MODEL", "actor")
    monkeypatch.setenv("GGA_COACH_URL", "http://127.0.0.1:8002/v1")
    monkeypatch.setenv("GGA_COACH_MODEL", "coach")
    monkeypatch.setenv("GGA_COACH_THINK_TOKENS", "800")
    reloaded = importlib.reload(oc)
    try:
        assert reloaded.COACH_THINK == 800
        assert reloaded.BACKGROUND_COACH.client.url == "http://127.0.0.1:8001"
        assert reloaded.BACKGROUND_COACH.client.coach_url == "http://127.0.0.1:8002"
        assert reloaded.BACKGROUND_COACH.client.coach_model == "coach"
    finally:
        monkeypatch.delenv("GGA_VLM_URL", raising=False)
        monkeypatch.delenv("GGA_VLM_MODEL", raising=False)
        monkeypatch.delenv("GGA_COACH_URL", raising=False)
        monkeypatch.delenv("GGA_COACH_MODEL", raising=False)
        monkeypatch.delenv("GGA_COACH_THINK_TOKENS", raising=False)
        importlib.reload(oc)

    # deploy_kaggle _build_kernel_metadata supports dual cleanly
    root = Path(__file__).resolve().parents[1]
    base_meta = json.loads((root / "kaggle" / "kernel-metadata.json").read_text())
    spec = importlib.util.spec_from_file_location("deploy_kaggle", root / "scripts" / "deploy_kaggle.py")
    dk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dk)
    dual_meta = dk._build_kernel_metadata(
        base_meta,
        slot="a",
        dataset_id="cyberwinner/gga-agent-code",
        title="GGA Agent Runner",
        kernel_id="cyberwinner/gga-agent-runner",
        vlm="dual",
    )
    assert "debmalya84/vllm-0-34-0-wheels-py313" in dual_meta["dataset_sources"]
    assert dual_meta["kernel_sources"] == []
    assert dual_meta["model_sources"] == [
        "mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1",
        "limamateus/qwen3-5-4b/PyTorch/default/1",
    ]
    assert "ozertuu/gga-sglang-cache-builder" in base_meta["kernel_sources"]


def test_v105_ctl_stagnation_and_max_tokens(monkeypatch):
    import pytest
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    # 1) Dynamic token budget overrides via env without mutating FlashNextBackend.timing defaults
    assert oc.FlashNextBackend.timing["PLAN_MAX_TOKENS"] == 1000
    assert oc.FlashNextBackend.timing["ACT_MAX_TOKENS"] == 56
    monkeypatch.setenv("GGA_ACTOR_MAX_TOKENS", "40")
    monkeypatch.setenv("GGA_COACH_MAX_TOKENS", "450")
    assert oc.T("ACT_MAX_TOKENS") == 40
    assert oc.T("PLAN_MAX_TOKENS") == 450
    monkeypatch.delenv("GGA_ACTOR_MAX_TOKENS")
    monkeypatch.delenv("GGA_COACH_MAX_TOKENS")
    assert oc.T("ACT_MAX_TOKENS") == 56
    assert oc.T("PLAN_MAX_TOKENS") == 1000

    # 2) CtlState._xy and s.lead tolerate a non-empty list[Blob] and reject []
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    tr = oc.CtlTracker()
    b1 = oc.Blob(250, 400, 20, 20, 40, 240, 390, 260, 410, 240, 50, 50, False)
    b2 = oc.Blob(280, 440, 20, 20, 40, 270, 430, 290, 450, 10, 200, 50, False)
    tr.tracks = [{"seen": 2.0, "x": 250, "y": 400, "rgb": (240, 50, 50), "velocity": (50.0, 0.0), "blob": b1, "n": 40, "hist": []}]
    tr.t = 2.0
    tr.view = arr
    st = oc.CtlState(arr, None, {}, 2.0, 1, None, tracker=tr)
    assert st.dist(b1, [b2]) == pytest.approx(50.0)
    lead_pt = st.lead([b1], 0.2)
    assert (lead_pt.x, lead_pt.y) == (260, 400)
    with pytest.raises(ValueError):
        st._xy([])

    # 3) _ctl_step stagnates dead unchanged hold when delta < CTL_STAG_EPS, but stays alive when visual delta >= CTL_STAG_EPS
    ag = oc.StartStepAgent().gemma
    ag._new_game()
    ag.table = oc.ToolTable(proto_tools(640, 400))
    fn, err = oc.ctl_compile("def control(s):\n    return 'hold ArrowUp'\n")
    assert err == ""
    ag.ctl = oc.Controller(fn, "def control(s):\n    return 'hold ArrowUp'\n", 0.0)
    frame_a = np.zeros((128, 128, 3), dtype=np.uint8)
    frame_b = frame_a.copy()
    frame_b[10:20, 10:20] = 255
    for i in range(oc.CTL_STAG_CALLS + 3):
        ag.ctl_vnow = (frame_a if i % 2 == 0 else frame_b)
        act = ag._ctl_step(ag.ctl_vnow, 0.2 * (i + 1), 0.01, "", 640, 400, None)
        assert act is not None
        assert ag.ctl.low_motion == 0
    # Now delta < CTL_STAG_EPS even with >=CTL_STILL_PX subtle flicker (so ctl_still stays 0) -> trips stagnation guard cleanly
    stopped_res = None
    for j in range(oc.CTL_STAG_CALLS + 2):
        f = frame_a.copy()
        f[0, 0:6] = 255 if (j % 2 == 0) else 0  # 6px flicker (>= CTL_STILL_PX=4), so still==0
        ag.ctl_vnow = f
        res = ag._ctl_step(f, 0.2 * (oc.CTL_STAG_CALLS + 4 + j), 0.001, "", 640, 400, None)
        if res is None:
            stopped_res = res
            break
    assert stopped_res is None
    assert not ag.ctl.on
    assert ag.ctl.stopped == "no screen progress"


def test_v106_turn0_budget_and_coach_stuck_menu(monkeypatch):
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    # 1) _plan_request caps Turn-0 thinking at GGA_COACH_TURN0_THINK (1000 default), restores None on turns >= 1
    ag = oc.QwenAgent()
    ag._new_game()
    tools = proto_tools(640, 400)
    ag.table = oc.ToolTable(tools)
    ag.prev_small = np.zeros((48, 48, 3), dtype=np.float32)
    play_jpg = _solid_jpeg((20, 40, 60), (80, 120, 160, 200, (240, 200, 40)))
    ag.frames.append((1.0, play_jpg))
    req0 = ag._plan_request({"description": "Test game", "controls": "Arrows"}, 2.0, "")
    assert req0[6] == 800
    monkeypatch.setenv("GGA_COACH_TURN0_THINK", "1000")
    assert ag._plan_request({"description": "Test game", "controls": "Arrows"}, 2.0, "")[6] == 1000
    monkeypatch.delenv("GGA_COACH_TURN0_THINK")
    ag.convo.add({"role": "user", "content": "u"}, "SCREEN: Live", "thought", 100)
    req1 = ag._plan_request({"description": "Test game", "controls": "Arrows"}, 16.0, "")
    assert req1[6] == 1200
    monkeypatch.setenv("GGA_COACH_TURN1_THINK", "1000")
    assert ag._plan_request({"description": "Test game", "controls": "Arrows"}, 16.0, "")[6] == 1000
    monkeypatch.delenv("GGA_COACH_TURN1_THINK")
    ag.convo.add({"role": "user", "content": "u2"}, "SCREEN: Live2", "thought2", 200)
    req2 = ag._plan_request({"description": "Test game", "controls": "Arrows"}, 24.0, "")
    assert req2[6] is None

    # 2) StartStepAgent recovers from coach-identified menu when frozen >= 4 even after initial menu exited
    sa = oc.StartStepAgent()
    obs0 = _obs(0.2, play_jpg)
    sa.step(obs0, tools)
    assert sa.menus  # initial menu recorded
    sa.on_menu = False
    sa.gemma.notes = "SCREEN: Title/menu screen waiting for click\nLEARNED: none\nPLAN: click play"
    sa.gemma.coach_menu_ops = None
    sa.gemma.frozen = 5
    called = []
    sa._start_candidate = lambda obs: (called.append(obs.elapsed_s) or sa.candidates[0])
    sa.gemma.step = lambda obs, t: oc.Action("click", {"x": 1, "y": 1})
    act = sa.step(_obs(20.0, play_jpg), tools)
    assert called == [20.0]
    assert act is not None


def test_v107_motion_gate_and_loading_menu_guard(monkeypatch):
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    play_jpg = _solid_jpeg((20, 40, 60), (80, 120, 160, 200, (240, 200, 40)))
    frame = Image.new("RGB", (640, 400), (20, 40, 60))
    ag = oc.QwenAgent()
    ag._new_game()
    ag.frames.append((0.7, play_jpg))
    ag.frames.append((1.0, play_jpg))
    monkeypatch.setenv("GGA_ACTOR_IMG_SIDE", "1024")
    monkeypatch.setenv("GGA_ACTOR_FRAMES", "2")
    monkeypatch.setenv("GGA_ACTOR_MOTION_GATE", "1")
    ag.frozen = 0
    ag.turn_hold = False
    ag.notes = "SCREEN: Live arena"
    assert len(ag._actor_views(frame, 1.0)) == 2
    ag.frozen = 1
    assert len(ag._actor_views(frame, 1.0)) == 1
    ag.frozen = 0
    ag.notes = "SCREEN: Title screen"
    assert len(ag._actor_views(frame, 1.0)) == 1
    ag.notes = "SCREEN: Live arena"
    ag.turn_hold = True
    assert len(ag._actor_views(frame, 1.0)) == 1

    # "loading" screen does not trigger coach_stuck_menu candidate probing
    sa = oc.StartStepAgent()
    tools = proto_tools(640, 400)
    sa.step(_obs(0.2, play_jpg), tools)
    sa.on_menu = False
    sa.gemma.notes = 'SCREEN: Black screen showing "[LOADING ...]"'
    sa.gemma.coach_menu_ops = None
    sa.gemma.frozen = 5
    probed = []
    sa._start_candidate = lambda obs: (probed.append(1) or sa.candidates[0])
    sa.gemma.step = lambda obs, t: oc.Action("skip")
    loading_jpg = _solid_jpeg((1, 1, 1))
    sa.step(_obs(20.0, loading_jpg), tools)
    assert probed == []


def test_v108_view_data_url_cache_and_bounded_while(monkeypatch):
    from gga_agent import core_engine as oc

    # 1) FlashNextBackend._data_url caches encoded JPEG URL onto im.info
    im = Image.new("RGB", (64, 48), (12, 34, 56))
    u1 = oc.FlashNextBackend._data_url(im)
    assert u1.startswith("data:image/jpeg;base64,") and "_gga_url" in im.info
    im.save = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use cached URL"))
    assert oc.FlashNextBackend._data_url(im) == u1

    # 2) QwenAgent._actor_views reuses cached PIL Image for historical frames (0ms re-render)
    ag = oc.QwenAgent()
    ag._new_game()
    jpg0 = _solid_jpeg((10, 20, 30), (20, 20, 60, 60, (250, 100, 10)))
    jpg1 = _solid_jpeg((10, 20, 30), (40, 20, 80, 60, (250, 100, 10)))
    monkeypatch.setenv("GGA_ACTOR_IMG_SIDE", "800")
    monkeypatch.setenv("GGA_ACTOR_FRAMES", "2")
    monkeypatch.delenv("GGA_ACTOR_MOTION_GATE", raising=False)
    ag.frames.append((1.0, jpg0))
    v0 = ag._actor_views(Image.open(io.BytesIO(jpg0)).convert("RGB"), 1.0)
    assert len(v0) == 1
    ag.frames.append((1.25, jpg1))
    v1 = ag._actor_views(Image.open(io.BytesIO(jpg1)).convert("RGB"), 1.25)
    assert len(v1) == 2 and v1[0] is v0[0]

    # 3) Bounded while loop compiles & stops cleanly inside _limited(CTL_MAX_LINES)
    fn, err = oc.ctl_compile(
        "def control(s):\n    i = 0\n    while i < 3:\n        i += 1\n    return 'tap Space'\n"
    )
    assert err == "" and fn is not None
    assert fn(None) == "tap Space"
    inf_fn, inf_err = oc.ctl_compile("def control(s):\n    while True:\n        pass\n")
    assert inf_err == ""
    c = oc.Controller(inf_fn, "while True", 0.0)
    out, fail = c.call(np.zeros((16, 16, 3), dtype=np.uint8), None, 0.2)
    assert out is None and "_Budget" in fail
    st = oc.CtlState(np.zeros((16, 16, 3), dtype=np.uint8), None, {}, 0.2, 1, None)
    assert st.img.shape == (16, 16, 3)


def test_v109_coach_act_hint_and_noop_fallback(monkeypatch):
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    ag = oc.QwenAgent()
    ag._new_game()
    tools = proto_tools(640, 400)
    play_jpg = _solid_jpeg((30, 60, 90), (80, 120, 160, 200, (240, 200, 40)))
    ag._read_advice(
        "SCREEN: Live bridge crossing\nSCORE: 0\nLEARNED: hold Mouse builds bridge\nPLAN: hold Mouse 400 540\nMODE: live\nACT: hold Mouse 400 540 500",
        5.0,
        allow_actions=True,
    )
    assert "hold Mouse 400 540" in ag.coach_act
    assert ag.coach_act_ops is not None and ag.coach_menu_ops is None

    ag.prev_small = np.zeros((48, 48, 3), dtype=np.float32)
    prompt = ag._act_prompt({"description": "Test", "controls": "Mouse"}, 5.2, "", (0,))
    assert "Coach suggested ACT: hold Mouse 400 540" in prompt

    # If Actor outputs a command already proven noop while frozen >= 3, step() substitutes Coach ACT
    mgr = oc.BackendManager()
    mgr.flash = oc.FlashNextBackend("http://127.0.0.1:1", "flashnext")
    monkeypatch.setattr(oc, "MANAGER", mgr)
    monkeypatch.setattr(mgr, "ready", lambda: True)
    monkeypatch.setattr(mgr, "generate", lambda *a, **k: "click 499 486")
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    small_play = oc._small(Image.open(io.BytesIO(play_jpg)).convert("RGB"))
    ag.prev_small = small_play
    ag.last_elapsed = 5.2
    ag.frozen = 4
    ag.win_active = 0.0
    skey = oc._screen_key(small_play)
    ag.noop[skey] = {"click 499 486"}
    act = ag.step(_obs(5.4, play_jpg), tools)
    assert ag.mode == "coach-act"
    assert act.tool == "sequence"


def test_v111_plan_interval_env_and_looping_stuck_menu(monkeypatch):
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    assert oc.CTL_STAG_EPS == 0.002
    assert oc.T("PLAN_EVERY_S") == 15.0
    monkeypatch.setenv("GGA_COACH_INTERVAL_S", "11.0")
    assert oc.T("PLAN_EVERY_S") == 11.0
    monkeypatch.delenv("GGA_COACH_INTERVAL_S")

    # coach_stuck_menu fires even with frozen == 0 when _looping() detects 4x low-effect repetition on a menu
    sa = oc.StartStepAgent()
    tools = proto_tools(640, 400)
    play_jpg = _solid_jpeg((20, 40, 60), (80, 120, 160, 200, (240, 200, 40)))
    alt_jpg = _solid_jpeg((180, 200, 220), (10, 10, 40, 40, (20, 220, 20)))
    sa.step(_obs(0.2, play_jpg), tools)
    sa.on_menu = False
    sa.gemma.notes = "SCREEN: Title screen\nLEARNED: none\nPLAN: click play"
    sa.gemma.coach_menu_ops = None
    sa.gemma.frozen = 0
    for k in range(4):
        sa.gemma.log.append({"t": 10.0 + k, "cmd": "click 500 300", "change": 0.01})
    probed = []
    sa._start_candidate = lambda obs: (probed.append(obs.elapsed_s) or sa.candidates[0])
    sa.gemma.step = lambda obs, t: oc.Action("skip")
    sa.step(_obs(20.0, alt_jpg), tools)
    assert probed == [20.0]


def test_v113_overlay_menu_and_fading_live_regex():
    from gga_agent import core_engine as oc

    assert oc._screen_is_menu("SCREEN: Difficulty menu overlay on the planet: Easy")
    assert oc._screen_is_menu("Instruction overlay before play")
    assert not oc._screen_is_menu("SCREEN: Menu overlay is fading out; game world visible")
    assert not oc._screen_is_menu("Gameplay running; difficulty overlay gone")


def test_v114_coach_img_side_reuses_actor_cache(monkeypatch):
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    ag._new_game()
    jpg0 = _solid_jpeg((10, 20, 30), (20, 20, 60, 60, (250, 100, 10)))
    ag.frames.append((1.0, jpg0))
    monkeypatch.setenv("GGA_ACTOR_IMG_SIDE", "800")
    monkeypatch.setenv("GGA_COACH_IMG_SIDE", "800")
    plan_imgs = ag._plan_images(1.0)
    assert len(plan_imgs) == 1 and max(plan_imgs[0][1].size) <= 800
    act_imgs = ag._actor_views(Image.open(io.BytesIO(jpg0)).convert("RGB"), 1.0)
    assert act_imgs[-1] is plan_imgs[-1][1]


def test_v115_live_screen_just_started_and_frozen4_menu_gate():
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    assert not oc._screen_is_menu("SCREEN: Space shooter just started. Player ship near title.")
    assert not oc._screen_is_menu("SCREEN: Game in progress; click to aim")

    sa = oc.StartStepAgent()
    tools = proto_tools(640, 400)
    play_jpg = _solid_jpeg((20, 40, 60), (80, 120, 160, 200, (240, 200, 40)))
    alt_jpg = _solid_jpeg((180, 200, 220), (10, 10, 40, 40, (20, 220, 20)))
    sa.step(_obs(0.2, play_jpg), tools)
    sa.on_menu = False
    sa.gemma.notes = "SCREEN: Title screen\nLEARNED: none\nPLAN: click play"
    sa.gemma.coach_menu_ops = None
    sa.gemma.frozen = 2
    probed = []
    sa._start_candidate = lambda obs: (probed.append(obs.elapsed_s) or sa.candidates[0])
    sa.gemma.step = lambda obs, t: oc.Action("skip")
    sa.step(_obs(20.0, alt_jpg), tools)
    assert probed == []
    sa.gemma.frozen = 4
    sa.step(_obs(20.2, alt_jpg), tools)
    assert probed == [20.2]


def test_v117_coach_act_fallback_on_looping(monkeypatch):
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    ag = oc.QwenAgent()
    ag._new_game()
    tools = proto_tools(640, 400)
    play_jpg = _solid_jpeg((30, 60, 90), (80, 120, 160, 200, (240, 200, 40)))
    ag._read_advice(
        "SCREEN: Bridge gap\nSCORE: 0\nLEARNED: hold builds bridge\nPLAN: hold Mouse\nMODE: live\nACT: hold Mouse 500 535 300",
        5.0,
        allow_actions=True,
    )
    mgr = oc.BackendManager()
    mgr.flash = oc.FlashNextBackend("http://127.0.0.1:1", "flashnext")
    monkeypatch.setattr(oc, "MANAGER", mgr)
    monkeypatch.setattr(mgr, "ready", lambda: True)
    monkeypatch.setattr(mgr, "generate", lambda *a, **k: "click 499 485")
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    ag.prev_small = oc._small(Image.open(io.BytesIO(play_jpg)).convert("RGB"))
    ag.last_elapsed = 5.2
    # Ambient motion keeps frozen == 0, while 4x low-effect repeats trigger _looping()
    ag.frozen = 0
    ag.win_active = 0.01
    for k in range(4):
        ag.log.append({"t": 4.0 + k * 0.2, "cmd": "click 499 485", "change": 0.01})
    act = ag.step(_obs(5.4, play_jpg), tools)
    assert ag.mode == "coach-act"
    assert act.tool == "sequence"


def test_v118_keep_controller_stops_on_menu_screen():
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    ag._new_game()
    ag.last_elapsed = 12.0
    ag._read_advice(
        "SCREEN: Live play\nSCORE: 0\nLEARNED: steer\nPLAN: steer\nMODE: live\nACT: hold ArrowLeft\nCODE:\n```python\ndef control(s):\n    return 'hold ArrowLeft'\n```",
        10.0,
        allow_actions=True,
    )
    assert ag.ctl is not None and ag.ctl.on
    # If Coach next sees a title/difficulty menu alongside CODE: keep, stop ctl so coach_menu_ops runs immediately
    ag.last_elapsed = 25.0
    ag._read_advice(
        "SCREEN: Title screen with three difficulty buttons\nSCORE: 0\nLEARNED: click Easy\nPLAN: click 499 503\nMODE: live\nACT: click 499 503\nCODE: keep",
        25.0,
        allow_actions=True,
    )
    assert ag.ctl is not None and not ag.ctl.on and ag.ctl.stopped == "menu screen"
    assert ag.coach_menu_ops is not None


def test_v119_ctl_source_strips_safe_imports():
    from gga_agent import core_engine as oc

    code = oc.ctl_source("```python\nimport math\ndef control(s):\n    import random\n    return 'tap Space'\n```")
    fn, err = oc.ctl_compile(code)
    assert err == "" and fn is not None
    # Unsafe imports must still be rejected cleanly
    bad = oc.ctl_source("```python\ndef control(s):\n    import os\n    return 'tap Space'\n```")
    fn2, err2 = oc.ctl_compile(bad)
    assert fn2 is None and "Import" in err2


def test_v122_turn_advice_ignores_zero_displacement_drag():
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    ag._new_game()
    ag.last_elapsed = 21.6
    # Zero-length drag (x1==x2, y1==y2) must NOT lock turn_hold into turn-wait skip loop
    ag._turn_advice({
        "SCREEN": "Two platforms separated by a chasm",
        "MODE": "turns",
        "ACT": "drag 470 535 470 535",
    })
    assert not ag.turn_hold and ag.turn_ops is None
    # Real drag (>=5 units) still enters turns mode
    ag._turn_advice({
        "SCREEN": "Two platforms separated by a chasm",
        "MODE": "turns",
        "ACT": "drag 470 535 610 535",
    })
    assert ag.turn_hold and ag.turn_ops is not None


def test_v122_looping_detects_wait_tail_and_pointer_jitter():
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    ag._new_game()
    cmds = ["click 499 486", "click 497 485", "click 497 485; wait 300", "click 499 486; wait 300"]
    for i, cmd in enumerate(cmds):
        ag.log.append({"t": 1.0 + i * 0.5, "cmd": cmd, "ops": oc.parse_program(cmd), "change": 0.01})
    assert ag._looping()

    # Different digit keys or far clicks must NOT be flagged as looping
    ag.log.clear()
    distinct = ["tap 1", "tap 2", "tap 1", "tap 2"]
    for i, cmd in enumerate(distinct):
        ag.log.append({"t": 1.0 + i * 0.5, "cmd": cmd, "ops": oc.parse_program(cmd), "change": 0.01})
    assert not ag._looping()

    ag.log.clear()
    far = ["click 200 200", "click 800 200", "click 200 200", "click 800 200"]
    for i, cmd in enumerate(far):
        ag.log.append({"t": 1.0 + i * 0.5, "cmd": cmd, "ops": oc.parse_program(cmd), "change": 0.01})
    assert not ag._looping()


def test_v132_coach_menu_t_does_not_hijack_live_play(monkeypatch):
    from gga_agent import core_engine as oc

    ag = oc.Agent()
    menu_im = _solid_jpeg((10, 10, 30), (80, 80, 160, 120, (240, 220, 60)))
    alt_menu_im = _solid_jpeg((12, 12, 32), (82, 82, 162, 122, (250, 230, 70)))
    play_im = _solid_jpeg((40, 140, 80), (20, 40, 220, 180, (255, 80, 40)))
    tools = _tools()

    # Initialize on opening menu, transition once to record candidates and worked
    ag.step(_obs(0.2, menu_im), tools)
    ag.step(_obs(0.4, menu_im), tools)
    ag.step(_obs(0.6, play_im), tools)
    ag.step(_obs(0.8, play_im), tools)
    assert ag.worked is not None and not ag.on_menu
    ag.gemma.last_elapsed = 14.0
    ag.gemma._read_advice(
        "SCREEN: Title screen WELCOME\nSCORE: 0\nLEARNED: press start\nPLAN: start\nMODE: live\nACT: tap ArrowUp",
        14.0,
        allow_actions=True,
    )
    assert ag.gemma.coach_menu_t == 14.0
    # After coach-menu ran (coach_menu_ops=None) and 2.5s passed, active play (frozen=0) must NOT be hijacked into start
    ag.gemma.coach_menu_ops = None
    ag.gemma.frozen = 0
    ag.gemma.prev_small = oc._small(Image.open(io.BytesIO(menu_im)).convert("RGB"))
    monkeypatch.setattr(oc.MANAGER, "ready", lambda: False)
    ag.step(_obs(16.6, alt_menu_im), tools)
    assert ag.gemma.mode == "no-model"

    # Truly frozen screen (frozen >= 4) still triggers StartStepAgent menu recovery on candidate step cadence
    ag.gemma.frozen = 4
    ag.steps = 9
    monkeypatch.setattr(ag.gemma, "step", lambda o, t: (_ for _ in ()).throw(AssertionError("should trigger start fallback")))
    act = ag.step(_obs(17.0, alt_menu_im), tools)
    assert ag.previous in {c.label for c in ag.candidates}
    assert act is not None

    # Once a BIG_CHANGE transitions to live play, coach_menu_t and tries clear cleanly
    monkeypatch.undo()
    ag.gemma.prev_small = oc._small(Image.open(io.BytesIO(menu_im)).convert("RGB"))
    ag.gemma.frames.append((16.0, menu_im))
    ag.gemma.steps = 5
    ag.on_menu = False
    ag.gemma.step(_obs(17.4, play_im), tools)
    assert ag.gemma.coach_menu_t is None and ag.gemma.coach_menu_tries == 0


def test_v125_unparseable_actor_recovers_without_skip(monkeypatch):
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    ag._new_game()
    play_jpg = _solid_jpeg((30, 80, 140), (140, 140, 180, 180, (255, 220, 60)))
    tools = _tools()
    ag.prev_small = oc._small(Image.open(io.BytesIO(play_jpg)).convert("RGB"))
    ag.last_elapsed = 4.0
    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.MANAGER, "coach_ready", lambda: False)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "I should explore the screen now")

    # 1) When frozen < 3 with no _last_good(), unparseable reply does NOT inject noisy UNSTICK
    ag.frozen = 1
    act = ag.step(_obs(4.2, play_jpg), tools)
    assert ag.mode == "act" and act.tool == "skip"

    # 2) When frozen >= 3 with coach_act_ops present, empty parse recovers via coach-act
    ag.frozen = 3
    ag.coach_act_ops = oc.parse_program("tap Space")
    act2 = ag.step(_obs(4.4, play_jpg), tools)
    assert ag.mode == "coach-act" and act2.tool != "skip"

    # 3) Explicit wait/skip from Actor still compiles cleanly to wait 300 in act mode
    ag.frozen = 1
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "skip")
    ag.step(_obs(4.6, play_jpg), tools)
    assert ag.mode == "act" and "wait 300" in ag.last_action


def test_v127_bare_mouse_hold_parses():
    from gga_agent import core_engine as oc

    ops = oc.parse_program("Mouse 504 505")
    assert ops and ops[0]["op"] == "hold" and ops[0]["buttons"] == ["left"] and ops[0]["xy"] == (504, 505)


def test_v126_restarted_after_game_over_is_live():
    from gga_agent import core_engine as oc

    assert not oc._screen_is_menu("Game restarted after GAME OVER (score was 0).")
    assert oc._screen_is_menu("GAME OVER screen — click Retry.")


def test_v126_stuck_repeat_triggers_coach_act_with_ambient_motion(monkeypatch):
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    ag._new_game()
    play_jpg = _solid_jpeg((30, 80, 140), (140, 140, 180, 180, (255, 220, 60)))
    tools = _tools()
    ag.prev_small = oc._small(Image.open(io.BytesIO(play_jpg)).convert("RGB"))
    ag.last_elapsed = 8.0
    ag.coach_act_ops = oc.parse_program("hold Mouse 580 540 400")
    ag.coach_act = oc.fmt_program(ag.coach_act_ops)
    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.MANAGER, "coach_ready", lambda: False)
    monkeypatch.setattr(oc.BACKGROUND_COACH, "available", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "click 499 485")
    ag.frozen = 0
    # 6 repeated stuck clicks with 0.035 ambient shimmer (above _looping's 0.02, below 0.06) trigger coach-act once
    for k in range(6):
        ag.log.append({"t": 4.0 + k * 0.4, "cmd": "click 499 485", "ops": oc.parse_program("click 499 485"), "change": 0.035})
    ag.step(_obs(8.2, play_jpg), tools)
    assert ag.mode == "coach-act"
    assert "hold Mouse 580 540 400" in ag.last_action


def test_v128_idle_wait_controller_exits_after_threshold():
    from gga_agent import core_engine as oc
    from gga.protocol import tools as proto_tools

    ag = oc.QwenAgent()
    ag._new_game()
    im_a = Image.open(io.BytesIO(_solid_jpeg((30, 50, 90), (20, 20, 40, 40, (240, 200, 40))))).convert("RGB")
    im_b = Image.open(io.BytesIO(_solid_jpeg((30, 50, 90), (28, 20, 48, 40, (240, 200, 40))))).convert("RGB")
    fn, err = oc.ctl_compile("def control(s):\n    return 'wait 100'")
    assert err == "" and fn is not None
    ag.ctl = oc.Controller(fn, "def control(s):\n    return 'wait 100'", 1.0)
    ag.ctl_cur = oc.ctl_view(im_a)
    ag.ctl_prev = oc.ctl_view(im_b)

    for k in range(oc.CTL_IDLE_WAIT - 1):
        frame = im_a if k % 2 == 0 else im_b
        res = ag._ctl_step(frame, 1.2 + k * 0.2, 0.02, "", 160, 120, "k")
        assert res is not None and ag.ctl.on

    # On the CTL_IDLE_WAIT-th wait-only call, controller stops cleanly even with moving pixels and delta >= stag_eps
    frame = im_a if (oc.CTL_IDLE_WAIT - 1) % 2 == 0 else im_b
    res_stop = ag._ctl_step(frame, 1.2 + oc.CTL_IDLE_WAIT * 0.2, 0.02, "", 160, 120, "k")
    assert res_stop is None and not ag.ctl.on and ag.ctl.stopped == "idle wait controller"


def test_v129_coach_think_pad_caps_first_pass_preserves_fallback(monkeypatch):
    from PIL import Image
    from gga_agent import core_engine as oc

    backend = oc.FlashNextBackend("http://127.0.0.1:8001", "actor")
    im = Image.new("RGB", (64, 40), (30, 40, 50))
    monkeypatch.setenv("GGA_COACH_THINK_PAD", "350")
    seen = []

    def _fake_post_full(body, timeout):
        seen.append(body)
        if len(seen) == 1:
            return (
                {"finish_reason": "length", "message": {"role": "assistant", "content": "", "reasoning": "x" * 3500}},
                {"prompt_tokens": 500, "completion_tokens": 1150},
            )
        return (
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "SCREEN: Live\nSCORE: 1\nLEARNED: - ok\nPLAN: - go\nMODE: live\nACT: tap Space\nCODE:"},
            },
            {"prompt_tokens": 1600, "completion_tokens": 45},
        )

    monkeypatch.setattr(backend, "_post_full", _fake_post_full)
    convo = oc.CoachConvo()
    out = backend._converse(convo, "sys", [im], "obs", "SCREEN:", 1000, budget=800)
    assert "SCREEN: Live" in out
    assert seen[0]["max_tokens"] == 1150
    assert seen[1]["max_tokens"] == 1000

    # Unbudgeted Turn 2+ keeps full COACH_THINK + max_new headroom
    seen.clear()
    convo2 = oc.CoachConvo()
    backend._converse(convo2, "sys", [im], "obs", "SCREEN:", 1000, budget=None)
    assert seen[0]["max_tokens"] == oc.COACH_THINK + 1000


def test_v133_fresh_coach_act_breaks_live_actor_loop_once(monkeypatch):
    from gga_agent import core_engine as oc

    ag = oc.QwenAgent()
    tools = _tools()
    f0 = _solid_jpeg((40, 80, 120), (40, 40, 120, 120, (220, 200, 40)))
    f1 = _solid_jpeg((40, 80, 120), (140, 40, 220, 120, (220, 200, 40)))

    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.MANAGER, "coach_ready", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **kw: "click 499 485")

    # First step initializes game state; then seed 4 identical non-wait loop entries with >0.06 screen change
    ag.step(_obs(5.0, f0), tools)
    loop_ops = oc.parse_program("click 499 485")
    for i in range(4):
        ag.log.append({"t": 1.0 + i, "cmd": "click 499 485", "change": 0.12, "active": 0.12, "key": "k", "ops": loop_ops, "commit": 0.0})
    ag.frozen = 0
    ag.last_elapsed = 5.2
    # Wait-only Coach ACT must NOT set coach_act_fresh
    ag._read_advice("SCREEN: Live\nSCORE: 0\nLEARNED: ok\nPLAN: wait\nMODE: live\nACT: wait 200", 5.2, allow_actions=True)
    assert ag.coach_act_fresh is False

    # Actionable fresh Coach ACT breaks the repeated Actor loop ONCE, then clears coach_act_fresh
    ag._read_advice("SCREEN: Live\nSCORE: 0\nLEARNED: hold\nPLAN: hold\nMODE: live\nACT: hold Mouse 558 535 500; wait 100", 5.2, allow_actions=True)
    assert ag.coach_act_fresh is True

    ag.step(_obs(5.4, f1), tools)
    assert ag.mode == "coach-act"
    assert "hold Mouse 558 535 500" in ag.last_action
    assert ag.coach_act_fresh is False

    # Second pass after coach_act_fresh cleared stays in normal Actor mode
    for i in range(4):
        ag.log.append({"t": 6.0 + i, "cmd": "click 499 485", "change": 0.12, "active": 0.12, "key": "k", "ops": loop_ops, "commit": 0.0})
    ag.frozen = 0
    ag.step(_obs(10.0, f0), tools)
    assert ag.mode == "act"


def test_v134_looks_tracking_and_controller_integration(monkeypatch):
    import io
    import numpy as np
    from PIL import Image, ImageDraw
    from gga_agent import core_engine as oc
    from gga_agent.looks import look_names, look_view, looks_prompt

    # 1) Prompt stays untouched when GGA_LOOKS=0; injects OBJECTS / s.see / s.all when enabled
    assert "s.see('player')" not in oc.SYSTEM_PLAN
    lp = looks_prompt(oc.SYSTEM_PLAN)
    assert "s.see('player')" in lp and "s.all('enemy')" in lp and "\nOBJECTS:" in lp

    # 2) Box parser handles corners, brackets, and multiple entries
    parsed = look_names("player 590 640 650 700; enemy [300, 180, 340, 230]")
    assert parsed["player"] == (620.0, 670.0, 60, 60)
    assert parsed["enemy"] == (320.0, 205.0, 40, 50)

    def _make_scene(px, py, foes):
        im = Image.new("RGB", (320, 200), (24, 30, 46))
        d = ImageDraw.Draw(im)
        # Distinctive two-tone player sprite
        d.rectangle([px - 10, py - 10, px + 10, py + 10], fill=(40, 210, 240))
        d.rectangle([px - 4, py - 4, px + 4, py + 4], fill=(250, 240, 60))
        for fx, fy in foes:
            d.ellipse([fx - 8, fy - 8, fx + 8, fy + 8], fill=(230, 50, 60))
            d.rectangle([fx - 2, fy - 2, fx + 2, fy + 2], fill=(255, 220, 220))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), im

    # 3) End-to-end QwenAgent + Controller with GGA_LOOKS=1
    monkeypatch.setenv("GGA_LOOKS", "1")
    ag = oc.QwenAgent()
    tools = _tools()
    f0_jpg, f0_im = _make_scene(100, 100, [(220, 60), (250, 140)])
    f1_jpg, _ = _make_scene(116, 100, [(204, 60), (250, 140)])
    f2_jpg, _ = _make_scene(132, 100, [(188, 60), (250, 140)])

    ag.looks.update(look_view(f0_im), 1.0)
    ag.look_req = ag.looks.snapshot()
    ag.last_elapsed = 1.0
    # Box on 0-999 grid for player at (100,100) in 320x200 => (312, 500), foe1 at (220,60) => (688, 300)
    ag._look_advice("OBJECTS: player 278 445 347 555; enemy 659 255 716 345\nCODE: none")
    assert "player" in ag.looks.items and "enemy" in ag.looks.items

    # Track across two motion steps and verify s.see(), s.all(), and velocity-aware s.lead()
    ag.looks.update(look_view(Image.open(io.BytesIO(f1_jpg))), 1.2)
    p1 = ag.looks.get("player")
    assert p1 and abs(p1[0][0] - 362) <= 25 and abs(p1[0][1] - 500) <= 25
    ag.looks.update(look_view(Image.open(io.BytesIO(f2_jpg))), 1.4)
    all_foes = ag.looks.get("enemy", every=True)
    assert len(all_foes) == 2

    state = oc.CtlState(oc.ctl_view(Image.open(io.BytesIO(f2_jpg))), oc.ctl_view(Image.open(io.BytesIO(f1_jpg))), {}, 1.4, 3, "", ag.ctl_track)
    player_blob = state.see("player")
    assert player_blob is not None and abs(player_blob.x - 412) <= 30
    assert player_blob._vel[0] > 50
    lead_pt = state.lead(player_blob, 0.2)
    assert lead_pt.x > player_blob.x

    # Unknown name raises clear KeyError referencing OBJECTS
    try:
        state.see("missing_item")
        raise AssertionError("expected KeyError")
    except KeyError as e:
        assert "OBJECTS" in str(e)

    # Compile and execute controller using s.see() + s.all() + s.lead()
    src = (
        "def control(s):\n"
        "    p = s.see('player')\n"
        "    foes = s.all('enemy')\n"
        "    if not p or not foes:\n"
        "        return 'wait 100'\n"
        "    f = s.nearest(foes, p.x, p.y)\n"
        "    lx, ly = s.lead(f, 0.2)\n"
        "    return f'hold Space+Mouse {int(lx)} {int(ly)}'\n"
    )
    fn, err = oc.ctl_compile(src)
    assert err == "" and fn is not None
    cmd = fn(state)
    assert cmd.startswith("hold Space+Mouse ")

    # Scene change clears stale position while keeping learned appearance
    ag.looks.on_scene_change()
    assert ag.looks.pos == {} and "player" in ag.looks.items
    f_jump_jpg, _ = _make_scene(260, 150, [(60, 50)])
    ag.looks.update(look_view(Image.open(io.BytesIO(f_jump_jpg))), 2.0)
    pj = ag.looks.get("player")
    assert pj and abs(pj[0][0] - 812) <= 35 and abs(pj[0][1] - 750) <= 35


def test_v135_lab_analyze_replay_and_install(monkeypatch):
    import io
    from concurrent.futures import Future
    import numpy as np
    from PIL import Image, ImageDraw
    from gga_agent import core_engine as oc
    from gga_agent.lab import LabResult, build_lab_system_prompt, replay_controller, run_analyze, run_lab_round
    from gga_agent.looks import Looks, look_view

    def _frame_im(px, py):
        im = Image.new("RGB", (320, 200), (18, 22, 34))
        d = ImageDraw.Draw(im)
        d.rectangle([px - 10, py - 10, px + 10, py + 10], fill=(40, 220, 240))
        d.rectangle([px - 4, py - 4, px + 4, py + 4], fill=(250, 240, 60))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return buf.getvalue(), im

    rec = []
    views = []
    for i in range(30):
        t = 1.0 + 0.2 * i
        _, im = _frame_im(60 + i * 4, 100)
        rec.append((t, oc.ctl_view(im).astype(np.uint8), "hold ArrowRight"))
        views.append((t, look_view(im)))

    lk = Looks()
    for t, v in views[:3]:
        lk.update(v, t)
    snap = lk.snapshot()
    lk.learn("player", snap, (200, 500, 60, 100))

    # 1) Sandboxed analyze: helpers work and unsafe AST is rejected
    out_ok = run_analyze(
        "print('n=', n)\n"
        "print('col=', colours(-1)[:40])\n"
        "print('b=', len(blobs((40, 220, 240), tol=40)))\n"
        "print('m=', len(moving(-1, tol=20)))\n"
        "print('pth=', len(path((40, 220, 240), tol=40)))\n"
        "print('tr=', len(track('player')))\n",
        rec,
        views,
        lk,
        safe_builtins=oc._SAFE_BUILTINS,
        bad_names=oc._BAD_NAMES,
        bad_nodes=oc._BAD_NODES,
        math_names=oc._MATH_NAMES,
        limited_fn=oc._limited,
        ctl_file=oc._CTL_FILE,
        ctl_blobs_fn=oc.ctl_blobs,
        ctl_palette_fn=oc.ctl_palette,
        ctl_motion_mask_fn=oc.ctl_motion_mask,
    )
    assert "n= 30" in out_ok and "b=" in out_ok and "pth= 30" in out_ok and "tr= 30" in out_ok
    lab_sys = build_lab_system_prompt(oc.COMMANDS, oc.CTL_COACH)
    assert "s.me()" in lab_sys and "s.find(" in lab_sys and "hold KEYS+Mouse" in lab_sys
    out_imp = run_analyze(
        "import os\nprint(1)",
        rec,
        views,
        lk,
        safe_builtins=oc._SAFE_BUILTINS,
        bad_names=oc._BAD_NAMES,
        bad_nodes=oc._BAD_NODES,
        math_names=oc._MATH_NAMES,
        limited_fn=oc._limited,
        ctl_file=oc._CTL_FILE,
        ctl_blobs_fn=oc.ctl_blobs,
        ctl_palette_fn=oc.ctl_palette,
        ctl_motion_mask_fn=oc.ctl_motion_mask,
    )
    assert "Import" in out_imp and "not allowed" in out_imp
    out_priv = run_analyze(
        "print(np.__name__)",
        rec,
        views,
        lk,
        safe_builtins=oc._SAFE_BUILTINS,
        bad_names=oc._BAD_NAMES,
        bad_nodes=oc._BAD_NODES,
        math_names=oc._MATH_NAMES,
        limited_fn=oc._limited,
        ctl_file=oc._CTL_FILE,
        ctl_blobs_fn=oc.ctl_blobs,
        ctl_palette_fn=oc.ctl_palette,
        ctl_motion_mask_fn=oc.ctl_motion_mask,
    )
    assert "not allowed" in out_priv

    # 2) Replay: active controller passes, idle/error controllers are rejected
    good_code = (
        "def control(s):\n"
        "    p = s.see('player')\n"
        "    return 'hold ArrowRight' if (p and p.x < 900) else 'hold ArrowLeft'\n"
    )
    ok_good, rep_good, _, fn_good = replay_controller(
        good_code,
        rec,
        views,
        lk,
        ctl_source_fn=oc.ctl_source,
        ctl_compile_fn=oc.ctl_compile,
        controller_cls=oc.Controller,
        tracker_cls=oc.CtlTracker,
        parse_program_fn=oc.parse_program,
    )
    assert ok_good and fn_good is not None and "PASS:" in rep_good

    ok_idle, rep_idle, _, _ = replay_controller(
        "def control(s):\n    return ''\n",
        rec,
        views,
        lk,
        ctl_source_fn=oc.ctl_source,
        ctl_compile_fn=oc.ctl_compile,
        controller_cls=oc.Controller,
        tracker_cls=oc.CtlTracker,
        parse_program_fn=oc.parse_program,
    )
    assert not ok_idle and "REJECTED" in rep_idle

    ok_err, rep_err, _, _ = replay_controller(
        "def control(s):\n    return 1 / 0\n",
        rec,
        views,
        lk,
        ctl_source_fn=oc.ctl_source,
        ctl_compile_fn=oc.ctl_compile,
        controller_cls=oc.Controller,
        tracker_cls=oc.CtlTracker,
        parse_program_fn=oc.parse_program,
    )
    assert not ok_err and "failing calls" in rep_err

    # 3) Multi-turn run_lab_round: analyze -> OBJECTS + control -> SUBMIT
    turns = iter([
        ("```analyze\nprint('frames=', n)\n```", ""),
        ("OBJECTS: hero 150 430 230 570\n```control\n" + good_code + "```", ""),
        ("SUBMIT: verified active controller", ""),
    ])
    seen_feedback = []

    def _fake_chat(url, model, messages):
        if len(messages) > 2:
            seen_feedback.append(messages[-1]["content"])
        return next(turns)

    engine_ops = {
        "safe_builtins": oc._SAFE_BUILTINS,
        "bad_names": oc._BAD_NAMES,
        "bad_nodes": oc._BAD_NODES,
        "math_names": oc._MATH_NAMES,
        "limited_fn": oc._limited,
        "ctl_file": oc._CTL_FILE,
        "ctl_blobs_fn": oc.ctl_blobs,
        "ctl_palette_fn": oc.ctl_palette,
        "ctl_motion_mask_fn": oc.ctl_motion_mask,
        "ctl_source_fn": oc.ctl_source,
        "ctl_compile_fn": oc.ctl_compile,
        "controller_cls": oc.Controller,
        "tracker_cls": oc.CtlTracker,
        "parse_program_fn": oc.parse_program,
    }
    res = run_lab_round(
        epoch=3,
        started_t=10.0,
        url="http://127.0.0.1:0",
        model="mock",
        brief_text="test brief",
        images_data_urls=[],
        rec=rec,
        views=views,
        lk_src=lk,
        look_snap=snap,
        engine_ops=engine_ops,
        chat_fn=_fake_chat,
    )
    assert res is not None and res.ok and res.epoch == 3 and "hero" in res.boxes
    assert any("frames= 30" in fb for fb in seen_feedback)
    assert any("PASS:" in fb for fb in seen_feedback)

    # 4) QwenAgent installs matching-epoch LabResult and ignores wrong-epoch / stale ones
    monkeypatch.setenv("GGA_LOOKS", "1")
    monkeypatch.setenv("GGA_LAB", "1")
    monkeypatch.setenv("GGA_LAB_STALL_S", "10.0")
    monkeypatch.setattr(oc.MANAGER, "ready", lambda: True)
    monkeypatch.setattr(oc.MANAGER, "coach_ready", lambda: False)
    monkeypatch.setattr(oc.MANAGER, "generate", lambda *a, **k: "wait 100")

    ag = oc.QwenAgent()
    tools = _tools()
    jpg, _ = _frame_im(100, 100)
    ag._step(_obs(12.0, jpg), tools)
    ep0 = ag.lab_epoch
    assert ep0 == 1

    # Wrong epoch result must be ignored
    f_bad = Future()
    f_bad.set_result(LabResult(epoch=99, started_t=12.0, src=good_code, fn=fn_good, boxes={}, report="ok", turns=2, ok=True))
    ag.lab_future = f_bad
    ag._step(_obs(12.5, jpg), tools)
    assert ag.ctl is None

    # Stale result must be ignored
    f_stale = Future()
    f_stale.set_result(LabResult(epoch=ep0, started_t=0.0, src=good_code, fn=fn_good, boxes={}, report="ok", turns=2, ok=True))
    ag.lab_future = f_stale
    ag._step(_obs(100.0, jpg), tools)
    assert ag.ctl is None

    # Fresh matching-epoch result installs cleanly (box matches sprite at 100,100 in 320x200 -> 312,500)
    f_good = Future()
    f_good.set_result(LabResult(epoch=ag.lab_epoch, started_t=99.0, src=good_code, fn=fn_good, boxes={"hero": (312.0, 500.0, 64, 100)}, report="PASS", turns=2, ok=True))
    ag.lab_future = f_good
    ag.lab_look_snap = ag.looks.snapshot()
    ag._step(_obs(100.5, jpg), tools)
    assert ag.ctl is not None and ag.ctl.src == good_code and ag.lab_ctl_set_t == 100.5
    assert "hero" in ag.looks.items


def test_v136_forecast_visual_verification_and_followup(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from gga_agent import core_engine as oc
    from gga_agent.forecast import ForecastTracker, is_board_task, parse_expect

    # 1) Pure generalist board/card classifier
    assert is_board_task({"description": "Turn-based card puzzle on a grid.", "controls": "mouse click"})
    assert not is_board_task({"description": "Real-time racing game.", "controls": "Arrow keys"})
    assert not is_board_task({"description": "Board with aiming shots and physics.", "controls": "mouse"})

    # 2) EXPECT parser
    parsed = parse_expect("SCREEN: board\nACT: click 200 300\nEXPECT: 200 300 | click 700 700\nCODE: none", oc.parse_program)
    assert parsed is not None and parsed[0] == (200, 300) and len(parsed[1]) == 1 and parsed[1][0]["op"] == "click"
    assert parse_expect("EXPECT: 200 300 | none", oc.parse_program) == ((200, 300), [])
    assert parse_expect("EXPECT: 1200 300 | none", oc.parse_program) is None

    # 3) Matching local change + untouched independent follow-up runs once
    monkeypatch.setenv("GGA_FORECAST", "1")
    ft = ForecastTracker()
    aug = ft.maybe_augment_prompt(
        "SYS",
        {"description": "Tile board puzzle", "controls": "click"},
        turn_hold=True,
        turn_still=4,
        ctl_on=False,
    )
    assert "EXPECT:" in aug
    act_ops = oc.parse_program("ACT: click 200 300")
    ft.read_advice(
        "EXPECT: 200 300 | click 750 750",
        allow_actions=True,
        turn_hold=True,
        turn_ops=act_ops,
        turn_still=4,
        parse_program_fn=oc.parse_program,
    )
    before = np.full((100, 100, 3), 20, dtype=np.uint8)
    ft.on_send(mode="turn", tool="click", ops=act_ops, vnow=before, box=None, el=5.0)
    ft.observe_receipt({"ok": True, "tool": "click", "frame": 10}, turn_hold=True)

    after = before.copy()
    after[26:35, 16:25] = 240  # local change around (200, 300)
    extra, tag = ft.verify(
        obs=SimpleNamespace(frame=15, program=[]),
        after=after,
        box=None,
        el=6.5,
        turn_hold=True,
        turn_still=4,
        turn_live=0.0,
        ctl_on=False,
    )
    assert tag == "followup" and extra is not None and extra[0]["xy"] == (750, 750)
    assert "independent move" in ft.pop_feedback(turn_hold=True)

    # 4) Target veto when follow-up spot also changed
    ft.maybe_augment_prompt("SYS", {"description": "Tile board", "controls": "click"}, turn_hold=True, turn_still=4, ctl_on=False)
    ft.read_advice("EXPECT: 200 300 | click 750 750", allow_actions=True, turn_hold=True, turn_ops=act_ops, turn_still=4, parse_program_fn=oc.parse_program)
    ft.on_send(mode="turn", tool="click", ops=act_ops, vnow=before, box=None, el=8.0)
    ft.observe_receipt({"ok": True, "tool": "click", "frame": 20}, turn_hold=True)
    after_both = after.copy()
    after_both[72:80, 72:80] = 230
    extra2, tag2 = ft.verify(
        obs=SimpleNamespace(frame=25, program=[]),
        after=after_both,
        box=None,
        el=9.5,
        turn_hold=True,
        turn_still=4,
        turn_live=0.0,
        ctl_on=False,
    )
    assert extra2 is None and tag2 == "target_veto"

    # 5) Miss when predicted region stays unchanged
    ft.maybe_augment_prompt("SYS", {"description": "Card board", "controls": "click"}, turn_hold=True, turn_still=4, ctl_on=False)
    ft.read_advice("EXPECT: 200 300 | click 750 750", allow_actions=True, turn_hold=True, turn_ops=act_ops, turn_still=4, parse_program_fn=oc.parse_program)
    ft.on_send(mode="turn", tool="click", ops=act_ops, vnow=before, box=None, el=11.0)
    ft.observe_receipt({"ok": True, "tool": "click", "frame": 30}, turn_hold=True)
    extra3, tag3 = ft.verify(
        obs=SimpleNamespace(frame=35, program=[]),
        after=before.copy(),
        box=None,
        el=12.5,
        turn_hold=True,
        turn_still=4,
        turn_live=0.0,
        ctl_on=False,
    )
    assert extra3 is None and tag3 == "miss"
    assert "no clear lasting change" in ft.pop_feedback(turn_hold=True)


def test_v138_flight_pilot_vertical_and_horizontal(monkeypatch):
    from types import SimpleNamespace
    from PIL import Image, ImageDraw
    from gga_agent.flight import FlightMemory, flight_controls

    # 1) Classifier detects vertical & horizontal fixed-direction shooters and rejects rotating/mouse-aim
    v_bind = flight_controls({"description": "A vertical bullet hell spacecraft shooter.", "controls": "Arrow keys move, Space fires laser."})
    assert v_bind == (False, "Space", ("ArrowLeft", "ArrowRight"), None)
    h_bind = flight_controls({"description": "Horizontal side-scrolling starfighter shooter.", "controls": "WASD move, Space to shoot, tap b to bomb."})
    assert h_bind == (True, "Space", ("w", "s"), "b")
    assert flight_controls({"description": "Shooter game.", "controls": "Left/Right rotate, Up thrust, Space fire."}) is None
    assert flight_controls({"description": "Top-down arena shooter.", "controls": "WASD move, mouse to aim, Space shoot."}) is None

    # 2) Vertical pilot detects bright ship and returns Space + steering avoiding close obstacle
    fm = FlightMemory(v_bind)
    im = Image.new("RGB", (320, 240), (10, 12, 24))
    d = ImageDraw.Draw(im)
    # Ship near center-bottom
    d.rectangle([152, 188, 168, 204], fill=(245, 245, 250))
    # Threat directly above ship's current lane
    d.ellipse([148, 145, 172, 169], fill=(255, 210, 180))
    obs = SimpleNamespace(elapsed_s=1.0, frame=10, program=[], info={"grid_frames": 4})
    cmd = fm.decide(im, obs)
    assert cmd is not None and "Space" in cmd
    assert fm.stats["ship"] is not None

    # 3) Horizontal pilot works with rotated view and reports ship detection
    fm_h = FlightMemory(h_bind)
    im_h = Image.new("RGB", (320, 240), (8, 10, 20))
    dh = ImageDraw.Draw(im_h)
    dh.rectangle([42, 112, 58, 128], fill=(245, 245, 250))
    dh.ellipse([130, 108, 152, 130], fill=(255, 190, 170))
    cmd_h = fm_h.decide(im_h, obs)
    assert cmd_h is not None and "Space" in cmd_h
    assert fm_h.stats["ship"] is not None


def test_v139_live_screen_resume_and_wayfinder():
    import numpy as np
    from PIL import Image, ImageDraw
    from gga_agent import core_engine as oc
    from gga_agent.wayfinder import Wayfinder, grid_pitch, navigable, played_direction

    # 1) LIVE_SCREEN_RE prevents false menu hijack on past-pause resume notes
    assert not oc.coach_reads_menu("SCREEN: Game resumed earlier (score climbed 145->467) after paused text.")
    assert not oc.coach_reads_menu("SCREEN: Back in action, title overlay gone.")
    assert oc.coach_reads_menu("SCREEN: Pause menu waiting for Space.")

    # 2) Wayfinder classifier & receipt direction attribution
    assert navigable({"description": "Navigate a tile maze to collect gems.", "controls": "Tap Arrow keys to step one tile."})
    assert not navigable({"description": "First-person dungeon maze.", "controls": "Arrow keys turn 90 deg and step forward."})
    assert not navigable({"description": "Action shooter.", "controls": "Arrow keys move, Space shoot."})
    assert played_direction([{"start_frame": 10, "end_frame": 14, "keys": ["ArrowRight"]}], 10, 14) == (1, 0)
    assert played_direction([{"start_frame": 10, "end_frame": 14, "keys": ["ArrowLeft", "ArrowUp"]}], 10, 14) is None

    # 3) FFT grid pitch detection on a 32px checkerboard grid
    pitch = 32
    arr = np.full((256, 256, 3), 24, dtype=np.uint8)
    for y in range(0, 256, pitch):
        arr[y : y + 2, :] = 120
    for x in range(0, 256, pitch):
        arr[:, x : x + 2] = 120
    est = grid_pitch(arr)
    assert est is not None and abs(est - pitch) <= 3

    # 4) Wayfinder identifies moving sprite and steps toward unvisited cell
    def _grid_im(cx, cy):
        im = Image.fromarray(arr.copy())
        d = ImageDraw.Draw(im)
        px, py = cx * pitch + pitch // 2, cy * pitch + pitch // 2
        d.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(240, 200, 50))
        return im

    wf = Wayfinder()
    assert wf.step(_grid_im(3, 3), 1.0, (0, 0)) is not None
    assert wf.pitch is not None and abs(wf.pitch - pitch) <= 3
    wf.step(_grid_im(4, 3), 1.3, (1, 0))
    assert wf.pattern is not None and wf.confidence == 1
    cmd = wf.step(_grid_im(5, 3), 1.6, (1, 0))
    assert cmd in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
    assert wf.confidence >= 2


def test_v141_multiword_key_phrases_and_aliases():
    from gga_agent import core_engine as oc

    ops = oc.parse_program("hold Left Arrow+A+Space 500")
    assert len(ops) == 1 and ops[0]["keys"] == ["ArrowLeft", "a", "Space"] and ops[0]["ms"] == 500

    ops2 = oc.parse_program("hold Left Shift+Right Arrow")
    assert len(ops2) == 1 and ops2[0]["keys"] == ["Shift", "ArrowRight"]

    ops3 = oc.parse_program("tap Page Up 2; tap Space Bar")
    assert len(ops3) == 2 and ops3[0]["key"] == "PageUp" and ops3[0]["n"] == 2 and ops3[1]["key"] == "Space"

    assert oc.norm_key("arrow_left") == "ArrowLeft"
    assert oc.norm_key("space bar") == "Space"


def test_v142_actor_motion_diff_views(monkeypatch):
    import io
    from PIL import Image, ImageDraw
    from gga_agent import core_engine as oc

    def _scene_jpg(x):
        im = Image.new("RGB", (640, 400), (20, 24, 36))
        d = ImageDraw.Draw(im)
        d.rectangle([x, 160, x + 60, 220], fill=(240, 90, 60))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), im

    monkeypatch.setenv("GGA_ACTOR_DIFF", "1")
    ag = oc.QwenAgent()
    j0, _ = _scene_jpg(120)
    j1, im1 = _scene_jpg(260)
    ag.frames.append((1.0, j0))
    ag.frames.append((1.2, j1))

    # Moving scene returns [old_512, diff_512, now_gridded] with explicit caption
    views = ag._actor_views(im1, 1.2, active=0.10, delta=0.05)
    assert len(views) == 3 and ag._actor_diff_active is True
    assert max(views[0].size) <= 512 and max(views[1].size) <= 512
    prompt = ag._act_prompt({"description": "Test", "controls": "arrows"}, 1.2, "", "k", len(views))
    assert "Image 1 is EARLIER" in prompt and "Image 2 highlights pixels" in prompt and "Aim using image 3" in prompt

    # Still scene / scene change falls back to single gridded frame
    views_still = ag._actor_views(im1, 1.2, active=0.0, delta=0.0)
    assert len(views_still) == 1 and ag._actor_diff_active is False
    views_cut = ag._actor_views(im1, 1.2, active=0.5, delta=0.5)
    assert len(views_cut) == 1 and ag._actor_diff_active is False

    # Flag off restores single-frame default
    monkeypatch.setenv("GGA_ACTOR_DIFF", "0")
    views_off = ag._actor_views(im1, 1.2, active=0.10, delta=0.05)
    assert len(views_off) == 1 and ag._actor_diff_active is False


def test_v143_pointer_aids_change_bbox_and_strict_flash(monkeypatch):
    import numpy as np
    from PIL import Image
    from gga_agent import core_engine as oc

    # 1) Change bbox reports localized motion and skips full-screen cuts
    a = np.full((64, 64, 3), 0.1, dtype=np.float32)
    b = a.copy()
    b[16:28, 32:44] = 0.8
    bbox = oc._compute_change_bbox_999(a, b)
    assert bbox.startswith("x ") and " y " in bbox
    assert oc._compute_change_bbox_999(a, np.full_like(a, 0.9)) == ""

    # 2) Pointer aids draw cyan crosshair + yellow drag arrow on a copy without mutating input
    im = Image.new("RGB", (320, 200), (16, 20, 28))
    out = oc._draw_pointer_aids(im, pointer_999=(500, 500), last_drag_999=((200, 300), (500, 500)))
    assert out is not im and np.asarray(im).max() == 28 and np.asarray(out).max() >= 225

    # 3) Strict two-observation flash recovery
    monkeypatch.setenv("GGA_FLASH_STRICT", "1")
    ag = oc.QwenAgent()
    fn, _ = oc.ctl_compile("def control(s):\n    return 'wait 100'\n")
    ctl = oc.Controller(fn, "def control(s):\n    return 'wait 100'\n", 1.0)
    ctl.n = 5
    ag.ctl = ctl
    anchor = np.full((60, 60, 3), 40, dtype=np.int16)
    ag.ctl_cur = anchor.copy()

    # Step 1: flash interrupts active controller -> captures probe
    assert ag._check_flash_strict(2.0, delta=0.5, refused="") is False
    ctl.on = False
    ctl.stopped = "scene change"
    ctl.stop_t = 2.0

    # Step 2: white flash frame does not confirm
    ag.ctl_vnow = np.full((60, 60, 3), 240, dtype=np.int16)
    assert ag._check_flash_strict(2.2, delta=0.5, refused="") is False

    # Step 3: first matching frame records timestamp (does not resume yet)
    ag.ctl_vnow = anchor.copy()
    assert ag._check_flash_strict(2.4, delta=0.05, refused="") is False
    assert ctl.on is False

    # Step 4: second matching frame confirms and resumes controller
    assert ag._check_flash_strict(2.6, delta=0.02, refused="") is True
    assert ctl.on is True





















