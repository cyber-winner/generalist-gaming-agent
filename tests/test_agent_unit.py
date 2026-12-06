"""Unit tests for protocol safety, lifecycle boundaries, perception, and Agent contract."""
from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "competition"))
sys.path.insert(0, str(ROOT / "src"))

from gga.protocol import Action, Observation, tools, validate  # noqa: E402
from gga_agent.agent import Agent  # noqa: E402
from gga_agent.vlm_client import resolve_pct_params  # noqa: E402


def _make_jpeg(w: int = 320, h: int = 240, rect: tuple[int, int, int, int] | None = None) -> bytes:
    img = Image.new("RGB", (w, h), (20, 30, 45))
    if rect is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle(rect, fill=(240, 200, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_agent_step_protocol_and_boundaries() -> None:
    ag = Agent()
    w, h = 640, 480
    t_specs = tools(w, h)
    info = {
        "description": "Collect coins and avoid spikes.",
        "controls": "Use WASD or Arrow keys to move, Space to jump, mouse click to shoot.",
        "remaining_s": 599.8,
        "width": w,
        "height": h,
        "fps": 20,
        "grid_frames": 4,
    }

    # Game 1, turn 1
    obs1 = Observation(
        image=_make_jpeg(w, h, (260, 200, 380, 260)),
        elapsed_s=0.2,
        info=info,
        frames=[],
        last_action={},
    )
    act1 = ag.step(obs1, t_specs)
    validate(act1.tool, act1.params, w, h)
    assert ag.lifecycle.game_count == 1

    # Game 1, reload dropped mid-episode
    obs2 = Observation(
        image=_make_jpeg(w, h, (100, 100, 140, 140)),
        elapsed_s=5.4,
        info=info,
        frames=[],
        last_action={"ok": True, "dropped": [{"tool": "sequence", "code": "reload", "reason": "nav"}]},
    )
    act2 = ag.step(obs2, t_specs)
    validate(act2.tool, act2.params, w, h)
    assert ag.lifecycle.state is not None
    assert ag.lifecycle.state.restarts == 1

    # Game 1 -> Game 2 transition (elapsed_s drops)
    obs3 = Observation(
        image=_make_jpeg(w, h, (10, 10, 50, 50)),
        elapsed_s=0.2,
        info={**info, "controls": "Arrow keys only"},
        frames=[],
        last_action={},
    )
    act3 = ag.step(obs3, t_specs)
    validate(act3.tool, act3.params, w, h)
    assert ag.lifecycle.game_count == 2
    assert ag.lifecycle.state.restarts == 0

    # Edge case: previous game ended at first observation, next starts at exact same elapsed_s with last_action={}
    obs4 = Observation(
        image=_make_jpeg(w, h),
        elapsed_s=0.2,
        info=info,
        frames=[],
        last_action={},
    )
    act4 = ag.step(obs4, t_specs)
    validate(act4.tool, act4.params, w, h)
    assert ag.lifecycle.game_count == 3


def test_resolve_pct_params_clamping() -> None:
    p = resolve_pct_params(
        {
            "steps": [
                {"x_pct": 50, "y_pct": 50, "buttons": ["left"], "duration_ms": 200},
                {"x_pct": 120, "y_pct": -5, "duration_ms": 0},
            ]
        },
        width=800,
        height=600,
    )
    assert p["steps"][0]["x"] == 400
    assert p["steps"][0]["y"] == 299 or p["steps"][0]["y"] == 300
    validate("sequence", {
        "steps": [
            {"x": max(0, min(799, s["x"])), "y": max(0, min(599, s["y"])), **{k: v for k, v in s.items() if k not in ("x", "y")}}
            for s in p["steps"]
        ]
    }, 800, 600)


def test_perception_static_and_salient_targets() -> None:
    from gga_agent.perception import annotate_grid_jpeg, compute_visual_metrics, find_salient_targets

    f1 = _make_jpeg(640, 480, (280, 210, 360, 260))
    f2 = _make_jpeg(640, 480, (280, 210, 360, 260))
    f3 = _make_jpeg(640, 480, (20, 20, 120, 120))

    m1, v1 = compute_visual_metrics(f1, [], None, None)
    assert m1.is_static is False
    m2, v2 = compute_visual_metrics(f2, [(0.1, f1), (0.2, f2)], v1, v1)
    assert m2.is_static is True
    m3, _ = compute_visual_metrics(f3, [(0.3, f2), (0.4, f3)], v2, v1)
    assert m3.is_static is False
    assert m3.step_diff > 1.0

    targets = find_salient_targets(f1, 640, 480, max_targets=5)
    assert len(targets) >= 2
    for tx, ty in targets:
        assert 0 <= tx < 640 and 0 <= ty < 480

    grid = annotate_grid_jpeg(f1)
    assert grid[:2] == b"\xff\xd8"


def test_vlm_manager_stale_coach_and_actor_pop() -> None:
    from gga.protocol import Action
    from gga_agent.vlm_client import ActorDecision, CoachAdvice, VLMManager

    vm = VLMManager()
    assert vm.configured is False

    act = Action("click", {"x": 10, "y": 20})
    vm._latest_actor = ActorDecision(act, "hit", game_index=2, elapsed_s=1.0, created_wall_t=1e12, latency_s=0.1)
    assert vm.pop_actor_decision(game_index=1) is None  # wrong game discards cleanly
    vm._latest_actor = ActorDecision(act, "hit", game_index=2, elapsed_s=1.0, created_wall_t=1e12, latency_s=0.1)
    assert vm.pop_actor_decision(game_index=2) is not None

    vm._latest_coach = CoachAdvice("playing", "10", "dodge", "move right", "hold d", game_index=1, elapsed_s=5.0, scene_hash="abc")
    assert vm.pop_coach_advice(game_index=1, cur_elapsed_s=25.0, max_game_lag_s=14.0) is None
    vm._latest_coach = CoachAdvice("playing", "10", "dodge", "move right", "hold d", game_index=1, elapsed_s=15.0, scene_hash="abc")
    assert vm.pop_coach_advice(game_index=1, cur_elapsed_s=20.0, max_game_lag_s=14.0) is not None


def test_agent_with_mock_vlm_server(monkeypatch) -> None:
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    requests_seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"flashnext"}]}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            requests_seen.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            is_coach = "strategic coach" in body["messages"][0]["content"]
            if is_coach:
                content = (
                    "SCREEN: menu with Play button\n"
                    "SCORE: 0\n"
                    "LEARNED: click Play starts game\n"
                    "PLAN: click 500 600\n"
                    "ACT: click 500 600"
                )
            else:
                content = "<think>hmm</think>hold ArrowRight 400; click 500 600"
            self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        monkeypatch.setenv("GGA_VLM_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("GGA_VLM_MODEL", "flashnext")
        ag = Agent()
        w, h = 800, 600
        obs = Observation(
            image=_make_jpeg(w, h, (350, 320, 450, 390)),
            elapsed_s=0.2,
            info={"description": "Shoot enemies", "controls": "Click PLAY, aim with mouse", "remaining_s": 599.8, "width": w, "height": h},
            frames=[],
            last_action={},
        )
        act = ag.step(obs, tools(w, h))
        validate(act.tool, act.params, w, h)
        assert act.tool == "sequence"
        assert act.meta.get("mode") == "vlm_actor"
        assert any(r.get("chat_template_kwargs") == {"enable_thinking": False} for r in requests_seen)
    finally:
        srv.shutdown()
        srv.server_close()


def test_negated_controls_and_click_start_detection() -> None:
    from gga_agent.protocol_utils import controls_require_click_start, extract_candidate_keys

    keys = extract_candidate_keys("W, A, S, D move one cell; Space starts. The arrow keys do nothing.")
    assert "ArrowLeft" not in keys
    assert "ArrowRight" not in keys
    assert "w" in keys and "Space" in keys
    assert controls_require_click_start("Click a mode on the title page (Sopwith Back, or CADET).") is True


def test_coach_min_gap_and_repeat_streak() -> None:
    from gga_agent.vlm_client import parse_actor_reply

    parsed = parse_actor_reply("```dsl\nclick 500 500\n```", 800, 600)
    assert parsed is not None and parsed[1] == "click 500 500"

    ag = Agent()
    obs0 = Observation(
        image=_make_jpeg(800, 600, (100, 100, 200, 200)),
        elapsed_s=0.2,
        info={"description": "Test", "controls": "Arrows", "remaining_s": 599.8, "width": 800, "height": 600},
        frames=[],
        last_action={},
    )
    state, _, _ = ag.lifecycle.update(obs0)
    for _ in range(5):
        state.record_action("vlm:click 500 500")
    cnt, dsl = ag._vlm_repeat_streak(state)
    assert cnt == 5 and dsl == "click 500 500"


def test_cursor_reticle_and_reload_epoch_reset(monkeypatch) -> None:
    import time
    from gga_agent.perception import annotate_grid_999_jpeg
    from gga_agent.vlm_client import ActorDecision, VLMManager

    raw = _make_jpeg(640, 480)
    plain = annotate_grid_999_jpeg(raw)
    with_reticle = annotate_grid_999_jpeg(raw, cursor_xy_999=(500, 500))
    assert plain != with_reticle

    mgr = VLMManager()
    old_t = time.monotonic()
    mgr._latest_actor = ActorDecision(
        action=Action("wait", {"duration_ms": 200}, {}),
        summary="wait 200",
        game_index=1,
        elapsed_s=1.0,
        created_wall_t=old_t,
        latency_s=0.1,
    )
    time.sleep(0.01)
    mgr.reset_epoch()
    assert mgr.pop_actor_decision(game_index=1) is None





def _make_solid_jpeg(rgb: tuple[int, int, int] = (24, 36, 48), size: tuple[int, int] = (160, 120)) -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_static_game_does_not_hijack_vlm_and_never_uses_r_or_escape() -> None:
    import time
    from gga.protocol import Observation, fallback_action
    from gga_agent.agent import Agent

    agent = Agent()
    assert agent.actor_wait_s >= 1.20

    # Verify _opener_or_unstuck_action never emits destructive 'r' or 'Escape' over multiple full cycles
    from gga_agent.lifecycle import GameState

    st = GameState(
        game_index=1,
        description="Turn-based dungeon crawler. Press R to restart.",
        controls="Arrow keys move, Click to inspect",
        width=800,
        height=600,
        candidate_keys=["ArrowUp", "ArrowDown", "Space"],
        uses_mouse=True,
        require_click_start=False,
    )
    img = _make_solid_jpeg((40, 40, 60))
    obs = Observation(
        image=img,
        elapsed_s=0.2,
        info={"description": st.description, "controls": st.controls, "width": 800, "height": 600},
        frames=[(0.2, img)],
    )
    emitted_keys: list[str] = []
    for _ in range(24):
        act = agent._opener_or_unstuck_action(st, obs, {})
        if act.tool == "press_key":
            emitted_keys.append(str((act.params or {}).get("key", "")))
    assert emitted_keys
    assert "r" not in emitted_keys and "R" not in emitted_keys
    assert "Escape" not in emitted_keys

    # Verify static turn-based screen (12 static steps) keeps VLM in control instead of hijacking at static>=8
    agent2 = Agent()
    actions_seq = ["click 300 400", "click 600 400"]

    class _StubVLM:
        configured = True
        total_ok = 10
        total_calls = 10
        last_error = ""
        actor_busy = False
        coach_busy = False

        def __init__(self) -> None:
            self._idx = 0

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, elapsed_s: float) -> None:
            return None

        def trigger_coach(self, **kwargs: object) -> bool:
            return False

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int) -> object:
            from gga_agent.dsl import compile_dsl
            from gga_agent.vlm_client import ActorDecision

            dsl = actions_seq[self._idx % len(actions_seq)]
            self._idx += 1
            act = compile_dsl(dsl, 800, 600) or fallback_action({})
            return ActorDecision(
                action=act,
                summary=dsl,
                game_index=game_index,
                elapsed_s=0.2,
                created_wall_t=0.0,
                latency_s=0.05,
            )

    agent2.vlm = _StubVLM()  # type: ignore[assignment]
    for step_idx in range(1, 13):
        t_obs = Observation(
            image=img,
            elapsed_s=0.2 * step_idx,
            info={"description": "Puzzle grid", "controls": "Mouse click", "width": 800, "height": 600},
            frames=[(0.2 * step_idx, img)],
            last_action={"tool": "sequence", "ok": True} if step_idx > 1 else {},
        )
        reply = agent2.step(t_obs, [])
        assert (reply.meta or {}).get("mode") == "vlm_actor", f"step {step_idx} got {(reply.meta or {}).get('mode')}"


def test_one_tick_delayed_effect_attribution_and_skip_preservation() -> None:
    from gga_agent.lifecycle import GameState

    st = GameState(
        game_index=1,
        description="Test",
        controls="Keys",
        width=800,
        height=600,
        candidate_keys=["ArrowUp"],
        uses_mouse=False,
    )
    # Turn 1 dispatches open:Space (no previous effect)
    st.record_effect(0.2, 0.0, False)
    assert st.effect_log == []
    st.record_action("open:Space")

    # Turn 2 sees frame before open:Space executes; open:Space shifts into active, Turn 2 sends open:Enter
    st.record_effect(0.4, 0.0, False)
    assert st.effect_log == []
    st.record_action("open:Enter")

    # Turn 3 observes open:Space's effect (diff=4.5), shifts open:Enter to active; Turn 3 sends vlm hold
    st.record_effect(0.6, 4.5, False)
    assert st.effect_log[-1] == "0.6s open:Space -> diff=4.5"
    st.record_action("vlm:hold ArrowRight 600")

    # Turn 4 observes open:Enter's effect (diff=14.2), NOT vlm hold; Turn 4 skips while hold runs
    st.record_effect(0.8, 14.2, False)
    assert st.effect_log[-1] == "0.8s open:Enter -> diff=14.2"
    st.record_skip()

    # Turn 5 observes vlm hold first chunk AND skip preserved active label for Turn 6 too
    st.record_effect(1.0, 9.1, False)
    assert st.effect_log[-1] == "1.0s vlm:hold ArrowRight 600 -> diff=9.1"
    st.record_skip()

    st.record_effect(1.2, 8.3, False)
    assert st.effect_log[-1] == "1.2s vlm:hold ArrowRight 600 -> diff=8.3"

    # Refused pending action logs REFUSED immediately alongside prior active diff
    st.record_action("vlm:bad_cmd")
    st.record_effect(1.4, 1.5, True)
    assert st.effect_log[-2] == "1.4s vlm:hold ArrowRight 600 -> diff=1.5"
    assert st.effect_log[-1] == "1.4s vlm:bad_cmd -> REFUSED"


def test_actor_wait_s_waits_for_vlm_instead_of_reflex() -> None:
    import threading
    import time
    from gga.protocol import Observation, fallback_action
    from gga_agent.agent import Agent
    from gga_agent.dsl import compile_dsl
    from gga_agent.vlm_client import ActorDecision

    agent = Agent()
    img1 = _make_solid_jpeg((10, 20, 30))
    img2 = _make_solid_jpeg((80, 120, 180))

    class _DelayedVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False

        def __init__(self) -> None:
            self._dec: ActorDecision | None = None
            self._lock = threading.Lock()

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            with self._lock:
                self._dec = None
                self.actor_busy = False

        def pop_coach_advice(self, game_index: int, elapsed_s: float) -> None:
            return None

        def trigger_coach(self, **kwargs: object) -> bool:
            return False

        def trigger_actor(self, **kwargs: object) -> bool:
            self.actor_busy = True
            gid = int(kwargs.get("game_index", 1))

            def _produce() -> None:
                time.sleep(0.24)
                act = compile_dsl("hold ArrowRight 800", 800, 600) or fallback_action({})
                with self._lock:
                    self._dec = ActorDecision(
                        action=act,
                        summary="hold ArrowRight 800",
                        game_index=gid,
                        elapsed_s=float(kwargs.get("elapsed_s", 0.2)),
                        created_wall_t=time.monotonic(),
                        latency_s=0.24,
                    )
                    self.actor_busy = False

            threading.Thread(target=_produce, daemon=True).start()
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            with self._lock:
                dec = self._dec
                self._dec = None
                return dec

    agent.vlm = _DelayedVLM()  # type: ignore[assignment]
    # Prime turn 1 with static opening then turn 2 with visual motion so vis.is_static is False
    obs1 = Observation(
        image=img1,
        elapsed_s=0.2,
        info={"description": "Arcade", "controls": "Arrow keys", "width": 800, "height": 600},
        frames=[(0.2, img1)],
    )
    r1 = agent.step(obs1, [])
    assert (r1.meta or {}).get("mode") == "vlm_actor"

    obs2 = Observation(
        image=img2,
        elapsed_s=0.4,
        info={"description": "Arcade", "controls": "Arrow keys", "width": 800, "height": 600},
        frames=[(0.4, img2)],
        last_action={"tool": "sequence", "ok": True},
    )
    r2 = agent.step(obs2, [])
    assert (r2.meta or {}).get("mode") == "vlm_actor"


def test_recent_noops_and_event_driven_coach_gating() -> None:
    from gga.protocol import Observation
    from gga_agent.agent import Agent
    from gga_agent.lifecycle import GameState
    from gga_agent.perception import VisualMetrics

    st = GameState(
        game_index=1,
        description="Grid puzzle",
        controls="Click tile",
        width=800,
        height=600,
        candidate_keys=["Space"],
        uses_mouse=True,
    )
    st.record_action("vlm:click 530 430")
    st.record_effect(0.4, 0.0, False)
    st.record_action("vlm:click 580 430")
    st.record_effect(0.6, 0.1, False)  # attributes previous action click 530 430 -> diff=0.1
    st.record_action("vlm:click 530 550")
    st.record_effect(0.8, 0.0, False)  # attributes click 580 430 -> diff=0.0
    assert st.recent_noops == ["click 530 430", "click 580 430"]

    # Meaningful screen progress (>= 2.0) clears stale no-op list.
    st.record_effect(1.0, 4.2, False)
    assert st.recent_noops == []

    # Coach should not stall active turn-based play periodically when allow_periodic=False
    agent = Agent()
    calls: list[list[bytes]] = []

    class _MockVLM:
        configured = True
        coach_busy = False
        actor_busy = False

        def check_ready(self) -> bool:
            return True

        def trigger_coach(self, **kwargs: object) -> bool:
            calls.append(list(kwargs.get("images", [])))  # type: ignore[arg-type]
            return True

    agent.vlm = _MockVLM()  # type: ignore[assignment]
    agent._last_coach_req_s = 0.0
    st.coach_notes = "existing"
    st.turn = 20
    st.noop_streak = 0
    st.static_steps = 0
    img = _make_solid_jpeg((15, 25, 35))
    obs = Observation(
        image=img,
        elapsed_s=25.0,
        info={"description": "Grid", "controls": "Click", "width": 800, "height": 600},
        frames=[(25.0, img)],
        history=[(24.4, img), (24.6, img), (24.8, img)],
    )
    vis_ok = VisualMetrics(step_diff=3.0, intra_diff=0.5, opening_diff=5.0, is_static=False, is_scene_change=False, frame_hash="h1", motion_centroid=None)
    agent._maybe_launch_coach(st, obs, vis_ok, allow_periodic=False)
    assert len(calls) == 0

    # Allowing periodic (e.g. during skip_running) OR scene change triggers Coach with <= 2 images
    agent._maybe_launch_coach(st, obs, vis_ok, allow_periodic=True)
    assert len(calls) == 1
    assert len(calls[0]) <= 2


def test_adaptive_moving_wait_yields_skip_without_blocking_or_reflex() -> None:
    import threading
    import time
    from gga.protocol import Observation, fallback_action
    from gga_agent.agent import Agent
    from gga_agent.dsl import compile_dsl
    from gga_agent.vlm_client import ActorDecision

    agent = Agent()
    agent.actor_moving_wait_s = 0.08
    img1 = _make_solid_jpeg((15, 25, 35))
    img2 = _make_solid_jpeg((120, 180, 220))

    class _SlowMovingVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False

        def __init__(self) -> None:
            self._dec: ActorDecision | None = None

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            self._dec = None
            self.actor_busy = False

        def pop_coach_advice(self, game_index: int, elapsed_s: float) -> None:
            return None

        def trigger_coach(self, **kwargs: object) -> bool:
            return False

        def trigger_actor(self, **kwargs: object) -> bool:
            self.actor_busy = True
            delay = float(kwargs.get("elapsed_s", 0.2))
            gid = int(kwargs.get("game_index", 1))

            def _produce() -> None:
                time.sleep(0.05 if delay < 0.3 else 0.35)
                act = compile_dsl("hold ArrowRight 800", 800, 600) or fallback_action({})
                self._dec = ActorDecision(
                    action=act,
                    summary="hold ArrowRight 800",
                    game_index=gid,
                    elapsed_s=delay,
                    created_wall_t=time.monotonic(),
                    latency_s=0.35,
                )
                self.actor_busy = False

            threading.Thread(target=_produce, daemon=True).start()
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            dec = self._dec
            self._dec = None
            return dec

    agent.vlm = _SlowMovingVLM()  # type: ignore[assignment]
    # Escape opening cleanly on turn 1
    r1 = agent.step(
        Observation(
            image=img1,
            elapsed_s=0.2,
            info={"description": "Action", "controls": "Arrow keys", "width": 800, "height": 600},
            frames=[(0.2, img1)],
        ),
        [],
    )
    assert (r1.meta or {}).get("mode") == "vlm_actor"
    # On moving turn (img2 != img1), 0.35s VLM should yield fast wait_vlm_skip within ~0.08s, NOT freeze 1.2s or run reflex
    t0 = time.monotonic()
    r2 = agent.step(
        Observation(
            image=img2,
            elapsed_s=0.4,
            info={"description": "Action", "controls": "Arrow keys", "width": 800, "height": 600},
            frames=[(0.4, img2)],
            last_action={"tool": "sequence", "ok": True},
        ),
        [],
    )
    dt = time.monotonic() - t0
    assert dt < 0.25
    assert (r2.meta or {}).get("mode") == "wait_vlm_skip"
    # Once background VLM completes, turn 3 picks it up in 0s as vlm_actor
    time.sleep(0.35)
    r3 = agent.step(
        Observation(
            image=img2,
            elapsed_s=0.6,
            info={"description": "Action", "controls": "Arrow keys", "width": 800, "height": 600},
            frames=[(0.6, img2)],
            last_action={"tool": "skip", "ok": True},
        ),
        [],
    )
    assert (r3.meta or {}).get("mode") == "vlm_actor"


def test_v18_bridge_selective_prev_and_no_static_flicker_freeze(monkeypatch) -> None:
    import threading
    import time
    from gga.protocol import Observation, fallback_action
    from gga_agent.agent import Agent
    from gga_agent.dsl import compile_dsl
    from gga_agent.vlm_client import ActorDecision

    agent = Agent()
    agent.actor_moving_wait_s = 0.05
    prev_imgs_seen: list[bool] = []
    coach_calls = 0

    img_a = _make_jpeg(320, 240, (20, 40, 50, 70))
    img_b = _make_jpeg(320, 240, (90, 40, 120, 70))
    img_c = _make_jpeg(320, 240, (160, 40, 190, 70))

    class _MockVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False

        def __init__(self) -> None:
            self._dec: ActorDecision | None = None
            self.delay_s = 0.01
            self.next_dsl = "hold ArrowRight 800"

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            self._dec = None
            self.actor_busy = False

        def pop_coach_advice(self, game_index: int, elapsed_s: float) -> None:
            return None

        def trigger_coach(self, **kwargs: object) -> bool:
            nonlocal coach_calls
            coach_calls += 1
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            prev_imgs_seen.append(kwargs.get("prev_image_bytes") is not None)
            self.actor_busy = True
            gid = int(kwargs.get("game_index", 1))
            delay = self.delay_s
            dsl = self.next_dsl

            def _produce() -> None:
                time.sleep(delay)
                act = compile_dsl(dsl, 800, 600) or fallback_action({})
                self._dec = ActorDecision(
                    action=act,
                    summary=dsl,
                    game_index=gid,
                    elapsed_s=0.2,
                    created_wall_t=time.monotonic(),
                    latency_s=delay,
                )
                self.actor_busy = False

            threading.Thread(target=_produce, daemon=True).start()
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            dec = self._dec
            self._dec = None
            return dec

    mock_vlm = _MockVLM()
    agent.vlm = mock_vlm  # type: ignore[assignment]

    def _obs(step_i: int, img: bytes) -> Observation:
        return Observation(
            image=img,
            elapsed_s=0.2 * step_i,
            info={"description": "Drive", "controls": "Arrow keys", "width": 800, "height": 600},
            frames=[(0.2 * step_i, img)],
            last_action={"tool": "sequence", "ok": True} if step_i > 1 else {},
        )

    # Turn 1: escape opening cleanly; turn 2-3 establish moving state (prog_left=0 in stub)
    r1 = agent.step(_obs(1, img_a), [])
    assert (r1.meta or {}).get("mode") == "vlm_actor"
    r2 = agent.step(_obs(2, img_b), [])
    assert (r2.meta or {}).get("mode") == "vlm_actor"
    r3 = agent.step(_obs(3, img_c), [])
    assert (r3.meta or {}).get("mode") == "vlm_actor"

    # Turn 4: 1-frame static flicker (img_c == img_c -> static_steps=1 < 2) must NOT freeze 1.2s when VLM is slow
    mock_vlm.delay_s = 0.25
    t0 = time.monotonic()
    r4 = agent.step(_obs(4, img_c), [])
    dt4 = time.monotonic() - t0
    assert dt4 < 0.20, f"single static dip stalled {dt4:.3f}s"
    assert (r4.meta or {}).get("mode") == "wait_vlm_skip"
    time.sleep(0.28)
    r5 = agent.step(_obs(5, img_a), [])
    assert (r5.meta or {}).get("mode") == "vlm_actor"

    # Turn 6 (moving, prev was hold ArrowRight 800, turn>=4): slow VLM triggers ONE wait_vlm_bridge, then wait_vlm_skip
    mock_vlm.delay_s = 0.60
    r6 = agent.step(_obs(6, img_b), [])
    assert (r6.meta or {}).get("mode") == "wait_vlm_bridge"
    r7 = agent.step(_obs(7, img_c), [])
    assert (r7.meta or {}).get("mode") == "wait_vlm_skip"
    time.sleep(0.65)
    mock_vlm.next_dsl = "hold Mouse 500 500 800"
    mock_vlm.delay_s = 0.01
    r8 = agent.step(_obs(8, img_a), [])
    assert (r8.meta or {}).get("mode") == "vlm_actor"

    # Dispatch hold Mouse via VLM, then verify hold Mouse NEVER bridges during VLM busy wait
    mock_vlm.delay_s = 0.01
    r9 = agent.step(_obs(9, img_b), [])
    assert (r9.meta or {}).get("mode") == "vlm_actor"
    mock_vlm.delay_s = 0.40
    r10 = agent.step(_obs(10, img_c), [])
    assert (r10.meta or {}).get("mode") == "wait_vlm_skip"

    # Wait for background threads and check selective prev_image gating + Coach didn't fire before emergency
    time.sleep(0.45)
    assert any(prev_imgs_seen) and not all(prev_imgs_seen), f"expected selective prev_image_bytes, got {prev_imgs_seen}"
    assert coach_calls == 0


def test_crop_detection_blank_preservation_and_coord_remapping() -> None:
    import io
    from PIL import Image, ImageDraw
    from gga_agent.agent import Agent
    from gga_agent.dsl import compile_dsl
    from gga_agent.lifecycle import GameState
    from gga_agent.perception import (
        annotate_grid_999_jpeg,
        detect_game_crop_box,
        inspect_game_crop,
        map_grid_999_to_px,
        px_to_grid_999,
    )

    def _canvas_frame(box: tuple[int, int, int, int] | None, size=(1000, 800)) -> bytes:
        im = Image.new("RGB", size, (15, 20, 30))
        if box is not None:
            ImageDraw.Draw(im).rectangle(box, fill=(220, 180, 60))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    frame = _canvas_frame((300, 200, 700, 600))
    kind, box = inspect_game_crop(frame)
    assert kind == "box" and box is not None
    assert detect_game_crop_box(frame) == box
    x0, y0, x1, y1 = box
    assert 250 <= x0 <= 310 and 690 <= x1 <= 750
    assert 150 <= y0 <= 210 and 590 <= y1 <= 650

    st = GameState(game_index=1, description="P", controls="Mouse", width=1000, height=800, candidate_keys=[], uses_mouse=True)
    Agent._update_crop(st, frame)
    assert st.crop_box == box

    # A solid fade/blank frame must preserve active crop_box rather than clearing crop_full.
    Agent._update_crop(st, _canvas_frame(None))
    assert not st.crop_full and st.crop_box == box

    act = compile_dsl("click 500 500", 1000, 800, crop_box=(300, 200, 700, 600))
    assert act is not None
    px, py = act.params["steps"][0]["x"], act.params["steps"][0]["y"]
    assert 498 <= px <= 502 and 398 <= py <= 402
    assert map_grid_999_to_px(0, 0, 1000, 800, crop_box=(300, 200, 700, 600)) == (300, 200)
    assert px_to_grid_999(500, 400, 1000, 800, crop_box=(300, 200, 700, 600)) in [(500, 500), (501, 501)]

    cropped_jpg = annotate_grid_999_jpeg(frame, crop_box=(300, 200, 700, 600), cursor_xy_999=(500, 500))
    assert len(cropped_jpg) > 500


def test_diff_bbox_and_screen_key_noop_attribution() -> None:
    from gga_agent.lifecycle import GameState
    from gga_agent.perception import compute_visual_metrics

    img1 = _make_jpeg(800, 600, (100, 100, 180, 180))
    img2 = _make_jpeg(800, 600, (240, 100, 320, 180))
    v1, vec1 = compute_visual_metrics(img1, None, None, None, viewport_size=(800, 600))
    v2, vec2 = compute_visual_metrics(img2, None, vec1, vec1, viewport_size=(800, 600))
    assert v1.screen_key
    assert v2.step_diff >= 1.2
    assert v2.diff_bbox_999 is not None
    assert v2.diff_bbox_999[2] > v2.diff_bbox_999[0]

    st = GameState(game_index=1, description="G", controls="Keys", width=800, height=600, candidate_keys=["Space"], uses_mouse=True)
    st.record_action("vlm:click 200 200", v1.screen_key)
    st.record_effect(0.4, 2.5, False, diff_bbox_999=v2.diff_bbox_999, screen_key=v1.screen_key)  # prior empty
    st.record_action("vlm:click 800 800", v2.screen_key)
    st.record_effect(0.6, 0.1, False, diff_bbox_999=None, screen_key=v2.screen_key)  # v1 click caused noop on v1.screen_key
    assert "click 200 200" in st.screen_noops.get(v1.screen_key, [])

    st.record_action("vlm:hold ArrowRight 600", v2.screen_key)
    st.record_effect(0.8, 3.0, False, diff_bbox_999=(120, 160, 410, 310), screen_key=v2.screen_key)
    assert any("@(120..410,160..310)" in e for e in st.effect_log)


def test_v35_compact_actor_896_negated_mouse_and_opener_guard(monkeypatch) -> None:
    import base64
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from io import BytesIO
    from PIL import Image
    from gga_agent.lifecycle import GameState
    from gga_agent.protocol_utils import controls_mention_mouse
    from gga_agent.vlm_client import ACTOR_SYSTEM_PROMPT, AUTOPILOT_COACH_EXT, VLMManager

    # 1. Full rich Actor prompt retaining core DSL verbs and rules
    assert "hold Mouse X Y MS" in ACTOR_SYSTEM_PROMPT
    for kw in ("0-999 magenta", "click", "move", "drag", "tap", "hold Mouse", ";", "Easy/Cadet"):
        assert kw in ACTOR_SYSTEM_PROMPT
    assert "flying/pitch/heading-rotation" in AUTOPILOT_COACH_EXT

    # 2. Negated mouse detection
    assert controls_mention_mouse("WASD moves. There is no mouse input.") is False
    assert controls_mention_mouse("Arrows move, Space acts. No placing with the mouse.") is False
    assert controls_mention_mouse("Use WASD; do not use the mouse.") is False
    assert controls_mention_mouse("No mouse clicking, drag to aim") is True
    assert controls_mention_mouse("Click PLAY, aim with mouse") is True

    # 3. Opener modality isolation (keyboard-only vs mouse-only)
    ag = Agent()
    obs = Observation(
        image=_make_jpeg(800, 500, (300, 200, 500, 300)),
        elapsed_s=0.4,
        info={"description": "Test", "controls": "WASD", "remaining_s": 599.0, "width": 800, "height": 500},
        frames=[],
        last_action={},
    )
    st_kb = GameState(
        game_index=2,
        description="Test",
        controls="WASD",
        width=800,
        height=500,
        candidate_keys=["w", "a", "s", "d"],
        uses_mouse=False,
        require_click_start=False,
    )
    for _ in range(6):
        act = ag._opener_or_unstuck_action(st_kb, obs, {})
        assert act.tool == "press_key"

    ag2 = Agent()
    st_ms = GameState(
        game_index=3,
        description="Test",
        controls="Mouse only. No keyboard.",
        width=800,
        height=500,
        candidate_keys=[],
        uses_mouse=True,
        require_click_start=False,
    )
    for _ in range(6):
        act = ag2._opener_or_unstuck_action(st_ms, obs, {})
        assert act.tool == "sequence"

    # 4. trigger_actor encodes 1600x1000 screenshot down to max_side=896 and compacts prompt payload
    seen_payload: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"flashnext"}]}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            nonlocal seen_payload
            seen_payload = json.loads(self.rfile.read(ln).decode())
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "hold d 500"}}]}).encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("GGA_VLM_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("GGA_VLM_MODEL", "flashnext")
        mgr = VLMManager()
        raw_1600 = _make_jpeg(1600, 1000, (700, 400, 900, 600))
        mgr.trigger_actor(
            image_bytes=raw_1600,
            prev_image_bytes=None,
            width=1600,
            height=1000,
            game_index=1,
            description="G" * 700,
            controls="WASD",
            elapsed_s=2.0,
            remaining_s=598.0,
            coach_summary="Move right",
            responsive_keys=["d"],
            effect_log=[f"e{i}_@(100..200,300..400)_full_loc" for i in range(6)],
            noop_streak=0,
            last_action_err="",
            last_dsl=None,
            repeat_count=0,
            menu_hint="menu=click Easy/Cadet/Beginner/Start if choices shown",
        )
        deadline = time.time() + 2.0
        while "messages" not in seen_payload and time.time() < deadline:
            time.sleep(0.02)
        msgs = seen_payload["messages"]
        assert msgs[0]["content"] == ACTOR_SYSTEM_PROMPT
        assert "Game brief:" in msgs[1]["content"] and len(msgs[1]["content"]) > 700
        parts = [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]]
        img_url = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
        b64 = img_url.split(",", 1)[1]
        with Image.open(BytesIO(base64.b64decode(b64))) as im:
            assert max(im.size) == 800
            assert im.size == (800, 500)
        txt = next(p["text"] for p in parts if p["type"] == "text")
        assert "last_err=none" in txt
        assert "Easy/Cadet" in txt
        assert "e0_@(100..200,300..400)_full_loc" in txt and "e5_@(100..200,300..400)_full_loc" in txt
        assert txt.endswith("Next DSL command:")
    finally:
        srv.shutdown()
        srv.server_close()


def test_v38_menu_memory_ink_match_instant_replay_and_puzzle_safety() -> None:
    from io import BytesIO
    from PIL import Image, ImageDraw
    from gga_agent.autopilot import Controller
    from gga_agent.dsl import compile_dsl
    from gga_agent.perception import MenuMemory
    from gga_agent.vlm_client import ActorDecision, CoachAdvice

    def _ui_jpg(bg: tuple[int, int, int], bars: list[tuple[int, int, int, int, tuple[int, int, int]]]) -> bytes:
        im = Image.new("RGB", (400, 250), bg)
        dr = ImageDraw.Draw(im)
        for x0, y0, x1, y1, col in bars:
            dr.rectangle((x0, y0, x1, y1), fill=col)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    menu_img = _ui_jpg(
        (10, 10, 15),
        [
            (30, 30, 110, 60, (240, 40, 40)),
            (140, 110, 230, 145, (40, 240, 40)),
            (260, 170, 350, 205, (40, 120, 240)),
        ],
    )
    play_img = _ui_jpg(
        (40, 90, 40),
        [
            (180, 100, 220, 140, (250, 220, 30)),
            (310, 50, 340, 80, (240, 240, 240)),
            (50, 160, 85, 195, (230, 60, 190)),
        ],
    )

    # 1. Unit test MenuMemory: capture opening, exit via act -> saved, re-entry triggers replay & cap=2
    mm = MenuMemory()
    act_start = compile_dsl("click 450 510", 400, 250)
    assert act_start is not None
    # Initial visit to opening returns None (let VLM choose mode)
    assert mm.observe(menu_img, 0.2, None, "", is_static=True, is_scene_change=False, confirmed_menu=True) is None
    assert mm.opening_captured is True
    # Transition out via act_start saves worked
    assert mm.observe(play_img, 0.6, act_start, "click 450 510", is_static=False, is_scene_change=True) is None
    assert mm.menus[0].was_left is True and mm.menus[0].worked is not None

    # Returning while still animating (is_static=False) or unconfirmed is ignored;
    # returning via still scene_change immediately matches & replays
    assert mm.observe(menu_img, 3.8, None, "", is_static=False, is_scene_change=True, confirmed_menu=False) is None
    matched = mm.observe(menu_img, 4.0, None, "", is_static=True, is_scene_change=True, confirmed_menu=False)
    assert matched is not None
    r1 = mm.next_replay(10)
    assert r1 is not None and r1[1] == "click 450 510"
    assert mm.next_replay(11) is None  # min 2-turn lag gap
    r2 = mm.next_replay(12)
    assert r2 is not None
    assert mm.next_replay(15) is None and mm.menus[0].worked is None  # gives up after 2 failed replays

    # 2. Agent integration: menu_replay pauses active AutoPILOT controller and bypasses skip_running
    agent = Agent()
    actor_queue: list[ActorDecision] = []
    coach_queue: list[CoachAdvice] = []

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

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float):
            return coach_queue.pop(0) if coach_queue else None

        def trigger_coach(self, **kwargs: object) -> bool:
            return True

        def trigger_actor(self, **kwargs: object) -> bool:
            return True

        def pop_actor_decision(self, game_index: int):
            return actor_queue.pop(0) if actor_queue else None

    agent.vlm = _FakeVLM()  # type: ignore[assignment]
    agent.actor_wait_s = 0.0
    agent.actor_moving_wait_s = 0.0
    agent.coach_min_gap_s = 999.0
    info = {"width": 400, "height": 250, "description": "Fly", "controls": "Click Cadet to start.", "remaining_s": 29.0}

    actor_queue.append(
        ActorDecision(
            action=act_start,
            summary="click 450 510",
            game_index=1,
            elapsed_s=0.2,
            created_wall_t=0.0,
            latency_s=0.05,
        )
    )
    a1 = agent.step(Observation(image=menu_img, elapsed_s=0.2, info=info, frames=[], program_left_s=0.0, last_action={}), [])
    assert (a1.meta or {}).get("mode") == "vlm_actor"

    # Turn 2 leaves menu -> MenuMemory learns act_start worked
    a2 = agent.step(
        Observation(
            image=play_img,
            elapsed_s=0.6,
            info=info,
            frames=[],
            program_left_s=0.0,
            last_action={"tool": "sequence", "ok": True},
        ),
        [],
    )
    assert (a2.meta or {}).get("mode") != "menu_replay"

    # Install dummy active AutoPILOT controller, then die back to menu_img while prog_left=1.2s
    agent._controller = Controller(fn=lambda s: "", src="def control(s): return ''", t0=0.8)
    a3 = agent.step(
        Observation(
            image=menu_img,
            elapsed_s=3.0,
            info=info,
            frames=[(2.85, menu_img), (3.0, menu_img)],
            program_left_s=1.2,
            last_action={"tool": "sequence", "ok": True},
        ),
        [],
    )
    assert (a3.meta or {}).get("mode") == "menu_replay"
    assert agent._controller is not None and agent._controller.on is False
    assert agent._controller.stopped in ("scene_change", "on_menu")

    # 3. Unconfirmed non-menu puzzle opening does NOT false-trigger menu_replay when returning gently
    mm_puzzle = MenuMemory()
    mm_puzzle.observe(menu_img, 0.2, None, "", is_static=True, is_scene_change=False, confirmed_menu=False)
    mm_puzzle.observe(play_img, 0.6, act_start, "tap Right 1", is_static=False, is_scene_change=False, confirmed_menu=False)
    assert mm_puzzle.observe(menu_img, 1.0, None, "", is_static=False, is_scene_change=False, confirmed_menu=False) is None


def test_v40_clean_key_extraction_confirmed_menu_gate_and_move_repeat_cap() -> None:
    from io import BytesIO
    from PIL import Image, ImageDraw
    import numpy as np
    from gga.protocol import Observation
    from gga_agent.agent import Agent
    from gga_agent.autopilot import Controller
    from gga_agent.dsl import compile_dsl
    from gga_agent.perception import MenuMemory
    from gga_agent.protocol_utils import extract_candidate_keys

    # 1. Mouse-only briefs and non-key prose numbers/articles must not inject bogus keys
    assert extract_candidate_keys("Hold the mouse button (or touch) to grow a bridge and release to lay it down.") == []
    assert extract_candidate_keys("Click or tap to dive.", "Dive under the sea and pick up green lives.") == []
    assert extract_candidate_keys("Mouse: move, press to arm the pulse, release to explode.") == []
    assert extract_candidate_keys(
        "Click Easy to start (an 8 second intro follows). Press the Left and Right arrow keys to rotate."
    ) == ["ArrowLeft", "ArrowRight"]
    assert extract_candidate_keys("Left and right arrows rotate, Down flips, Space fires.") == [
        "ArrowLeft",
        "ArrowRight",
        "Space",
        "ArrowDown",
    ]
    blarg = extract_candidate_keys(
        "Use the arrow keys. Battery reaches 0 ends run: a small line 'Press R to restart'. A pointer rests."
    )
    assert blarg == ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "r"]

    # 2. Unconfirmed live-gameplay opening must not be captured or replayed even after scene changes
    def _jpg(bg: tuple[int, int, int], box: tuple[int, int, int, int, tuple[int, int, int]]) -> bytes:
        im = Image.new("RGB", (320, 200), bg)
        ImageDraw.Draw(im).rectangle(box[:4], fill=box[4])
        b = BytesIO()
        im.save(b, format="JPEG", quality=90)
        return b.getvalue()

    g1 = _jpg((12, 16, 24), (40, 60, 100, 120, (240, 200, 40)))
    g2 = _jpg((20, 40, 60), (140, 80, 200, 130, (220, 80, 60)))
    act = compile_dsl("hold Mouse 500 500 500", 320, 200)
    assert act is not None
    mm = MenuMemory()
    assert mm.observe(g1, 0.2, None, "", is_static=True, is_scene_change=False, confirmed_menu=False) is None
    assert mm.opening_captured is False
    mm.observe(g2, 0.6, act, "hold Mouse 500 500 500", is_static=False, is_scene_change=True, confirmed_menu=False)
    assert mm.observe(g1, 3.0, None, "", is_static=True, is_scene_change=True, confirmed_menu=False) is None

    # 3. Steady `move` commands in AutoPILOT Controller get repeat_cap=14 rather than dying at 8
    ag = Agent()
    state, _, _ = ag.lifecycle.update(
        Observation(image=g1, elapsed_s=0.2, info={"width": 320, "height": 200, "controls": "Move mouse"}, frames=[])
    )
    meta0: dict[str, object] = {"game": 1, "turn": 1}
    ag._ctl_cur = np.zeros((100, 160, 3), dtype=np.uint8)
    ag._ctl_prev = np.ones((100, 160, 3), dtype=np.uint8) * 20
    ag._controller = Controller(fn=lambda s: "move 350 500 400", src="def control(s): return 'move 350 500 400'", t0=0.2)
    for i in range(9):
        obs = Observation(
            image=g1 if i % 2 == 0 else g2,
            elapsed_s=0.4 + 0.2 * i,
            info={"width": 320, "height": 200, "controls": "Move mouse"},
            frames=[],
            program_left_s=0.0,
        )
        from gga_agent.perception import compute_visual_metrics

        vis, _ = compute_visual_metrics(obs.image, obs.frames, prev_vec=None, opening_vec=None)
        res = ag._step_controller(state, obs, vis, meta0)
        assert res is not None and (res.meta or {}).get("mode") == "controller"
    assert ag._controller.on is True and ag._controller.same_n == 9


def test_v43_actor_race_repoll_and_post15s_stagnant_unstuck() -> None:
    from gga.protocol import Observation
    from gga_agent.agent import Agent
    from gga_agent.dsl import compile_dsl
    from gga_agent.vlm_client import ActorDecision

    img = _make_solid_jpeg((30, 30, 45), (320, 200))

    # 1. If VLM worker finishes right as deadline ends, agent repolls decision instead of falling into probe/reflex
    ag = Agent()
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    act_ok = compile_dsl("click 500 500", 320, 200)
    assert act_ok is not None

    class _RaceVLM:
        configured = True
        total_ok = 1
        total_calls = 1
        last_error = ""
        actor_busy = False
        coach_busy = False

        def __init__(self) -> None:
            self.pops = 0

        def check_ready(self) -> bool:
            return True

        def reset_epoch(self) -> None:
            pass

        def pop_coach_advice(self, game_index: int, cur_elapsed_s: float) -> None:
            return None

        def trigger_coach(self, **kwargs: object) -> bool:
            return False

        def trigger_actor(self, **kwargs: object) -> bool:
            self.actor_busy = False  # finished before line 943 busy check
            return True

        def pop_actor_decision(self, game_index: int) -> ActorDecision | None:
            self.pops += 1
            if self.pops == 1:
                return None  # initial pre-launch pop
            return ActorDecision(
                action=act_ok,
                summary="click 500 500",
                game_index=game_index,
                elapsed_s=2.0,
                created_wall_t=0.0,
                latency_s=0.05,
            )

    ag.vlm = _RaceVLM()  # type: ignore[assignment]
    res = ag.step(
        Observation(image=img, elapsed_s=2.0, info={"width": 320, "height": 200, "controls": "Arrows"}, frames=[]),
        [],
    )
    assert (res.meta or {}).get("mode") == "vlm_actor"

    # 2. Stagnant repeat with noop_streak >= 8 after t=15s uses _opener_or_unstuck_action (not reflex_key)
    ag2 = Agent()
    ag2.actor_wait_s = 0.0
    ag2.actor_moving_wait_s = 0.0
    ag2.coach_min_gap_s = 999.0
    ag2.vlm = _RaceVLM()  # type: ignore[assignment]
    st, _, _ = ag2.lifecycle.update(
        Observation(image=img, elapsed_s=1.0, info={"width": 320, "height": 200, "controls": "Click to play"}, frames=[])
    )
    st.opening_escaped = True
    st.noop_streak = 8
    st.action_history = ["vlm:tap Space 1"] * 8
    ag2.lifecycle.last_elapsed = 18.0
    res2 = ag2.step(
        Observation(image=img, elapsed_s=18.2, info={"width": 320, "height": 200, "controls": "Click to play"}, frames=[(18.0, img), (18.2, img)], last_action={"ok": True}),
        [],
    )
    assert str((res2.meta or {}).get("mode", "")).startswith(("opener", "unstuck"))
    assert st.noop_streak == 0

def test_v45_menu_reset_confirmed_gate_and_dsl_recovery() -> None:
    from io import BytesIO
    from PIL import Image, ImageDraw
    from gga.protocol import Observation
    from gga_agent.agent import Agent
    from gga_agent.perception import MenuMemory
    from gga_agent.vlm_client import parse_actor_reply

    # 1. MenuMemory.reset() clears visit_confirmed cleanly
    mm = MenuMemory()
    mm.visit_confirmed = True
    mm.reset()
    assert mm.visit_confirmed is False

    # 2. parse_actor_reply recovers valid DSL from prose-wrapped / prefixed / commented replies
    act_p = parse_actor_reply("dig east and south\nDSL: `click 499 333` -- expand tunnel", 400, 300)
    assert act_p is not None and act_p[0].tool == "sequence" and act_p[1] == "click 499 333"
    assert parse_actor_reply("dig east and south without commands", 400, 300) is None

    # 3. Once opening_escaped=True, static gameplay screen matching opening border ink with require_click_start
    #    does NOT hijack with false menu_replay unless Coach/scene_change confirms menu.
    im = Image.new("RGB", (320, 200), (20, 20, 30))
    draw = ImageDraw.Draw(im)
    for y in range(20, 180, 40):
        draw.rectangle((40, y, 280, y + 20), fill=(210, 80, 40))
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=90)
    static_jpg = buf.getvalue()

    ag = Agent()
    ag.actor_wait_s = 0.0
    ag.actor_moving_wait_s = 0.0
    ag.coach_min_gap_s = 999.0
    info = {"width": 320, "height": 200, "controls": "Click Start, Arrow keys", "description": "Strategy"}
    ag.step(Observation(image=static_jpg, elapsed_s=0.2, info=info, frames=[]), [])
    assert ag._menu_memory.opening_captured is True
    assert ag._menu_memory.menus
    ag._menu_memory.menus[0].was_left = True
    ag._menu_memory.menus[0].worked = (act_p[0], "click 499 333")
    ag.lifecycle.state.opening_escaped = True
    res = ag.step(
        Observation(
            image=static_jpg,
            elapsed_s=5.2,
            info=info,
            frames=[(5.0, static_jpg), (5.2, static_jpg)],
            last_action={"ok": True},
        ),
        [],
    )
    assert (res.meta or {}).get("mode") != "menu_replay"
