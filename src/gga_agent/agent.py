"""Dual-loop Generalist Gaming Agent: System 0 (perception), System 1 (fast control), System 2 (async DSL VLM)."""
from __future__ import annotations

import collections
import copy
import os
import re
import sys
import time
from typing import Any

import numpy as np

from gga.protocol import Action, Observation, ToolSpec, fallback_action

from .autopilot import (
    CTL_MAX_ERR,
    CTL_MAX_S,
    CTL_RESEND_S,
    CTL_STILL,
    Controller,
    CtlTracker,
    compile_controller,
    ctl_palette,
    ctl_still,
    ctl_view_from_bytes,
    trial_controller,
)
from .dsl import compile_dsl, has_opposing_dirs
from .lifecycle import GameState, LifecycleTracker, ProbeRecord
from .perception import (
    MenuMemory,
    ScreenTrail,
    VisualMetrics,
    compute_visual_metrics,
    find_salient_targets,
    inspect_game_crop,
    px_to_grid_999,
)
from .protocol_utils import build_sequence, make_click_sequence
from .vlm_client import VLMManager

_DEATH_RE = re.compile(
    r"game[ _-]?over|you (died|lose|lost)|try[ _-]?again|retry|continue\?|restart|level[ _-]?failed|failed|"
    r"lost a life|life lost|crash|dead|killed|out of (lives|time)",
    re.I,
)

_MENU_SCREEN_RE = re.compile(
    r"title|main[ _-]menu|start[ _-]menu|pause[ _-]menu|game[ _-]menu|menu[ _-]screen|on the menu|"
    r"start[ _-]screen|splash|press (any key|a key|space|enter|start)|"
    r"click (to |on )?(start|play|begin|continue)|tap to (start|play)|"
    r"play[ _-]button|start[ _-]button|game[ _-]?over|you (died|lose|lost)|try[ _-]again|retry|"
    r"continue\?|paused|level[ _-](complete|cleared|select)|stage[ _-]clear|victory|you win|loading",
    re.I,
)


_MOUSE_CMD_RE = re.compile(r"\b(?:click|clicks|rclick|drag)\b|Mouse\b", re.I)
_ARROW_FOUR = frozenset({"ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"})
_WASD_FOUR = frozenset({"w", "a", "s", "d"})


def _has_mouse_command(cmd_line: str) -> bool:
    return bool(_MOUSE_CMD_RE.search(cmd_line or ""))


def _action_keys(act: Action | None) -> list[str]:
    """Return unique keyboard keys pressed across press_key or sequence actions."""
    if act is None:
        return []
    if act.tool == "press_key":
        k = str((act.params or {}).get("key", "") or "").strip()
        return [k] if k else []
    if act.tool == "sequence":
        seen: list[str] = []
        for st in (act.params or {}).get("steps") or ():
            if not isinstance(st, dict):
                continue
            for k in st.get("keys") or ():
                ks = str(k).strip()
                if ks and ks not in seen:
                    seen.append(ks)
        return seen
    return []


def _single_key_from_action(act: Action | None) -> str | None:
    """Return the sole keyboard key pressed by an action, or None for mouse/multi-key actions."""
    if act is None:
        return None
    if act.tool == "press_key":
        k = str((act.params or {}).get("key", "") or "").strip()
        return k or None
    if act.tool == "sequence":
        pressed: set[str] = set()
        for st in (act.params or {}).get("steps") or ():
            if not isinstance(st, dict):
                continue
            if st.get("buttons"):
                return None
            for k in st.get("keys") or ():
                ks = str(k).strip()
                if ks:
                    pressed.add(ks)
        if len(pressed) == 1:
            return next(iter(pressed))
    return None


def _action_program_s(act: Action, fps: float = 20.0) -> float:
    if act.tool != "sequence":
        return 0.0
    total = 0.0
    for st in (act.params or {}).get("steps") or []:
        if isinstance(st, dict):
            if "duration_ms" in st:
                total += max(0.0, float(st["duration_ms"] or 0.0)) / 1000.0
            elif "duration_frames" in st:
                total += max(0.0, float(st["duration_frames"] or 0.0)) / max(1.0, fps)
    return min(5.0, total)


class Agent:
    """Real-time generalist game agent supporting offline VLM and fast reflex fallback."""

    def __init__(self) -> None:
        self.lifecycle = LifecycleTracker()
        self.vlm = VLMManager()
        self.actor_wait_s = float(os.environ.get("GGA_ACTOR_WAIT_S", "1.20"))
        self.actor_moving_wait_s = float(os.environ.get("GGA_ACTOR_MOVING_WAIT_S", "0.32"))
        self.coach_interval_s = float(os.environ.get("GGA_COACH_INTERVAL_S", "24.0"))
        self.coach_ctl_interval_s = float(os.environ.get("GGA_COACH_CTL_INTERVAL_S", "6.0"))
        self.coach_min_gap_s = float(os.environ.get("GGA_COACH_MIN_GAP_S", "12.0"))
        self.ctl_min_elapsed_s = float(os.environ.get("GGA_CTL_MIN_ELAPSED_S", "0.0"))
        self._prev_raw_jpeg: bytes | None = None
        self._frame_history: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=48)
        self._screen_trail = ScreenTrail()
        self._last_opener_tried: str | None = None
        self._active_opener_tried: str | None = None
        self._opener_idx: int = 0
        self._salient_idx: int = 0
        self._explore_idx: int = 0
        self._last_coach_req_s: float = -999.0
        self._coach_req_snap: tuple[float, tuple[int, int, int, int] | None, np.ndarray | None] | None = None
        self._pending_coach_act: tuple[Action, str, float, tuple[int, int, int, int] | None, np.ndarray | None, bool] | None = None
        self._last_ptr_px: tuple[int, int] | None = None
        self._actor_launches: int = 0
        self._last_bridge_step: dict[str, Any] | None = None
        self._bridge_count: int = 0
        self._prev_elapsed_s: float = 0.0
        self._ctl_tracker = CtlTracker()
        self._controller: Controller | None = None
        self._ctl_cur: np.ndarray | None = None
        self._ctl_prev: np.ndarray | None = None
        self._last_ran_cmd: str = ""
        self._last_ran_mode: str = ""
        self._coach_journal: collections.deque[str] = collections.deque(maxlen=4)
        self._prev_dispatched_act: Action | None = None
        self._active_dispatched_act: Action | None = None
        self._last_moving_action: Action | None = None
        self._ctl_offered: bool = False
        self._ctl_quick_deaths: int = 0
        self._ctl_disabled_s: float = -999.0
        self._last_untried_probe_s: float = -999.0
        self._mouse_probe_idx: int = 0
        self._nondir_probe_streak: int = 0
        self._post_intro_coached: bool = False
        self._ctl_samples: collections.deque[tuple[float, np.ndarray]] = collections.deque(maxlen=3)
        self._menu_memory = MenuMemory()
        self._prev_any_act: tuple[Action, str] | None = None
        self._active_any_act: tuple[Action, str] | None = None
        self._last_non_skip_act: tuple[Action, str] | None = None
        self._turn_hold: bool = False
        self._turn_act: tuple[Action, str, int] | None = None
        self._turn_t: float = 0.0
        self._turn_until: float | None = None
        self._turn_still: int = 0
        self._turn_moves: int = 0
        self._turn_live: float = 0.0
        self._turn_live_prev: float = 0.0
        self._turn_live_frames: int = 0
        self._trace_stderr: bool = os.environ.get("GGA_TRACE_STDERR") == "1"
        self._trace_last_mode: str = ""
        self._trace_was_escaped: bool = False
        self._min_actor_frame_s: float = -1.0
        self._last_non_replay_key: tuple[float, str] | None = None
        self._last_non_dir_key: tuple[float, str] | None = None
        self._last_menu_replay: tuple[float, str, int] | None = None
        self._paused_overlay: bool = False
        self._pause_unpause_t: float = -10.0
        self._pause_guard_streak: int = 0
        self._pending_coach_code: str | None = None

    @staticmethod
    def _note_pause_key(state: GameState, key: str) -> None:
        if not key:
            return
        if key not in state.pause_keys:
            state.pause_keys.append(key)
        if key not in state.avoid_keys:
            state.avoid_keys.append(key)

    def _guard_pause_action(
        self,
        state: GameState,
        obs: Observation,
        vis: VisualMetrics,
        act: Action,
        mode: str,
        summary: str,
        meta: dict[str, Any],
        confirmed_menu: bool,
    ) -> tuple[Action, str, str]:
        """Swap out a learned pause-toggle key when already in active play (or right after unpausing)."""
        if float(getattr(vis, "step_diff", 0.0)) >= 2.5 and not self._paused_overlay:
            self._pause_guard_streak = 0
        if not (state.opening_escaped and state.pause_keys):
            return act, mode, summary
        keys = _action_keys(act)
        if not any(k in state.pause_keys for k in keys):
            return act, mode, summary
        since_unpause = obs.elapsed_s - self._pause_unpause_t
        if mode == "coach_act" and self._paused_overlay and since_unpause >= 3.0:
            self._pause_unpause_t = obs.elapsed_s
            self._pause_guard_streak = 0
            return act, mode, summary
        # Allow periodic unpause even if substitute keys or `[resumed]` header scramble `confirmed_menu`.
        allow_one_unpause = (
            confirmed_menu
            and since_unpause >= 3.0
            and ((vis.is_static and state.static_steps >= 2) or self._pause_guard_streak >= 4)
        ) or (
            self._pause_guard_streak >= 4
            and vis.is_static
            and state.static_steps >= 6
            and state.noop_streak >= 6
            and since_unpause >= 4.0
        )
        if allow_one_unpause:
            self._pause_unpause_t = obs.elapsed_s
            self._pause_guard_streak = 0
            return act, mode, summary
        self._pause_guard_streak += 1
        safe_keys = [
            k
            for k in (state.responsive_keys() + state.candidate_keys)
            if k not in state.pause_keys
            and k not in state.avoid_keys
            and k not in ("click", "move", "drag", "scroll", "Backspace", "Escape")
        ]
        dir_keys = [k for k in safe_keys if k in (_ARROW_FOUR | _WASD_FOUR)]
        pick_keys = dir_keys or safe_keys
        if pick_keys:
            rk = pick_keys[self._explore_idx % len(pick_keys)]
            self._explore_idx += 1
            rep = build_sequence(
                [{"keys": [rk], "duration_ms": 500}, {"keys": [], "buttons": [], "duration_ms": 0}],
                state.width,
                state.height,
                meta={**meta, "mode": "pause_guard", "dsl": f"hold {rk} 500"},
            )
            return rep, "pause_guard", f"pause_guard:{rk}"
        rep = Action("wait", {"duration_ms": 300}, {**meta, "mode": "pause_guard", "dsl": "wait 300"})
        return rep, "pause_guard", "pause_guard:wait"

    def _trace(self, msg: str) -> None:
        if self._trace_stderr:
            sys.stderr.write(msg + "\n")

    def _pop_fresh_actor(self, state: GameState) -> Any:
        dec = self.vlm.pop_actor_decision(state.game_index)
        if dec is not None and float(getattr(dec, "elapsed_s", 1e9)) <= self._min_actor_frame_s:
            return None
        return dec

    @staticmethod
    def _parse_numeric_scores(state: GameState) -> list[float]:
        """Extract numeric score values from recent Coach observations, ignoring countdown timers."""
        vals: list[float] = []
        for _, raw_s in state.score_history[-4:]:
            cleaned = raw_s.replace(",", "")
            if (
                re.search(
                    r"(?:\b|\d\s*)(?:s(?:ec)?s?|min(?:ute)?s?)\b\s*(?:left|remain(?:ing)?)\b"
                    r"|\b(?:time|timer|countdown)\s*[:=]|\b\d+:\d{2}\b",
                    cleaned,
                    re.I,
                )
                and not re.search(r"\bscore\s*[:=]?\s*-?\d", cleaned, re.I)
            ):
                continue
            m = re.search(r"(?:best|high|max|record)\s*[:=]?\s*(-?\d+(?:\.\d+)?)", cleaned, re.I)
            if m is None:
                m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
            if m:
                try:
                    vals.append(float(m.group(m.lastindex or 0)))
                except ValueError:
                    pass
        return vals

    @classmethod
    def _score_dropping_alert(cls, state: GameState) -> str:
        """Flag negative or strictly dropping numeric Coach score trends."""
        vals = cls._parse_numeric_scores(state)
        if not vals:
            return ""
        if vals[-1] < 0 or (len(vals) >= 2 and vals[-1] < vals[-2] and state.noop_streak >= 2):
            trail = " -> ".join(f"{v:g}" for v in vals[-3:])
            return f"SCORE DROPPING ({trail}): change strategy and test untried controls!"
        return ""

    def _record_ctl_quick_death(self, elapsed_s: float, bump: int) -> None:
        """Increment quick-death strikes and record when CODE lockout began."""
        self._ctl_quick_deaths += bump
        if self._ctl_quick_deaths >= 2 and self._ctl_disabled_s < 0.0:
            self._ctl_disabled_s = elapsed_s

    def _maybe_refresh_ctl_cooldown(self, state: GameState, elapsed_s: float) -> bool:
        """Unlock CODE after a 60s Actor cooldown so long (600s) episodes can recover."""
        if self._ctl_quick_deaths < 2:
            self._ctl_disabled_s = -999.0
            return False
        if self._ctl_disabled_s < 0.0:
            self._ctl_disabled_s = elapsed_s
            return False
        if (elapsed_s - self._ctl_disabled_s) >= 60.0:
            self._ctl_quick_deaths = 0
            self._ctl_disabled_s = -999.0
            state.ctl_note = "controller cooldown expired — write CODE only if a clear visual rule fits"
            return True
        return False

    def _update_feedback(self, state: GameState, obs: Observation, vis: VisualMetrics) -> None:
        last_action = obs.last_action or {}
        refused = last_action.get("ok") is False

        if state.active_probe is not None:
            active_key = state.active_probe
            state.active_probe = None
            rec = state.probe_stats.setdefault(active_key, ProbeRecord(action_label=active_key))
            rec.attempts += 1
            rec.total_diff += vis.step_diff
            rec.max_diff = max(rec.max_diff, vis.step_diff)

        if state.pending_probe is not None:
            pending_key = state.pending_probe
            state.pending_probe = None
            if refused:
                rec = state.probe_stats.setdefault(pending_key, ProbeRecord(action_label=pending_key))
                rec.refused += 1
            else:
                state.active_probe = pending_key

        if self._active_opener_tried and vis.step_diff >= 3.0 and not state.opening_escaped:
            state.opening_escaped = True
            self.lifecycle.meta.note_opener_success(self._active_opener_tried)
            self._active_opener_tried = None

        self._active_opener_tried = None if refused else self._last_opener_tried
        self._last_opener_tried = None

        if not refused and self._active_dispatched_act is not None and vis.step_diff >= 1.5:
            self._last_moving_action = self._active_dispatched_act
        self._active_dispatched_act = None if refused else self._prev_dispatched_act
        self._prev_dispatched_act = None
        self._active_any_act = None if refused else self._prev_any_act
        self._prev_any_act = None
        if self._active_any_act is not None:
            self._last_non_skip_act = self._active_any_act

        state.record_effect(
            obs.elapsed_s,
            vis.step_diff,
            refused,
            diff_bbox_999=vis.diff_bbox_999,
            screen_key=vis.screen_key,
        )

    def _opener_or_unstuck_action(self, state: GameState, obs: Observation, meta: dict[str, Any]) -> Action:
        """Generate menu-escape / Game-Over recovery actions without blocking."""
        if state.require_click_start and state.click_start_attempts < 5:
            state.click_start_attempts += 1
            if state.click_start_attempts == 1:
                cx, cy = state.width // 2, int(state.height * 0.55)
                self._last_opener_tried = "click_center"
                state.record_action(f"open:click_req({cx},{cy})")
                return make_click_sequence(cx, cy, state.width, state.height, meta={**meta, "mode": "opener_req_center"})
            targets = find_salient_targets(obs.image, state.width, state.height, max_targets=6)
            tx, ty = targets[self._salient_idx % len(targets)]
            self._salient_idx += 1
            self._last_opener_tried = "click_salient"
            state.record_action(f"open:salient_req({tx},{ty})")
            return make_click_sequence(tx, ty, state.width, state.height, meta={**meta, "mode": "opener_req_salient"})

        avoid = set(state.avoid_keys)
        safe_unstuck = [
            ("key", "Space"),
            ("click", 0.62),
            ("key", "Enter"),
            ("click", 0.38),
            ("key", "ArrowRight"),
            ("click", 0.76),
        ]
        safe_unstuck = [x for x in safe_unstuck if x[0] != "key" or str(x[1]) not in avoid] or safe_unstuck
        order = [c for c in self.lifecycle.meta.preferred_opener_order() if c not in avoid] or list(
            self.lifecycle.meta.preferred_opener_order()
        )
        if state.candidate_keys == [] and state.uses_mouse:
            order = [c for c in order if c.startswith("click")] or ["click_center", "click_salient"]
            safe_unstuck = [x for x in safe_unstuck if x[0] == "click"]
        elif not state.uses_mouse and not state.require_click_start and self._opener_idx < 8:
            non_click = [c for c in order if not c.startswith("click") and c not in avoid]
            fallback_keys = [k for k in ("Space", "Enter") if k not in avoid]
            order = non_click or fallback_keys or ["click_center", "click_salient"]
            extra_keys = [("key", k) for k in state.candidate_keys[:2] if k not in ("Space", "Enter", "ArrowRight") and k not in avoid]
            key_unstuck = [x for x in safe_unstuck if x[0] == "key"] + extra_keys
            if key_unstuck:
                safe_unstuck = key_unstuck
        step_mod = self._opener_idx % (len(order) + len(safe_unstuck))
        self._opener_idx += 1

        if step_mod < len(order):
            choice = order[step_mod]
            self._last_opener_tried = choice
            if choice in ("Space", "Enter"):
                state.record_action(f"open:{choice}")
                return Action("press_key", {"key": choice, "hold_ms": 120}, {**meta, "mode": "opener_key"})
            if choice == "click_center":
                cx, cy = state.width // 2, int(state.height * 0.55)
                state.record_action(f"open:click({cx},{cy})")
                return make_click_sequence(cx, cy, state.width, state.height, meta={**meta, "mode": "opener_center"})
            targets = find_salient_targets(obs.image, state.width, state.height, max_targets=6)
            tx, ty = targets[self._salient_idx % len(targets)]
            self._salient_idx += 1
            state.record_action(f"open:salient({tx},{ty})")
            return make_click_sequence(tx, ty, state.width, state.height, meta={**meta, "mode": "opener_salient"})

        kind, val = safe_unstuck[step_mod - len(order)]
        self._last_opener_tried = None
        if kind == "click":
            cx, cy = state.width // 2, int(state.height * float(val))
            state.record_action(f"unstuck:click({cx},{cy})")
            return make_click_sequence(cx, cy, state.width, state.height, meta={**meta, "mode": "unstuck_click"})
        state.record_action(f"unstuck:{val}")
        return Action("press_key", {"key": str(val), "hold_ms": 120}, {**meta, "mode": "unstuck_key"})

    def _probe_action(self, state: GameState, meta: dict[str, Any]) -> Action | None:
        if not state.probe_queue:
            return None
        key = state.probe_queue.pop(0)
        state.pending_probe = key
        state.record_action(f"probe:{key}")
        return build_sequence(
            [{"keys": [key], "duration_ms": 350}, {"keys": [], "buttons": [], "duration_ms": 0}],
            state.width,
            state.height,
            meta={**meta, "mode": "probe", "key": key},
        )

    def _reflex_explore_action(self, state: GameState, obs: Observation, meta: dict[str, Any]) -> Action:
        responsive = [k for k in state.responsive_keys() if k not in ("click", "move", "drag", "scroll")]
        keys = responsive or state.candidate_keys
        idx = self._explore_idx
        self._explore_idx += 1

        click_rec = state.probe_stats.get("click")
        clicks_dead = bool(click_rec is not None and click_rec.attempts >= 5 and click_rec.max_diff < 0.8)
        if state.uses_mouse and clicks_dead:
            sub = idx % 4
            cy = int(state.height * 0.52)
            if sub in (0, 2):
                tx = int(state.width * (0.22 if sub == 0 else 0.78))
                state.record_action(f"reflex_move:{tx},{cy}")
                return build_sequence(
                    [{"x": tx, "y": cy, "duration_ms": 450}],
                    state.width,
                    state.height,
                    meta={**meta, "mode": "reflex_move"},
                )
            if sub == 3 and keys:
                fb_keys = keys
                k_fb = fb_keys[(idx // 4) % len(fb_keys)]
                state.record_action(f"reflex:{k_fb}")
                return build_sequence(
                    [{"keys": [k_fb], "duration_ms": 450}, {"keys": [], "buttons": [], "duration_ms": 0}],
                    state.width,
                    state.height,
                    meta={**meta, "mode": "reflex_key"},
                )

        if state.uses_drag or (state.uses_mouse and clicks_dead):
            cy = int(state.height * 0.55)
            dy = int(state.height * (0.14 if idx % 2 == 0 else -0.14))
            x0, x1 = int(state.width * 0.35), int(state.width * 0.65)
            steps = [
                {"x": x0, "y": cy, "duration_frames": 1},
                {"buttons": ["left"], "x": x0, "y": cy, "duration_ms": 150},
                {"buttons": ["left"], "x": (x0 + x1) // 2, "y": cy + dy, "duration_ms": 300},
                {"buttons": ["left"], "x": x1, "y": cy - dy // 2, "duration_ms": 300},
                {"keys": [], "buttons": [], "duration_ms": 0},
            ]
            state.record_action("reflex_drag")
            return build_sequence(steps, state.width, state.height, meta={**meta, "mode": "reflex_drag"})

        if state.uses_mouse and (idx % 3 == 0 or not keys):
            targets = find_salient_targets(obs.image, state.width, state.height, max_targets=5)
            tx, ty = targets[idx % len(targets)]
            move_key = keys[idx % len(keys)] if keys else None
            hold_dur = [180, 320, 480, 650][idx % 4] if not keys else 450
            steps = [{"x": tx, "y": ty, "duration_frames": 1}]
            if move_key:
                steps.append({"keys": [move_key], "x": tx, "y": ty, "buttons": ["left"], "duration_ms": hold_dur})
            else:
                steps.append({"x": tx, "y": ty, "buttons": ["left"], "duration_ms": hold_dur})
            steps.append({"keys": [], "buttons": [], "duration_ms": 0})
            state.record_action(f"reflex_mouse:{tx},{ty}")
            return build_sequence(steps, state.width, state.height, meta={**meta, "mode": "reflex_mouse"})

        if not keys:
            state.record_action("wait")
            return Action("wait", {"duration_ms": 200}, {**meta, "mode": "reflex_wait"})
        k1 = keys[idx % len(keys)]
        fire_keys = [k for k in ("Space", "z", "x", "Enter") if k in state.candidate_keys and k != k1]
        combo = [k1, fire_keys[0]] if fire_keys and (idx % 2 == 0) else [k1]
        state.record_action(f"reflex:{'+'.join(combo)}")
        return build_sequence(
            [{"keys": combo, "duration_ms": 600}, {"keys": [], "buttons": [], "duration_ms": 0}],
            state.width,
            state.height,
            meta={**meta, "mode": "reflex_key"},
        )

    def _consume_coach(self, state: GameState, obs: Observation, meta: dict[str, Any], *, opening_diff: float = 0.0) -> None:
        adv = self.vlm.pop_coach_advice(state.game_index, obs.elapsed_s)
        if adv is None:
            return
        state.coach_goal = adv.plan
        state.coach_notes = f"[{adv.screen_state} | score={adv.score_text}] LEARNED: {adv.learned} | PLAN: {adv.plan}"
        sc = (adv.score_text or "").strip()
        if sc and sc != "?" and (
            not state.score_history
            or state.score_history[-1][1] != sc
            or (obs.elapsed_s - state.score_history[-1][0]) >= 3.0
        ):
            state.score_history.append((obs.elapsed_s, sc[:24]))
            if len(state.score_history) > 6:
                del state.score_history[:-6]
        rf = (getattr(adv, "reflect_line", "") or "").strip().strip("\"'")[:200]
        if rf and not re.match(r"(?i)^(none|n/?a|-|no\b|nothing)", rf) and rf not in state.reflections:
            state.reflections.append(rf)
            if len(state.reflections) > 3:
                del state.reflections[:-3]
        scr_txt = (adv.screen_state or "").strip()
        menu_screen = bool(_MENU_SCREEN_RE.search(scr_txt))
        self._paused_overlay = bool(menu_screen and re.search(r"\bpaus(e|ed)\b", scr_txt, re.I))
        if menu_screen:
            self._menu_memory.learn_menu(obs.image, obs.elapsed_s, state.static_steps)
            if (
                state.opening_escaped
                and self._paused_overlay
                and self._last_non_dir_key is not None
                and (obs.elapsed_s - self._last_non_dir_key[0]) <= 5.0
            ):
                self._note_pause_key(state, self._last_non_dir_key[1])
        elif re.match(r"(?i)^playing\b", scr_txt) and (
            bool(re.search(r"[1-9]", adv.score_text or "")) or opening_diff >= 1.2 or state.static_steps < 4
        ):
            state.opening_escaped = True
        self._coach_journal.append(
            f"t={obs.elapsed_s:.0f}s [{adv.screen_state} score={adv.score_text}] {adv.learned[:95]} -> {adv.plan[:140]}"
        )
        state.coach_updated_elapsed_s = obs.elapsed_s
        state.coach_scene_hash = adv.scene_hash
        code_raw = (getattr(adv, "code_text", "") or "").strip()
        if code_raw:
            low = code_raw.strip("`., ").lower()
            if low in ("none", "off", "stop"):
                if obs.elapsed_s >= self.ctl_min_elapsed_s or self._ctl_tracker.me() is not None:
                    self._ctl_offered = True
                self._controller = None
                self._pending_coach_code = None
                state.ctl_note = ""
            elif low in ("keep", "resume", "continue"):
                if self._controller is not None:
                    already_running = bool(
                        self._controller.on and not self._controller.stopped and not menu_screen
                    )
                    resumable = already_running or (
                        not menu_screen
                        and state.static_steps < 2
                        and self._controller.stopped in ("", "DONE", "on_menu", "scene_change", f"timeout {CTL_MAX_S:.0f}s")
                    )
                    if resumable:
                        self._controller.on = True
                        self._controller.renewed = obs.elapsed_s
                        self._controller.stopped = ""
                        self._controller.err = ""
                        self._controller.errors = 0
                        self._controller.dsl_errors = 0
                        self._controller.same_n = 0
                        self._controller.idle_ticks = 0
                        self._controller.last_progress = obs.elapsed_s
                        self._controller.cycle.clear()
                        self._controller.cycle_n = 0
                        state.ctl_note = ""
                    else:
                        why_no = self._controller.stopped or ("on_menu" if menu_screen else "screen_static")
                        state.ctl_note = (
                            f"cannot resume previous controller ({why_no}); write fixed CODE or CODE: none"
                        )
            else:
                min_ctl_s = self._ctl_unlock_s(state)
                if self._ctl_quick_deaths >= 2:
                    self._controller = None
                    self._pending_coach_code = None
                    state.ctl_note = "controller failed 2x in this game; disabled CODE in favor of Actor"
                elif menu_screen:
                    state.ctl_note = "on menu screen — handle menu first and write CODE: none"
                elif obs.elapsed_s < min_ctl_s and (state.intro_wait_s > 0 or self._ctl_tracker.me() is None):
                    if not state.candidate_keys and adv.elapsed_s >= state.intro_wait_s:
                        fn_pending, err_pending = compile_controller(code_raw)
                        if fn_pending is not None:
                            self._pending_coach_code = code_raw
                            state.ctl_note = (
                                f"waiting for t>={min_ctl_s:g}s or s.me() lock before installing CODE"
                            )
                        else:
                            self._pending_coach_code = None
                            state.ctl_note = f"previous CODE rejected: {err_pending}"
                    else:
                        self._pending_coach_code = None
                        state.ctl_note = (
                            f"waiting for t>={min_ctl_s:g}s or s.me() lock before installing CODE"
                        )
                else:
                    self._pending_coach_code = None
                    self._install_controller_source(state, obs, code_raw)
        compiled_act: Action | None = None
        act_clean = ""
        if adv.act_line and self._controller is None and (obs.elapsed_s - adv.elapsed_s) <= 14.0:
            act_clean = adv.act_line.strip()
            default_hold_ms = int(os.environ.get("GGA_DEFAULT_HOLD_MS", "1400"))
            compiled_act = compile_dsl(
                act_clean,
                state.width,
                state.height,
                default_hold_ms=default_hold_ms,
                meta={**meta, "mode": "coach_act", "dsl": act_clean[:80]},
                crop_box=adv.crop_box,
            )

        mode_tok = re.sub(r"[^a-z]", " ", (getattr(adv, "mode_line", "") or "").lower()).split()
        ctl_active = self._controller is not None and self._controller.on
        has_dir_grid = bool(state.controls.strip()) and (
            _ARROW_FOUR.issubset(state.candidate_keys) or _WASD_FOUR.issubset(state.candidate_keys)
        )
        allow_turn_ctl = state.uses_mouse or state.static_steps >= 2
        self._turn_live_prev, self._turn_live = self._turn_live, 0.0
        # Turn mode: pause fast Actor on mouse/static turn puzzles unless full 4-way arrow/WASD grid controls exist.
        if (
            mode_tok
            and mode_tok[0].startswith("turn")
            and compiled_act is not None
            and _has_mouse_command(act_clean)
            and allow_turn_ctl
            and not has_dir_grid
            and not ctl_active
            and not menu_screen
        ):
            self._turn_hold = True
            self._turn_act = (compiled_act, act_clean, state.game_index)
            self._turn_until = None
            self._turn_t = obs.elapsed_s
            self._turn_still = 0
            self._turn_live_frames = 0
            self._pending_coach_act = None
            self._coach_req_snap = None
        else:
            self._turn_hold = False
            self._turn_act = None
            self._turn_until = None
            self._turn_live_frames = 0
            if compiled_act is not None:
                snap = self._coach_req_snap
                self._coach_req_snap = None
                req_el = snap[0] if snap is not None else adv.elapsed_s
                req_crop = snap[1] if snap is not None else adv.crop_box
                req_vec = snap[2] if snap is not None else None
                check_crop = snap is not None or adv.crop_box is not None
                self._pending_coach_act = (compiled_act, act_clean, req_el, req_crop if check_crop else None, req_vec, check_crop)
        if self._trace_stderr:
            ctl_st = f"on({self._controller.stopped or 'run'})" if (self._controller and self._controller.on) else (
                self._controller.stopped if self._controller else "none"
            )
            self._trace(
                f"[TRACE t={obs.elapsed_s:.1f}s] COACH scr={adv.screen_state!r} score={adv.score_text!r} "
                f"mode={getattr(adv, 'mode_line', '')!r} act={act_clean[:50]!r} code={code_raw[:40]!r} ctl={ctl_st} note={state.ctl_note[:60]!r}"
            )

    @staticmethod
    def _vlm_repeat_streak(state: GameState) -> tuple[int, str]:
        if not state.action_history:
            return 0, ""
        last = state.action_history[-1]
        if not last.startswith("vlm:"):
            return 0, ""
        count = 0
        for item in reversed(state.action_history):
            if item == last:
                count += 1
            else:
                break
        return count, last[4:]

    @staticmethod
    def _vlm_oscillation_streak(state: GameState) -> tuple[int, str]:
        """Count trailing VLM actions cycling within at most 2 distinct commands."""
        if not state.action_history or not state.action_history[-1].startswith("vlm:"):
            return 0, ""
        distinct: list[str] = []
        count = 0
        for item in reversed(state.action_history):
            if not item.startswith("vlm:"):
                break
            if item not in distinct:
                if len(distinct) >= 2:
                    break
                distinct.append(item)
            count += 1
        return count, " / ".join(x[4:] for x in distinct)

    def _ctl_unlock_s(self, state: GameState) -> float:
        """Return earliest elapsed time at which AutoPILOT CODE may unlock for this game."""
        return max(self.ctl_min_elapsed_s, state.intro_wait_s + 1.5 if state.intro_wait_s > 0 else 0.0)

    def _install_controller_source(self, state: GameState, obs: Observation, code_raw: str) -> bool:
        """Compile, trial-validate, and activate a Coach pixel controller."""
        fn, err = compile_controller(code_raw)
        if fn is None:
            state.ctl_note = f"previous CODE rejected: {err}"
            return False
        samples = list(self._ctl_samples)
        if not samples:
            fallback_view = ctl_view_from_bytes(obs.image, crop_box=state.crop_box)
            if fallback_view is not None:
                samples = [(obs.elapsed_s, fallback_view)]
        trial_err = trial_controller(
            fn,
            code_raw,
            samples,
            self._ctl_tracker,
            state.width,
            state.height,
            crop_box=state.crop_box,
        )
        if trial_err:
            state.ctl_note = f"previous CODE failed trial: {trial_err}"
            return False
        self._ctl_offered = True
        self._controller = Controller(fn=fn, src=code_raw, t0=obs.elapsed_s)
        state.ctl_note = ""
        return True

    def _maybe_install_pending_controller(
        self,
        state: GameState,
        obs: Observation,
        *,
        confirmed_menu: bool,
        matched_menu: Any,
    ) -> None:
        """Promote validated Turn-1 CODE on pure-mouse games once maturity gates unlock."""
        if (
            self._pending_coach_code is None
            or state.candidate_keys
            or self._controller is not None
            or self._ctl_quick_deaths >= 2
            or confirmed_menu
            or matched_menu is not None
        ):
            return
        min_ctl_s = self._ctl_unlock_s(state)
        unlocked = obs.elapsed_s >= min_ctl_s or (state.intro_wait_s <= 0 and self._ctl_tracker.me() is not None)
        if not unlocked or (state.require_click_start and not state.opening_escaped):
            return
        pending_src = self._pending_coach_code
        self._pending_coach_code = None
        self._install_controller_source(state, obs, pending_src)

    def _maybe_probe_stalled_mouse(
        self,
        state: GameState,
        obs: Observation,
        meta: dict[str, Any],
    ) -> Action | None:
        """Probe drag, hover sweep, and multi-click patterns on stalled mouse-only games."""
        if state.noop_streak < 20:
            return None
        vals = self._parse_numeric_scores(state)
        if vals and vals[-1] > 0.0 and (len(vals) < 2 or vals[-1] >= vals[0]):
            return None
        self._last_untried_probe_s = obs.elapsed_s
        pats = ("drag_vert", "drag_horiz", "hover_sweep", "clicks_center")
        pat = pats[self._mouse_probe_idx % len(pats)]
        self._mouse_probe_idx += 1
        w, h = state.width, state.height
        cx, cy = w // 2, h // 2
        if pat == "drag_vert":
            steps = [
                {"x": cx, "y": int(h * 0.22), "buttons": ["left"], "duration_ms": 60},
                {"x": cx, "y": int(h * 0.82), "buttons": ["left"], "duration_ms": 550},
                {"x": cx, "y": int(h * 0.82), "buttons": [], "duration_ms": 0},
            ]
        elif pat == "drag_horiz":
            steps = [
                {"x": int(w * 0.22), "y": cy, "buttons": ["left"], "duration_ms": 60},
                {"x": int(w * 0.82), "y": cy, "buttons": ["left"], "duration_ms": 550},
                {"x": int(w * 0.82), "y": cy, "buttons": [], "duration_ms": 0},
            ]
        elif pat == "hover_sweep":
            steps = [
                {"x": int(w * 0.25), "y": cy, "buttons": [], "duration_ms": 380},
                {"x": int(w * 0.75), "y": cy, "buttons": [], "duration_ms": 380},
            ]
        else:
            tx, ty = int(w * 0.55), cy
            steps = [
                {"x": tx, "y": ty, "buttons": ["left"], "duration_ms": 70},
                {"x": tx, "y": ty, "buttons": [], "duration_ms": 90},
                {"x": tx, "y": ty, "buttons": ["left"], "duration_ms": 70},
                {"x": tx, "y": ty, "buttons": [], "duration_ms": 0},
            ]
        state.record_action(f"probe_mouse:{pat}")
        return build_sequence(steps, w, h, meta={**meta, "mode": "stalled_mouse_probe", "dsl": pat})

    def _maybe_probe_stalled_untried(
        self,
        state: GameState,
        obs: Observation,
        meta: dict[str, Any],
        *,
        confirmed_menu: bool,
    ) -> Action | None:
        """Probe an untested key or mouse pattern when score declines or stalls <=0 past t>=10s."""
        mouse_unlock = (
            not state.candidate_keys
            and state.uses_mouse
            and state.turn >= 18
            and state.noop_streak >= 20
        )
        if (
            (not state.opening_escaped and not mouse_unlock)
            or confirmed_menu
            or self._paused_overlay
            or self._controller is not None
            or self._turn_hold
            or (obs.elapsed_s < 10.0 and not mouse_unlock)
            or (obs.elapsed_s - self._last_untried_probe_s) < 4.0
        ):
            return None
        if not state.candidate_keys and state.uses_mouse:
            return self._maybe_probe_stalled_mouse(state, obs, meta)
        vals = self._parse_numeric_scores(state)
        declining = len(vals) >= 2 and vals[-1] < vals[0]
        stalled_nonpositive = len(vals) >= 2 and max(vals) <= 0.0
        if not (declining or stalled_nonpositive):
            return None
        skip_keys = set(state.avoid_keys) | set(state.pause_keys)
        if state.pending_probe:
            skip_keys.add(state.pending_probe)
        if state.active_probe:
            skip_keys.add(state.active_probe)
        candidates = [k for k in state.untried_keys(limit=12) if k not in skip_keys]
        if not candidates:
            return None
        dir_keys = _ARROW_FOUR | _WASD_FOUR
        non_dir = [k for k in candidates if k not in dir_keys and k != "Enter"]
        dirs = [k for k in candidates if k in dir_keys]
        if non_dir and (self._nondir_probe_streak < 2 or not dirs):
            key = non_dir[0]
            self._nondir_probe_streak += 1
        elif dirs:
            key = dirs[0]
            self._nondir_probe_streak = 0
        else:
            key = candidates[0]
            self._nondir_probe_streak = 0
        self._last_untried_probe_s = obs.elapsed_s
        state.pending_probe = key
        state.record_action(f"probe:{key}")
        return build_sequence(
            [{"keys": [key], "duration_ms": 350}, {"keys": [], "buttons": [], "duration_ms": 0}],
            state.width,
            state.height,
            meta={**meta, "mode": "stalled_untried_probe", "dsl": f"hold {key} 350"},
        )

    def _pick_coach_frames(self, obs: Observation, *, need_hist: bool) -> tuple[list[bytes], float | None]:
        """Select wide-gap historical frames (~8s and ~3s ago) plus NOW for Coach perception."""
        el = float(obs.elapsed_s)
        chosen: list[tuple[float, bytes]] = []
        ages_wanted = (8.0, 3.0) if need_hist else (3.0,)
        hist_src = list(self._frame_history)
        for age in ages_wanted:
            older = [f for f in hist_src if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        if not chosen and getattr(obs, "history", None):
            t_h, img_h = obs.history[-1]
            chosen.append((float(t_h), img_h))
        elif not chosen and self._prev_raw_jpeg is not None:
            chosen.append((float(self._prev_elapsed_s), self._prev_raw_jpeg))
        imgs = [img for _, img in chosen] + [obs.image]
        prev_age_s = max(0.0, el - chosen[-1][0]) if chosen else None
        return imgs, prev_age_s

    def _maybe_launch_coach(
        self,
        state: GameState,
        obs: Observation,
        vis: VisualMetrics,
        *,
        allow_periodic: bool = False,
        controller_active: bool = False,
    ) -> None:
        enable_ap = bool(getattr(self.vlm, "enable_autopilot", False))
        stateful_coach = bool(getattr(self.vlm, "coach_stateful", False))
        allow_concurrent = enable_ap or stateful_coach
        if not self.vlm.configured or self.vlm.coach_busy or (
            self.vlm.actor_busy and not (controller_active or allow_concurrent)
        ):
            return
        ctl_alert = enable_ap and bool(state.ctl_note)
        # Let Actor gather opening movement/diff context before launching routine Coach calls.
        if obs.elapsed_s < 3.0 and not ctl_alert:
            return
        since_last = obs.elapsed_s - self._last_coach_req_s
        min_ctl_s = self._ctl_unlock_s(state)
        ctl_matured = obs.elapsed_s >= min_ctl_s or (state.intro_wait_s <= 0 and self._ctl_tracker.me() is not None)
        post_intro_due = bool(
            enable_ap
            and state.intro_wait_s > 0
            and not self._post_intro_coached
            and obs.elapsed_s >= min_ctl_s
        )
        turn_due = bool(
            self._turn_hold
            and self._turn_act is None
            and self._turn_until is not None
            and obs.elapsed_s >= self._turn_until
            and (self._turn_still >= 2 or obs.elapsed_s >= self._turn_until + 2.5)
        )
        # Fire Coach every ~6s while controller runs or until post-maturity CODE decision, else coach_interval_s.
        post_maturity_ctl_due = (
            enable_ap
            and self._ctl_quick_deaths < 2
            and not self._ctl_offered
            and self._controller is None
            and ctl_matured
        )
        fast_ctl_due = bool(post_maturity_ctl_due and self.coach_min_gap_s <= 10.0 and since_last >= 3.5)
        if (
            since_last < self.coach_min_gap_s
            and not turn_due
            and not (post_intro_due and since_last >= 2.5)
            and not fast_ctl_due
        ):
            return
        interval = (
            min(self.coach_interval_s, self.coach_ctl_interval_s)
            if (controller_active or post_maturity_ctl_due)
            else self.coach_interval_s
        )
        periodic_due = (allow_periodic or controller_active or allow_concurrent) and (since_last >= interval)
        fallback_due = (
            since_last >= max(60.0, self.coach_interval_s * 2.5)
            if self._last_coach_req_s >= 0
            else obs.elapsed_s >= 60.0
        )
        initial_orientation = (not state.coach_notes) and (self._last_coach_req_s < 0)
        stuck_event = state.noop_streak >= 8 and since_last >= 8.0
        if not (
            periodic_due
            or fallback_due
            or initial_orientation
            or vis.is_scene_change
            or stuck_event
            or ctl_alert
            or turn_due
            or post_intro_due
            or fast_ctl_due
        ):
            return
        need_hist = (not state.coach_notes) or vis.is_scene_change
        imgs, prev_age_s = self._pick_coach_frames(obs, need_hist=need_hist)
        probe_summary = state.effect_summary()
        palette_report = (
            ctl_palette(self._ctl_cur, self._ctl_prev, tracker=self._ctl_tracker)
            if (enable_ap and self._ctl_cur is not None)
            else ""
        )
        controller_status = self._controller.status(obs.elapsed_s) if self._controller is not None else ""
        big_before_frame: tuple[float, bytes] | None = None
        if state.big_before is not None and (obs.elapsed_s - state.big_before[2]) <= 18.0:
            big_before_frame = (state.big_before[0], state.big_before[1])
        ask_reflect = bool(big_before_frame is not None or _DEATH_RE.search(state.coach_notes or ""))
        cycle_warn = self._screen_trail.route(obs.elapsed_s)
        rem_raw = (obs.info or {}).get("remaining_s")
        launched = self.vlm.trigger_coach(
            game_index=state.game_index,
            elapsed_s=obs.elapsed_s,
            scene_hash=vis.frame_hash,
            width=state.width,
            height=state.height,
            description=state.description,
            controls=state.controls,
            images=imgs,
            probe_report=probe_summary or "none yet",
            effect_log=state.effect_log,
            prev_notes="\n".join(self._coach_journal) or state.coach_notes,
            crop_box=state.crop_box,
            palette_report=palette_report,
            controller_status=controller_status,
            ctl_note=state.ctl_note,
            big_before_frame=big_before_frame,
            allow_think=(
                (not enable_ap)
                or bool(state.ctl_note)
                or (bool(state.coach_notes) and state.noop_streak >= 6)
                or self._turn_hold
                or (
                    not controller_active
                    and obs.elapsed_s >= min_ctl_s
                    and (bool(state.coach_notes) or obs.elapsed_s >= max(min_ctl_s, 6.5))
                )
            ),
            turn_note=(
                f"MODE=turns active ({self._turn_moves} moves played; Actor paused)."
                + (
                    f" Screen changed {self._turn_live_prev:.1f}% without input -> reply MODE: live if real-time."
                    if self._turn_live_prev >= 1.5
                    else ""
                )
                if self._turn_hold
                else ""
            ),
            allow_code=(
                (not enable_ap)
                or (
                    self._ctl_quick_deaths < 2
                    and ctl_matured
                )
            ),
            prev_age_s=prev_age_s,
            reflections=list(state.reflections),
            ask_reflect=ask_reflect,
            cycle_warning=cycle_warn,
            scene_changes=state.scene_changes,
            title=state.title,
            genre=state.genre,
            score_history=list(state.score_history),
            remaining_s=float(rem_raw) if rem_raw is not None else None,
            untried_keys=state.untried_keys() if obs.elapsed_s >= 3.0 else None,
            score_alert=self._score_dropping_alert(state),
        )
        if launched:
            self._last_coach_req_s = obs.elapsed_s
            snap_vec = state.last_frame_vec.copy() if state.last_frame_vec is not None else None
            self._coach_req_snap = (float(obs.elapsed_s), state.crop_box, snap_vec)
            state.big_before = None
            state.ctl_note = ""
            if post_intro_due:
                self._post_intro_coached = True

    def _take_verified_coach_act(
        self,
        state: GameState,
        obs: Observation,
        vis: VisualMetrics,
        cur_vec: np.ndarray,
    ) -> Action | None:
        """Consume pending Coach ACT only if age<=12s from request, crop/screen match (<2.1), and not noop."""
        cand = self._pending_coach_act
        self._pending_coach_act = None
        if cand is None:
            return None
        p_act, p_line, req_el, req_crop, req_vec, check_crop = cand
        dead_here = state.screen_noops.get(vis.screen_key, ())
        if not (0.0 <= obs.elapsed_s - req_el <= 12.0):
            return None
        if check_crop and req_crop != state.crop_box:
            return None
        if req_vec is not None and (cur_vec.shape != req_vec.shape or float(np.abs(req_vec - cur_vec).mean()) >= 2.1):
            return None
        if p_line[:40] in dead_here:
            return None
        return p_act

    @staticmethod
    def _extract_bridge_step(act: Action) -> dict[str, Any] | None:
        """Extract a safe 1-tick continuous steering/hold step (never clicks or single taps)."""
        if act.tool != "sequence":
            return None
        steps = (act.params or {}).get("steps")
        if not isinstance(steps, list) or not steps:
            return None
        continuous_keys = {"w", "a", "s", "d", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"}
        chosen: dict[str, Any] | None = None
        for st in steps:
            if not isinstance(st, dict):
                continue
            if st.get("buttons"):
                return None
            keys = [str(k) for k in (st.get("keys") or [])]
            dur_ms = int(st.get("duration_ms") or 0)
            if any(k not in continuous_keys for k in keys):
                return None
            if keys and dur_ms >= 350:
                chosen = {"keys": keys, "duration_ms": 200}
            elif not keys and "x" in st and "y" in st and dur_ms >= 300:
                chosen = {"x": int(st["x"]), "y": int(st["y"]), "duration_ms": 200}
        return chosen

    @staticmethod
    def _extract_ptr_px(act: Action) -> tuple[int, int] | None:
        p = act.params or {}
        if "x" in p and "y" in p:
            return int(round(float(p["x"]))), int(round(float(p["y"])))
        if isinstance(p.get("steps"), list):
            pts = [(s["x"], s["y"]) for s in p["steps"] if isinstance(s, dict) and "x" in s and "y" in s]
            if pts:
                return int(round(float(pts[-1][0]))), int(round(float(pts[-1][1])))
        return None

    @staticmethod
    def _update_crop(state: GameState, image_bytes: bytes) -> None:
        if state.crop_full:
            state.crop_box = None
            return
        kind, box = inspect_game_crop(image_bytes)
        if kind == "full":
            state.crop_full = True
            state.crop_union = None
            state.crop_box = None
            return
        if kind == "blank" or box is None:
            return
        if state.crop_union is None:
            state.crop_union = box
        else:
            u0, u1, u2, u3 = state.crop_union
            state.crop_union = (min(u0, box[0]), min(u1, box[1]), max(u2, box[2]), max(u3, box[3]))
        ux0, uy0, ux1, uy1 = state.crop_union
        if (ux1 - ux0) * (uy1 - uy0) > 0.85 * max(1, state.width * state.height):
            state.crop_box = None
        else:
            state.crop_box = state.crop_union

    @staticmethod
    def _action_cmd_hint(act: Action) -> str:
        if act.tool == "press_key":
            return str((act.params or {}).get("key", ""))
        if act.tool == "sequence":
            keys: list[str] = []
            for st in (act.params or {}).get("steps") or []:
                if isinstance(st, dict):
                    keys.extend(str(k) for k in (st.get("keys") or []))
            return " ".join(keys)
        return ""

    def _step_controller(
        self,
        state: GameState,
        obs: Observation,
        vis: VisualMetrics,
        meta: dict[str, Any],
    ) -> Action | None:
        ctl = self._controller
        if ctl is None or not ctl.on or self._ctl_cur is None:
            return None
        if (obs.last_action or {}).get("ok") is False and self._last_ran_mode in ("controller", "ctl_keep"):
            ctl.on = False
            ctl.stopped = "refused"
            state.ctl_note = f"controller cmd refused: {(obs.last_action or {}).get('error', 'refused')}"
            return None
        if ctl.n >= 2:
            ctl.still = ctl.still + 1 if ctl_still(self._ctl_cur, self._ctl_prev) else 0
            if ctl.still == 0:
                ctl.last_progress = obs.elapsed_s
            elif (obs.elapsed_s - ctl.last_progress) > 20.0:
                ctl.on = False
                ctl.stopped = "stalled 20s"
                self._record_ctl_quick_death(obs.elapsed_s, 1)
                state.ctl_note = "stalled 20s (no sustained visual progress); write pixel-reactive CODE or CODE: none"
                return None
            if ctl.still >= CTL_STILL:
                ctl.on = False
                ctl.stopped = f"still {CTL_STILL}x"
                life_s = obs.elapsed_s - ctl.t0
                if life_s <= 6.0 and ctl.n >= 3:
                    self._record_ctl_quick_death(obs.elapsed_s, 1)
                state.ctl_note = f"{ctl.stopped} after {life_s:.1f}s; inspect obstacle/game_over or write CODE: none"
                return None
        if (obs.elapsed_s - ctl.renewed) > CTL_MAX_S:
            ctl.on = False
            ctl.stopped = f"timeout {CTL_MAX_S:.0f}s"
            state.ctl_note = ctl.stopped
            return None

        line, why = ctl.call(self._ctl_cur, self._ctl_prev, obs.elapsed_s, tracker=self._ctl_tracker)
        if why:
            if ctl.errors >= CTL_MAX_ERR:
                ctl.on = False
                ctl.stopped = f"errors ({why})"
                state.ctl_note = f"controller errors: {why}"
            return None
        if line and line.upper() == "DONE":
            ctl.on = False
            ctl.stopped = "DONE"
            state.ctl_note = "controller returned DONE"
            return None

        prog_left = float(getattr(obs, "program_left_s", 0.0) or 0.0)
        if line == "":
            if prog_left <= 0.20:
                ctl.idle_ticks += 1
                if ctl.idle_ticks >= 3:
                    if ctl.idle_ticks >= 10:
                        state.ctl_note = "controller idle with no running input; fix detection or write CODE: none"
                    if ctl.idle_ticks >= 15:
                        ctl.on = False
                        ctl.stopped = "idle"
                    return None
            else:
                ctl.idle_ticks = 0
            if self.vlm.check_ready():
                self._maybe_launch_coach(state, obs, vis, allow_periodic=True, controller_active=True)
            skip_act = Action("skip", {}, {**meta, "mode": "ctl_keep", "ctl": (ctl.last or "keep")[:60]})
            return self._dispatch(state, obs, vis, skip_act, launch_coach=False)

        ctl.idle_ticks = 0
        if line == ctl.last and (obs.elapsed_s - ctl.last_t) < CTL_RESEND_S and prog_left > 0.25:
            if self.vlm.check_ready():
                self._maybe_launch_coach(state, obs, vis, allow_periodic=True, controller_active=True)
            skip_act = Action("skip", {}, {**meta, "mode": "ctl_keep", "ctl": (ctl.last or "keep")[:60]})
            return self._dispatch(state, obs, vis, skip_act, launch_coach=False)

        if has_opposing_dirs(line):
            ctl.dsl_errors += 1
            ctl.err = f"bad DSL: opposing directions in {line[:40]}"
            if ctl.dsl_errors >= CTL_MAX_ERR:
                ctl.on = False
                ctl.stopped = "bad DSL (opposing)"
                state.ctl_note = ctl.err
            return None

        default_hold_ms = int(os.environ.get("GGA_DEFAULT_HOLD_MS", "1400"))
        compiled = compile_dsl(
            line,
            state.width,
            state.height,
            default_hold_ms=default_hold_ms,
            meta={**meta, "mode": "controller", "ctl": line[:70]},
            crop_box=state.crop_box,
        )
        if compiled is None:
            ctl.dsl_errors += 1
            ctl.err = f"bad DSL: {line[:60]}"
            if ctl.dsl_errors >= CTL_MAX_ERR:
                ctl.on = False
                ctl.stopped = "bad DSL"
                state.ctl_note = ctl.err
            return None
        if state.opening_escaped and state.pause_keys and any(k in state.pause_keys for k in _action_keys(compiled)):
            ctl.dsl_errors += 1
            ctl.err = f"pause key blocked: {line[:50]}"
            state.ctl_note = (
                f"controller emitted learned pause key {state.pause_keys}; remove it from CODE or write CODE: none"
            )
            if ctl.dsl_errors >= CTL_MAX_ERR:
                ctl.on = False
                ctl.stopped = "pause_key"
            return None

        ctl.cycle.append(line)
        is_osc = (
            len(ctl.cycle) == 4
            and ctl.cycle[-1] == ctl.cycle[-3]
            and ctl.cycle[-2] == ctl.cycle[-4]
            and ctl.cycle[-1] != ctl.cycle[-2]
        )
        ctl.cycle_n = ctl.cycle_n + 1 if is_osc else 0
        ctl.same_n = ctl.same_n + 1 if line == ctl.last else 1
        repeat_cap = 14 if ("Mouse" in line or line.startswith("move ")) else 8
        score_vals = self._parse_numeric_scores(state)
        score_stagnant = (
            (not score_vals)
            or max(score_vals) <= 0.0
            or (len(score_vals) >= 2 and score_vals[-1] < score_vals[0])
        )
        osc_stuck = ctl.cycle_n >= repeat_cap and state.noop_streak >= 16 and score_stagnant
        if (ctl.still == 0 and ctl.same_n >= repeat_cap) or osc_stuck:
            if (obs.elapsed_s - ctl.t0) <= 6.0 or score_stagnant:
                self._record_ctl_quick_death(obs.elapsed_s, 1)
            ctl.on = False
            why_rep = "oscillating" if osc_stuck and ctl.same_n < repeat_cap else "repeat"
            ctl.stopped = f"stuck_{why_rep} {max(ctl.same_n, ctl.cycle_n)}x"
            state.ctl_note = (
                f"controller looped {line!r} ({ctl.stopped}); write pixel-reactive branching or CODE: none"
            )
            return None

        ctl.errors = 0
        ctl.dsl_errors = 0
        ctl.last = line
        ctl.last_t = obs.elapsed_s
        state.record_action(f"ctl:{line[:40]}", vis.screen_key)
        if self.vlm.check_ready():
            self._maybe_launch_coach(state, obs, vis, allow_periodic=True, controller_active=True)
        return self._dispatch(state, obs, vis, compiled, launch_coach=False)

    def _dispatch(
        self,
        state: GameState,
        obs: Observation,
        vis: VisualMetrics,
        act: Action,
        *,
        launch_coach: bool = True,
    ) -> Action:
        ptr = self._extract_ptr_px(act)
        if ptr is not None:
            self._last_ptr_px = ptr
        self._prev_raw_jpeg = obs.image
        self._prev_elapsed_s = obs.elapsed_s
        self._frame_history.append((float(obs.elapsed_s), obs.image))
        mode = str((act.meta or {}).get("mode", ""))
        self._prev_dispatched_act = act if (act.tool != "skip" and mode == "vlm_actor") else None
        if act.tool != "skip":
            lbl = str((act.meta or {}).get("dsl") or mode or act.tool)[:48]
            self._prev_any_act = (act, lbl)
            if mode not in ("menu_replay", "opener_key", "unstuck_key"):
                sk = _single_key_from_action(act)
                if sk:
                    self._last_non_replay_key = (obs.elapsed_s, sk)
                    if sk not in (_ARROW_FOUR | _WASD_FOUR):
                        self._last_non_dir_key = (obs.elapsed_s, sk)
        else:
            self._prev_any_act = None
        if act.tool != "skip":
            self._last_ran_cmd = self._action_cmd_hint(act)
        elif float(getattr(obs, "program_left_s", 0.0) or 0.0) <= 0.1:
            self._last_ran_cmd = ""
        if mode != "ctl_keep" and (act.tool != "skip" or mode != "skip_running"):
            self._last_ran_mode = mode
        if mode == "coach_act" and self._paused_overlay:
            ckeys = _action_keys(act)
            if ckeys and (not state.pause_keys or any(k in state.pause_keys for k in ckeys)):
                self._pause_unpause_t = max(self._pause_unpause_t, float(obs.elapsed_s))
        if mode in (
            "menu_replay",
            "opener_key",
            "opener_center",
            "opener_salient",
            "opener_req_center",
            "opener_req_salient",
            "unstuck_key",
            "unstuck_click",
            "coach_act",
            "turn_coach",
        ):
            self._min_actor_frame_s = max(self._min_actor_frame_s, float(obs.elapsed_s))
        if self._trace_stderr:
            esc_now = bool(state.opening_escaped)
            mode_changed = mode != self._trace_last_mode
            esc_flipped = esc_now and not self._trace_was_escaped
            if (
                state.turn <= 6
                or state.turn % 15 == 0
                or mode_changed
                or esc_flipped
                or (act.tool != "skip" and mode in ("opener_key", "opener_center", "opener_salient", "coach_act", "turn_coach", "menu_replay"))
            ):
                dsl_lbl = str((act.meta or {}).get("dsl") or act.tool)[:50]
                self._trace(
                    f"[TRACE t={obs.elapsed_s:.1f}s] STEP t={state.turn} esc={int(esc_now)} diff={vis.step_diff:.1f} "
                    f"st={state.static_steps} noop={state.noop_streak} mode={mode!r} dsl={dsl_lbl!r}"
                )
            self._trace_last_mode = mode
            self._trace_was_escaped = esc_now
        if launch_coach:
            self._maybe_launch_coach(state, obs, vis)
        return act

    def _maybe_launch_actor(
        self,
        state: GameState,
        obs: Observation,
        step_diff: float = 999.0,
        screen_key: str = "",
    ) -> bool:
        last_err = None
        if obs.last_action and obs.last_action.get("ok") is False:
            last_err = str(obs.last_action.get("error", "refused"))
        rep_count, last_dsl = self._vlm_repeat_streak(state)
        if rep_count < 2 and state.noop_streak >= 2:
            osc_count, osc_dsl = self._vlm_oscillation_streak(state)
            if osc_count >= 4:
                rep_count, last_dsl = osc_count, osc_dsl
        next_launch = self._actor_launches + 1
        # Attach previous frame on opening, after no-ops, large jumps, or every 3rd launch so Actor perceives trajectories.
        send_prev = (
            self._prev_raw_jpeg is not None
            and step_diff >= 1.2
            and (state.turn <= 2 or state.noop_streak >= 2 or step_diff >= 5.0 or (next_launch % 6 == 0))
        )
        cursor_xy_999 = (
            px_to_grid_999(
                self._last_ptr_px[0],
                self._last_ptr_px[1],
                state.width,
                state.height,
                crop_box=state.crop_box,
            )
            if self._last_ptr_px is not None
            else None
        )
        menu_hint = (
            "menu=click Easy/Cadet/Beginner mode if modes shown, else Play/Start"
            if (state.require_click_start and not state.opening_escaped and state.turn <= 3)
            else ""
        )
        actor_extra: dict[str, Any] = {}
        if send_prev:
            actor_extra["prev_age_s"] = max(0.0, obs.elapsed_s - self._prev_elapsed_s)
        if state.reflections:
            actor_extra["reflections"] = list(state.reflections)
        cycle_warn = self._screen_trail.route(obs.elapsed_s)
        if cycle_warn:
            actor_extra["cycle_warning"] = cycle_warn
        if state.title:
            actor_extra["title"] = state.title
        if state.genre:
            actor_extra["genre"] = state.genre
        untried = state.untried_keys() if obs.elapsed_s >= 3.0 else []
        if untried:
            actor_extra["untried_keys"] = untried
        dead_in = state.dead_inputs()
        if dead_in:
            actor_extra["dead_inputs"] = dead_in
        score_alert = self._score_dropping_alert(state)
        if score_alert:
            actor_extra["score_alert"] = score_alert
        launched = self.vlm.trigger_actor(
            game_index=state.game_index,
            elapsed_s=obs.elapsed_s,
            remaining_s=float((obs.info or {}).get("remaining_s", 0.0)),
            width=state.width,
            height=state.height,
            description=state.description,
            controls=state.controls,
            image_bytes=obs.image,
            prev_image_bytes=self._prev_raw_jpeg if send_prev else None,
            coach_summary=state.coach_notes,
            responsive_keys=state.responsive_keys(),
            effect_log=state.effect_log,
            noop_streak=state.noop_streak,
            last_action_err=last_err,
            repeat_count=rep_count,
            last_dsl=last_dsl,
            cursor_xy_999=cursor_xy_999,
            recent_noops=list(state.recent_noops),
            dead_on_screen=list(state.screen_noops.get(screen_key, ())) if screen_key else None,
            crop_box=state.crop_box,
            menu_hint=menu_hint,
            **actor_extra,
        )
        if launched:
            self._actor_launches = next_launch
        return launched

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        t_start = time.monotonic()
        try:
            state, is_new_game, is_reload = self.lifecycle.update(obs)
            if is_new_game or is_reload:
                self._prev_raw_jpeg = None
                self._prev_elapsed_s = 0.0
                self._frame_history.clear()
                self._screen_trail.clear()
                self._last_opener_tried = None
                self._active_opener_tried = None
                self._opener_idx = 0
                self._salient_idx = 0
                self._explore_idx = 0
                self._last_coach_req_s = -999.0
                self._coach_req_snap = None
                self._pending_coach_act = None
                self._last_ptr_px = None
                self._actor_launches = 0
                self._last_bridge_step = None
                self._bridge_count = 0
                self._controller = None
                self._ctl_cur = None
                self._ctl_prev = None
                self._ctl_samples.clear()
                self._last_untried_probe_s = -999.0
                self._last_ran_cmd = ""
                self._last_ran_mode = ""
                if is_new_game:
                    self._coach_journal.clear()
                else:
                    # Browser reload within same game: keep durable LEARNED facts & reflections, drop stale SCREEN/PLAN.
                    self._coach_journal = collections.deque(list(self._coach_journal)[-2:], maxlen=4)
                    if "LEARNED:" in state.coach_notes:
                        learned_part = state.coach_notes.split("LEARNED:", 1)[1].split("| PLAN:", 1)[0].strip()
                        state.coach_notes = f"LEARNED: {learned_part}" if learned_part else ""
                    else:
                        state.coach_notes = ""
                self._prev_dispatched_act = None
                self._active_dispatched_act = None
                self._last_moving_action = None
                self._menu_memory.reset()
                self._prev_any_act = None
                self._active_any_act = None
                self._last_non_skip_act = None
                self._turn_hold = False
                self._turn_act = None
                self._turn_t = 0.0
                self._turn_until = None
                self._turn_still = 0
                self._turn_moves = 0
                self._turn_live = 0.0
                self._turn_live_prev = 0.0
                self._turn_live_frames = 0
                self._trace_last_mode = ""
                self._trace_was_escaped = False
                self._min_actor_frame_s = -1.0
                self._last_non_replay_key = None
                self._last_non_dir_key = None
                self._last_menu_replay = None
                self._paused_overlay = False
                self._pause_unpause_t = -10.0
                self._pause_guard_streak = 0
                self._pending_coach_code = None
                self._ctl_offered = False
                self._ctl_quick_deaths = 0
                self._ctl_disabled_s = -999.0
                self._mouse_probe_idx = 0
                self._nondir_probe_streak = 0
                self._post_intro_coached = False
                self._ctl_tracker.reset()
                if is_new_game:
                    self._ctl_tracker.prior = None
                self.vlm.reset_epoch()
                if self._trace_stderr:
                    self._trace(
                        f"[TRACE init] new={int(is_new_game)} reload={int(is_reload)} title={state.title!r} "
                        f"keys={state.candidate_keys} mouse={state.uses_mouse} req_click={state.require_click_start} "
                        f"intro={state.intro_wait_s}s avoid={state.avoid_keys}"
                    )

            old_crop = state.crop_box
            self._update_crop(state, obs.image)
            if state.crop_box != old_crop:
                self._ctl_samples.clear()
            vis, cur_vec = compute_visual_metrics(
                obs.image,
                obs.frames,
                state.last_frame_vec,
                state.opening_frame_vec,
                crop_box=state.crop_box,
                viewport_size=(state.width, state.height),
            )
            if is_new_game or state.opening_frame_vec is None:
                state.opening_frame_vec = cur_vec
            state.last_frame_vec = cur_vec

            self._update_feedback(state, obs, vis)
            self._screen_trail.observe(obs.elapsed_s, cur_vec, state.active_action_label)

            prev_static_steps = state.static_steps
            if vis.is_static:
                state.static_steps += 1
            else:
                state.static_steps = 0
                if vis.opening_diff >= 2.5:
                    state.opening_escaped = True
            if (not vis.is_scene_change) and prev_static_steps >= 1 and vis.step_diff >= 4.5 and state.turn >= 2:
                self._min_actor_frame_s = max(self._min_actor_frame_s, float(obs.elapsed_s) - 0.01)
            if vis.is_scene_change:
                state.scene_changes += 1
                self._min_actor_frame_s = max(self._min_actor_frame_s, float(obs.elapsed_s) - 0.01)
                self._ctl_samples.clear()
                if self._prev_raw_jpeg is not None:
                    state.big_before = (self._prev_elapsed_s, self._prev_raw_jpeg, obs.elapsed_s)
                if self._controller is not None and self._controller.on:
                    life_s = obs.elapsed_s - self._controller.t0
                    if life_s <= 6.0 and self._controller.n >= 3:
                        self._record_ctl_quick_death(
                            obs.elapsed_s,
                            2 if self._ctl_tracker.me() is None else 1,
                        )
                        recent_cmds = [c or "(keep)" for c, _ in list(self._controller.trace)[-4:]]
                        state.ctl_note = (
                            f"controller died quickly ({life_s:.1f}s) after cmds={recent_cmds}; "
                            + (
                                "s.me() unlocked — disabled CODE in favor of Actor"
                                if self._ctl_quick_deaths >= 2
                                else "inspect Big-Before frame and fix logic or write CODE: none"
                            )
                        )
                        self._controller = None
                    else:
                        self._controller.on = False
                        self._controller.stopped = "scene_change"

            self._maybe_refresh_ctl_cooldown(state, obs.elapsed_s)
            if getattr(self.vlm, "enable_autopilot", False) and self._ctl_quick_deaths < 2 and obs.elapsed_s >= state.intro_wait_s:
                ctl_view = ctl_view_from_bytes(obs.image, crop_box=state.crop_box)
                if ctl_view is not None:
                    self._ctl_prev, self._ctl_cur = self._ctl_cur, ctl_view
                    self._ctl_samples.append((obs.elapsed_s, ctl_view))
                    self._ctl_tracker.update(
                        self._ctl_cur,
                        obs.elapsed_s,
                        cmd=self._last_ran_cmd,
                        scene_change=vis.is_scene_change,
                    )

            meta: dict[str, Any] = {
                "g": state.game_index,
                "t": state.turn,
                "diff": round(vis.step_diff, 2),
                "static": state.static_steps,
            }
            if self.vlm.configured:
                meta["vlm"] = f"{self.vlm.total_ok}/{self.vlm.total_calls}"
                if self.vlm.last_error:
                    meta["vlm_err"] = self.vlm.last_error[:48]

            self._consume_coach(state, obs, meta, opening_diff=vis.opening_diff)
            if self._paused_overlay and state.coach_updated_elapsed_s < obs.elapsed_s and vis.step_diff >= 2.5:
                self._paused_overlay = False
                if state.coach_notes.startswith("["):
                    state.coach_notes = re.sub(r"^\[[^\]]*\]", "[resumed]", state.coach_notes, count=1)
            self._turn_still = (self._turn_still + 1) if vis.step_diff < 1.0 else 0

            replay_src_act = self._last_non_skip_act[0] if self._last_non_skip_act else None
            replay_src_lbl = self._last_non_skip_act[1] if self._last_non_skip_act else ""
            scr_hdr = (
                state.coach_notes.split("]", 1)[0].split("|", 1)[0]
                if state.coach_notes.startswith("[")
                else ""
            )
            confirmed_menu = bool(
                (state.require_click_start and not state.opening_escaped)
                or _MENU_SCREEN_RE.search(scr_hdr)
            )
            is_static_screen = bool(vis.is_static or (len(obs.frames) >= 2 and vis.intra_diff < 0.8))
            matched_menu = self._menu_memory.observe(
                obs.image,
                obs.elapsed_s,
                replay_src_act,
                replay_src_lbl,
                is_static=is_static_screen,
                is_scene_change=vis.is_scene_change,
                confirmed_menu=(confirmed_menu and not self._paused_overlay),
            )
            if matched_menu is not None:
                self._turn_hold = False
                self._turn_act = None
                self._turn_until = None
                if self._controller is not None and self._controller.on:
                    self._controller.on = False
                    self._controller.stopped = "on_menu"
                if state.turn >= 2 and not self._paused_overlay:
                    menu_starved = self._menu_memory.force_coach or self._menu_memory.replays_here >= 2
                    rep = self._menu_memory.next_replay(state.turn)
                    if rep is not None:
                        rep_act, rep_lbl = rep
                        rep_key = _single_key_from_action(rep_act)
                        if (
                            state.opening_escaped
                            and rep_key
                            and self._last_menu_replay is not None
                            and self._last_menu_replay[2] == id(matched_menu)
                            and (obs.elapsed_s - self._last_menu_replay[0]) <= 4.0
                            and self._last_menu_replay[1] == rep_key
                            and self._last_non_replay_key is not None
                            and self._last_non_replay_key[1] == rep_key
                            and self._last_non_replay_key[0] >= self._last_menu_replay[0]
                        ):
                            self._note_pause_key(state, rep_key)
                        if not (state.opening_escaped and rep_key and rep_key in state.pause_keys):
                            self._last_menu_replay = (obs.elapsed_s, rep_key or "", id(matched_menu))
                            act = Action(
                                rep_act.tool,
                                copy.deepcopy(rep_act.params),
                                {**meta, "mode": "menu_replay", "dsl": rep_lbl[:40]},
                            )
                            state.record_action("menu_replay", vis.screen_key)
                            self._menu_memory.force_coach = False
                            return self._dispatch(state, obs, vis, act, launch_coach=menu_starved)
                    else:
                        self._menu_memory.force_coach = False

            # 1. Opening screen (offline VLM) or prolonged repeated stalemate
            vlm_ready = self.vlm.check_ready()
            rep_count, _ = self._vlm_repeat_streak(state)
            if not vlm_ready:
                need_click_start = state.require_click_start and state.click_start_attempts < 3 and state.turn <= 4
                if need_click_start or (not state.opening_escaped and state.turn <= 8 and vis.opening_diff < 1.5) or state.static_steps >= 6:
                    return self._dispatch(state, obs, vis, self._opener_or_unstuck_action(state, obs, meta), launch_coach=False)
            elif (
                not self._turn_hold
                and (
                    (not state.opening_escaped and state.static_steps >= 8 and rep_count >= 3 and state.turn % 2 == 0)
                    or (state.opening_escaped and state.static_steps >= 16 and rep_count >= 5 and state.turn % 3 == 0)
                )
            ):
                return self._dispatch(state, obs, vis, self._opener_or_unstuck_action(state, obs, meta), launch_coach=False)

            # 1b. Closed-loop 5Hz AutoPILOT pixel controller (runs before skip_running for real-time reaction)
            self._maybe_install_pending_controller(
                state, obs, confirmed_menu=confirmed_menu, matched_menu=matched_menu
            )
            ctl_act = self._step_controller(state, obs, vis, meta)
            if ctl_act is not None:
                self._turn_hold = False
                self._turn_act = None
                self._turn_live_frames = 0
                return ctl_act

            # 1c. Turns mode: pause fast Actor on mouse-driven turn puzzles/strategy; play only Coach ACT cleanly.
            if self._controller is not None and self._controller.on:
                self._turn_hold = False
                self._turn_act = None
                self._turn_live_frames = 0
            elif self._turn_hold and vlm_ready:
                if (
                    self._turn_act is None
                    and not self.vlm.coach_busy
                    and (obs.elapsed_s - self._turn_t) > 16.0
                ):
                    self._turn_hold = False
                    self._turn_until = None
                elif self._turn_act is not None and self._turn_act[2] == state.game_index:
                    t_act, t_lbl, _ = self._turn_act
                    self._turn_act = None
                    self._turn_moves += 1
                    prog_s = _action_program_s(t_act, float((obs.info or {}).get("fps") or 20.0))
                    self._turn_until = obs.elapsed_s + max(0.3, prog_s) + 1.0
                    self._turn_still = 0
                    self._turn_live_frames = 0
                    self._turn_t = obs.elapsed_s
                    t_act.meta = {**meta, "mode": "turn_coach", "dsl": t_lbl[:80]}
                    self._bridge_count = 0
                    self._last_bridge_step = self._extract_bridge_step(t_act)
                    state.record_action("turn_coach", vis.screen_key)
                    return self._dispatch(state, obs, vis, t_act, launch_coach=False)
                else:
                    if self._turn_until is not None and obs.elapsed_s >= self._turn_until + 1.8 and vis.step_diff >= 3.0:
                        self._turn_live_frames += 1
                    else:
                        self._turn_live_frames = 0
                    if self._turn_until is not None and obs.elapsed_s >= self._turn_until + 2.0:
                        self._turn_live = max(self._turn_live, vis.step_diff)
                    if self._turn_live_frames >= 4:
                        self._turn_live_prev = max(self._turn_live_prev, self._turn_live, vis.step_diff)
                        self._turn_hold = False
                        self._turn_until = None
                        self._turn_live_frames = 0
                    else:
                        self._maybe_launch_coach(state, obs, vis, allow_periodic=True)
                        state.record_skip()
                        return self._dispatch(
                            state,
                            obs,
                            vis,
                            Action("skip", {}, {**meta, "mode": "turn_wait"}),
                            launch_coach=False,
                        )

            # 2. Active sequence running cleanly -> pre-fetch Actor and skip without interrupting
            prog_left = float(getattr(obs, "program_left_s", 0.0) or 0.0)
            if prog_left > 0.25 and not vis.is_scene_change and matched_menu is None:
                allow_concurrent = bool(
                    getattr(self.vlm, "enable_autopilot", False) or getattr(self.vlm, "coach_stateful", False)
                )
                if prog_left <= 1.0 and vlm_ready and not self.vlm.actor_busy:
                    self._maybe_launch_actor(state, obs, vis.step_diff, vis.screen_key)
                if allow_concurrent or prog_left >= 1.8:
                    self._maybe_launch_coach(state, obs, vis, allow_periodic=True)
                state.record_skip()
                return self._dispatch(
                    state,
                    obs,
                    vis,
                    Action("skip", {}, {**meta, "mode": "skip_running", "left": round(prog_left, 2)}),
                    launch_coach=False,
                )

            # 3. Initial lightweight control probe if VLM is offline/warming up
            if state.turn <= 10 and state.probe_queue and not vlm_ready:
                probe = self._probe_action(state, meta)
                if probe is not None:
                    return self._dispatch(state, obs, vis, probe, launch_coach=False)

            # 4. System 2 Actor decision (with a387 pixel-verified guarded stall recovery)
            osc_count, _ = self._vlm_oscillation_streak(state)
            stagnant_repeat = (
                (rep_count >= 8 and (state.noop_streak >= 6 or (vis.step_diff < 1.5 and state.noop_streak >= 3)))
                or (state.opening_escaped and vis.is_static and state.noop_streak >= 10 and osc_count >= 6)
            )
            refused_prev = bool(obs.last_action and obs.last_action.get("ok") is False)
            if not refused_prev and (
                self._paused_overlay or state.noop_streak >= 3 or (rep_count >= 5 and vis.is_static) or stagnant_repeat
            ):
                p_act = self._take_verified_coach_act(state, obs, vis, cur_vec)
                if p_act is not None:
                    p_act, _, p_rec = self._guard_pause_action(state, obs, vis, p_act, "coach_act", "coach_act", meta, confirmed_menu)
                    self._bridge_count = 0
                    self._last_bridge_step = self._extract_bridge_step(p_act)
                    state.record_action(p_rec, vis.screen_key)
                    return self._dispatch(state, obs, vis, p_act)
            stalled_probe = (
                self._maybe_probe_stalled_untried(state, obs, meta, confirmed_menu=confirmed_menu)
                if not refused_prev
                else None
            )
            if stalled_probe is not None:
                return self._dispatch(state, obs, vis, stalled_probe)
            truly_static = state.turn == 1 or not state.opening_escaped or (vis.is_static and state.static_steps >= 2)
            if vlm_ready and not stagnant_repeat:
                dec = self._pop_fresh_actor(state)
                if dec is None:
                    if not self.vlm.actor_busy:
                        self._maybe_launch_actor(state, obs, vis.step_diff, vis.screen_key)
                    if not truly_static:
                        wait_budget = min(self.actor_wait_s, self.actor_moving_wait_s)
                    elif state.turn <= 3 and not state.opening_escaped:
                        wait_budget = max(1.35, self.actor_wait_s)
                    elif not state.opening_escaped:
                        wait_budget = min(max(self.actor_wait_s, 0.55), 0.70)
                    else:
                        wait_budget = min(self.actor_wait_s, 0.95)
                    if wait_budget > 0:
                        wait_fn = getattr(self.vlm, "wait_for_actor", None)
                        deadline = t_start + wait_budget
                        if callable(wait_fn):
                            while time.monotonic() < deadline:
                                rem_wait = deadline - time.monotonic()
                                if rem_wait <= 0:
                                    break
                                wait_fn(rem_wait)
                                dec = self._pop_fresh_actor(state)
                                if dec is not None or not self.vlm.actor_busy:
                                    break
                        else:
                            while time.monotonic() < deadline:
                                dec = self._pop_fresh_actor(state)
                                if dec is not None:
                                    break
                                time.sleep(0.01)
                    if dec is None:
                        dec = self._pop_fresh_actor(state)
                if dec is not None:
                    act, a_mode, a_rec = self._guard_pause_action(
                        state, obs, vis, dec.action, "vlm_actor", f"vlm:{dec.summary[:40]}", meta, confirmed_menu
                    )
                    state.record_action(a_rec, vis.screen_key)
                    self._bridge_count = 0
                    self._last_bridge_step = self._extract_bridge_step(act)
                    if a_mode == "vlm_actor":
                        act.meta = {**meta, "mode": "vlm_actor", "vlm_lat": round(dec.latency_s, 3), "dsl": dec.summary[:80]}
                    return self._dispatch(state, obs, vis, act)
                p_act = self._take_verified_coach_act(state, obs, vis, cur_vec)
                if p_act is not None:
                    p_act, _, p_rec = self._guard_pause_action(state, obs, vis, p_act, "coach_act", "coach_act", meta, confirmed_menu)
                    self._bridge_count = 0
                    self._last_bridge_step = self._extract_bridge_step(p_act)
                    state.record_action(p_rec, vis.screen_key)
                    return self._dispatch(state, obs, vis, p_act)
                if self.vlm.actor_busy:
                    state.record_skip()
                    if (
                        not truly_static
                        and state.turn >= 4
                        and state.noop_streak == 0
                        and prog_left <= 0.05
                        and vis.step_diff >= 1.2
                        and not vis.is_scene_change
                        and self._bridge_count < 1
                        and self._last_bridge_step is not None
                    ):
                        self._bridge_count += 1
                        bridge_act = build_sequence(
                            [dict(self._last_bridge_step), {"keys": [], "buttons": [], "duration_ms": 0}],
                            state.width,
                            state.height,
                            meta={**meta, "mode": "wait_vlm_bridge"},
                        )
                        return self._dispatch(state, obs, vis, bridge_act, launch_coach=False)
                    return self._dispatch(
                        state,
                        obs,
                        vis,
                        Action("skip", {}, {**meta, "mode": "wait_vlm_skip"}),
                        launch_coach=False,
                    )

            # 5. Fast System 1 reflex fallback (also breaks fixed-point VLM repeat stalls)
            in_menu_or_open = (
                (not state.opening_escaped)
                or obs.elapsed_s <= 15.0
                or bool(_MENU_SCREEN_RE.search(state.coach_notes))
            )
            if (
                vlm_ready
                and not stagnant_repeat
                and not in_menu_or_open
                and self._last_moving_action is not None
                and state.noop_streak < 3
                and _single_key_from_action(self._last_moving_action) not in state.pause_keys
            ):
                mv = self._last_moving_action
                rep_act = Action(mv.tool, copy.deepcopy(mv.params), {**meta, "mode": "repeat_moving"})
                state.record_action("repeat_moving", vis.screen_key)
                return self._dispatch(state, obs, vis, rep_act)

            if stagnant_repeat:
                prev_noop = state.noop_streak
                state.noop_streak = 0
                use_unstuck = vis.step_diff < 1.5 and (in_menu_or_open or prev_noop >= 8)
                act = (
                    self._opener_or_unstuck_action(state, obs, meta)
                    if use_unstuck
                    else self._reflex_explore_action(state, obs, meta)
                )
                return self._dispatch(state, obs, vis, act)

            if state.probe_queue and (not vlm_ready or not state.opening_escaped):
                probe = self._probe_action(state, meta)
                if probe is not None:
                    return self._dispatch(state, obs, vis, probe)

            return self._dispatch(state, obs, vis, self._reflex_explore_action(state, obs, meta))
        except Exception as exc:  # noqa: BLE001
            return fallback_action({"error": str(exc)[:120]})
