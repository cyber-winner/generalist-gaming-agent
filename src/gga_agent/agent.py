"""Dual-loop Generalist Gaming Agent: System 0 (perception), System 1 (fast control), System 2 (async DSL VLM)."""
from __future__ import annotations

import collections
import copy
import os
import re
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
    ScreenTrail,
    VisualMetrics,
    compute_visual_metrics,
    find_salient_targets,
    inspect_game_crop,
    px_to_grid_999,
)
from .protocol_utils import build_sequence, make_click_sequence
from .vlm_client import VLMManager

_MENU_SCREEN_RE = re.compile(
    r"title|main menu|start menu|pause menu|game menu|menu screen|on the menu|"
    r"start screen|splash|press (any key|a key|space|enter|start)|"
    r"click (to |on )?(start|play|begin|continue)|tap to (start|play)|"
    r"play button|start button|game ?over|you (died|lose|lost)|try again|retry|"
    r"continue\?|paused|level (complete|cleared|select)|stage clear|victory|you win|loading",
    re.I,
)


_DEATH_RE = re.compile(
    r"game ?over|you (died|lose|lost)|try again|retry|restart|level failed|failed|"
    r"lost a life|life lost|dead|killed|out of (lives|time)",
    re.I,
)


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
        self._last_opener_tried: str | None = None
        self._active_opener_tried: str | None = None
        self._opener_idx: int = 0
        self._salient_idx: int = 0
        self._explore_idx: int = 0
        self._last_coach_req_s: float = -999.0
        self._pending_coach_act: tuple[Action, str, float, int] | None = None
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
        self._ctl_cooldown_until: float = 0.0
        self._ctl_life_deaths: int = 0
        self._frame_ring: collections.deque[tuple[float, bytes]] = collections.deque(maxlen=25)
        self._actor_prev_frame: tuple[float, bytes] | None = None
        self._reflections: collections.deque[str] = collections.deque(maxlen=3)
        self._parked_ctl: Controller | None = None
        self._ctl_samples: collections.deque[tuple[float, np.ndarray]] = collections.deque(maxlen=3)
        self._trail = ScreenTrail()
        self._trail_route: str = ""

    def _code_allowed(self, elapsed_s: float) -> bool:
        """Gate AutoPILOT CODE installs with a 45s cooldown after 2x quick failures (max 4 per game)."""
        if self._ctl_life_deaths >= 4:
            return False
        if self._ctl_quick_deaths >= 2:
            if self._ctl_cooldown_until > 0.0 and elapsed_s >= self._ctl_cooldown_until:
                self._ctl_quick_deaths = 0
                self._ctl_cooldown_until = 0.0
                return True
            return False
        return True

    def _record_ctl_failure(self, elapsed_s: float, inc: int) -> None:
        self._ctl_quick_deaths += inc
        self._ctl_life_deaths += 1
        if self._ctl_quick_deaths >= 2:
            self._ctl_cooldown_until = elapsed_s + 45.0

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

        safe_unstuck = [
            ("key", "Space"),
            ("click", 0.62),
            ("key", "Enter"),
            ("click", 0.38),
            ("key", "ArrowRight"),
            ("click", 0.76),
        ]
        order = self.lifecycle.meta.preferred_opener_order()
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
        responsive = state.responsive_keys()
        keys = responsive or state.candidate_keys
        idx = self._explore_idx
        self._explore_idx += 1

        if state.uses_drag:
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

    def _consume_coach(self, state: GameState, obs: Observation, meta: dict[str, Any]) -> None:
        adv = self.vlm.pop_coach_advice(state.game_index, obs.elapsed_s)
        if adv is None:
            return
        state.coach_goal = adv.plan
        state.coach_notes = f"[{adv.screen_state} | score={adv.score_text}] LEARNED: {adv.learned} | PLAN: {adv.plan}"
        self._coach_journal.append(
            f"t={obs.elapsed_s:.0f}s [{adv.screen_state} score={adv.score_text}] {adv.learned[:95]} -> {adv.plan[:140]}"
        )
        state.coach_updated_elapsed_s = obs.elapsed_s
        state.coach_scene_hash = adv.scene_hash
        rf = (getattr(adv, "reflect_line", "") or "").strip().strip("'\"")
        if rf and not re.match(r"(?i)^(none|n/?a|-|no\b|nothing)", rf):
            rf_clean = rf[:180]
            if rf_clean not in self._reflections:
                self._reflections.append(rf_clean)
        code_raw = (getattr(adv, "code_text", "") or "").strip()
        if code_raw:
            low = code_raw.strip("`., ").lower()
            if low in ("none", "off", "stop"):
                if obs.elapsed_s >= self.ctl_min_elapsed_s or self._ctl_tracker.me() is not None:
                    self._ctl_offered = True
                self._controller = None
                self._parked_ctl = None
                state.ctl_note = ""
            elif low in ("keep", "resume", "continue"):
                if self._controller is None and self._parked_ctl is not None:
                    self._controller = Controller(
                        fn=self._parked_ctl.fn, src=self._parked_ctl.src, t0=obs.elapsed_s
                    )
                    self._parked_ctl = None
                if self._controller is not None:
                    self._controller.on = True
                    self._controller.renewed = obs.elapsed_s
                    self._controller.stopped = ""
                    self._controller.err = ""
                    self._controller.errors = 0
                    self._controller.dsl_errors = 0
                    self._controller.same_n = 0
                    self._controller.idle_ticks = 0
                    state.ctl_note = ""
            else:
                if not self._code_allowed(obs.elapsed_s):
                    self._controller = None
                    self._parked_ctl = None
                    state.ctl_note = "controller failed in this game; disabled CODE in favor of Actor"
                elif obs.elapsed_s < self.ctl_min_elapsed_s and self._ctl_tracker.me() is None:
                    state.ctl_note = (
                        f"waiting for t>={self.ctl_min_elapsed_s:.0f}s or s.me() lock before installing CODE"
                    )
                else:
                    fn, err = compile_controller(code_raw)
                    if fn is not None:
                        trial_err = trial_controller(
                            fn,
                            code_raw,
                            list(self._ctl_samples),
                            self._ctl_tracker,
                            state.width,
                            state.height,
                            crop_box=state.crop_box,
                        )
                        if trial_err:
                            state.ctl_note = f"previous CODE failed trial: {trial_err}"
                        else:
                            self._ctl_offered = True
                            self._parked_ctl = None
                            self._controller = Controller(fn=fn, src=code_raw, t0=obs.elapsed_s)
                            state.ctl_note = ""
                    else:
                        state.ctl_note = f"previous CODE rejected: {err}"
        if adv.act_line and self._controller is None and (obs.elapsed_s - adv.elapsed_s) <= 10.0:
            act_clean = adv.act_line.strip()
            default_hold_ms = int(os.environ.get("GGA_DEFAULT_HOLD_MS", "1400"))
            compiled = compile_dsl(
                act_clean,
                state.width,
                state.height,
                default_hold_ms=default_hold_ms,
                meta={**meta, "mode": "coach_act", "dsl": act_clean[:80]},
                crop_box=adv.crop_box,
            )
            if compiled is not None:
                self._pending_coach_act = (compiled, act_clean, obs.elapsed_s, state.scene_changes)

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
        if since_last < self.coach_min_gap_s:
            return
        code_ok = self._code_allowed(obs.elapsed_s)
        # Fire Coach every ~6s while controller runs or until post-maturity CODE decision, else coach_interval_s.
        post_maturity_ctl_due = (
            enable_ap
            and code_ok
            and not self._ctl_offered
            and self._controller is None
            and (obs.elapsed_s >= self.ctl_min_elapsed_s or self._ctl_tracker.me() is not None)
        )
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
        stuck_event = state.noop_streak >= 8 and since_last >= 24.0
        if not (periodic_due or fallback_due or initial_orientation or vis.is_scene_change or stuck_event or ctl_alert):
            return
        need_hist = bool(obs.history) and (not state.coach_notes or vis.is_scene_change)
        prev_age_s: float | None = None
        if enable_ap or stateful_coach:
            older_pair = next(
                ((t, img) for t, img in reversed(self._frame_ring) if (obs.elapsed_s - t) >= 2.2),
                None,
            )
            if older_pair is not None:
                imgs = [older_pair[1], obs.image]
                prev_age_s = obs.elapsed_s - older_pair[0]
            elif self._prev_raw_jpeg is not None or obs.history:
                prev_img = self._prev_raw_jpeg or obs.history[-1][1]
                imgs = [prev_img, obs.image]
            else:
                imgs = [obs.image]
        else:
            imgs = ([obs.history[-1][1]] if need_hist else []) + [obs.image]
        probe_summary = ", ".join(
            f"{k}:diff={r.mean_diff:.1f}" for k, r in list(state.probe_stats.items())[:8]
        )
        palette_report = (
            ctl_palette(self._ctl_cur, self._ctl_prev, tracker=self._ctl_tracker)
            if (enable_ap and self._ctl_cur is not None)
            else ""
        )
        controller_status = (
            self._controller.status(obs.elapsed_s)
            if self._controller is not None
            else (
                "parked across round/menu boundary; reply CODE: keep once live play resumes"
                if self._parked_ctl is not None
                else ""
            )
        )
        big_before_frame: tuple[float, bytes] | None = None
        if state.big_before is not None and (obs.elapsed_s - state.big_before[2]) <= 18.0:
            big_before_frame = (state.big_before[0], state.big_before[1])
        ask_reflect = bool(enable_ap and (big_before_frame is not None or _DEATH_RE.search(state.coach_notes or "")))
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
                or (state.noop_streak >= 6)
                or (not controller_active and obs.elapsed_s >= self.ctl_min_elapsed_s)
            ),
            allow_code=(
                (not enable_ap)
                or (
                    code_ok
                    and (obs.elapsed_s >= self.ctl_min_elapsed_s or self._ctl_tracker.me() is not None)
                )
            ),
            prev_age_s=prev_age_s,
            reflections=list(self._reflections) if self._reflections else None,
            ask_reflect=ask_reflect,
            cycle_warning=self._trail_route,
        )
        if launched:
            self._last_coach_req_s = obs.elapsed_s
            state.big_before = None
            state.ctl_note = ""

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
            if ctl.still >= CTL_STILL:
                ctl.on = False
                ctl.stopped = f"still {CTL_STILL}x"
                state.ctl_note = ctl.stopped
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

        ctl.same_n = ctl.same_n + 1 if line == ctl.last else 1
        repeat_cap = 14 if "Mouse" in line else 8
        if ctl.still == 0 and ctl.same_n >= repeat_cap:
            self._record_ctl_failure(obs.elapsed_s, 1)
            ctl.on = False
            ctl.stopped = f"stuck_repeat {ctl.same_n}x"
            state.ctl_note = (
                f"controller looped identical cmd {line!r} ({ctl.same_n}x); write pixel-reactive branching or CODE: none"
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
        if not self._frame_ring or (obs.elapsed_s - self._frame_ring[-1][0]) >= 0.4:
            self._frame_ring.append((obs.elapsed_s, obs.image))
        mode = str((act.meta or {}).get("mode", ""))
        self._prev_dispatched_act = act if (act.tool != "skip" and mode == "vlm_actor") else None
        if act.tool != "skip":
            self._last_ran_cmd = self._action_cmd_hint(act)
        elif float(getattr(obs, "program_left_s", 0.0) or 0.0) <= 0.1:
            self._last_ran_cmd = ""
        if mode != "ctl_keep" and (act.tool != "skip" or mode != "skip_running"):
            self._last_ran_mode = mode
        if launch_coach:
            self._maybe_launch_coach(state, obs, vis)
        return act

    def _maybe_launch_actor(
        self,
        state: GameState,
        obs: Observation,
        step_diff: float = 999.0,
        screen_key: str = "",
        *,
        truly_static: bool = False,
    ) -> bool:
        last_err = None
        if obs.last_action and obs.last_action.get("ok") is False:
            last_err = str(obs.last_action.get("error", "refused"))
        rep_count, last_dsl = self._vlm_repeat_streak(state)
        next_launch = self._actor_launches + 1
        pa = self._actor_prev_frame
        use_aprev = pa is not None and 0.0 < (obs.elapsed_s - pa[0]) <= 8.0
        static_settled = bool(
            truly_static and state.static_steps >= 2 and (state.noop_streak >= 1 or state.turn % 2 == 1)
        )
        send_prev = (
            (use_aprev or (self._prev_raw_jpeg is not None and step_diff >= 1.2))
            and (
                static_settled
                or (
                    step_diff >= 1.2
                    and (state.turn <= 6 or state.noop_streak >= 1 or step_diff >= 6.0 or (next_launch % 3 == 0))
                )
            )
        )
        prev_bytes = (
            pa[1]
            if (send_prev and use_aprev and pa is not None)
            else (self._prev_raw_jpeg if send_prev else None)
        )
        prev_age_s = (obs.elapsed_s - pa[0]) if (send_prev and use_aprev and pa is not None) else None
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
        launched = self.vlm.trigger_actor(
            game_index=state.game_index,
            elapsed_s=obs.elapsed_s,
            remaining_s=float((obs.info or {}).get("remaining_s", 0.0)),
            width=state.width,
            height=state.height,
            description=state.description,
            controls=state.controls,
            image_bytes=obs.image,
            prev_image_bytes=prev_bytes,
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
            prev_age_s=prev_age_s,
            reflections=list(self._reflections) if self._reflections else None,
            cycle_warning=self._trail_route,
        )
        if launched:
            self._actor_launches = next_launch
            self._actor_prev_frame = (obs.elapsed_s, obs.image)
        return launched

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        t_start = time.monotonic()
        try:
            state, is_new_game, is_reload = self.lifecycle.update(obs)
            if is_new_game or is_reload:
                self._prev_raw_jpeg = None
                self._prev_elapsed_s = 0.0
                self._last_opener_tried = None
                self._active_opener_tried = None
                self._opener_idx = 0
                self._salient_idx = 0
                self._explore_idx = 0
                self._last_coach_req_s = -999.0
                self._pending_coach_act = None
                self._last_ptr_px = None
                self._actor_launches = 0
                self._last_bridge_step = None
                self._bridge_count = 0
                self._controller = None
                self._ctl_cur = None
                self._ctl_prev = None
                self._ctl_samples.clear()
                self._trail.clear()
                self._trail_route = ""
                self._last_ran_cmd = ""
                self._last_ran_mode = ""
                self._coach_journal.clear()
                self._prev_dispatched_act = None
                self._active_dispatched_act = None
                self._last_moving_action = None
                self._ctl_offered = False
                self._ctl_quick_deaths = 0
                self._ctl_cooldown_until = 0.0
                self._frame_ring.clear()
                self._actor_prev_frame = None
                self._ctl_tracker.reset()
                if is_new_game:
                    self._parked_ctl = None
                    self._ctl_tracker.prior = None
                    self._ctl_life_deaths = 0
                    self._reflections.clear()
                self.vlm.reset_epoch()

            old_crop = state.crop_box
            self._update_crop(state, obs.image)
            if state.crop_box != old_crop:
                self._ctl_samples.clear()
                self._trail.clear()
                self._trail_route = ""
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

            if vis.is_static:
                state.static_steps += 1
            else:
                state.static_steps = 0
                if vis.opening_diff >= 2.5:
                    state.opening_escaped = True
            if vis.is_scene_change:
                state.scene_changes += 1
                self._ctl_samples.clear()
                self._trail.clear()
                self._trail_route = ""
                if self._prev_raw_jpeg is not None:
                    state.big_before = (self._prev_elapsed_s, self._prev_raw_jpeg, obs.elapsed_s)
                if self._controller is not None and self._controller.on:
                    life_s = obs.elapsed_s - self._controller.t0
                    if life_s <= 6.0 and self._controller.n >= 3:
                        self._record_ctl_failure(obs.elapsed_s, 2 if self._ctl_tracker.me() is None else 1)
                        recent_cmds = [c or "(keep)" for c, _ in list(self._controller.trace)[-4:]]
                        state.ctl_note = (
                            f"controller died quickly ({life_s:.1f}s) after cmds={recent_cmds}; "
                            + (
                                "s.me() unlocked — disabled CODE in favor of Actor"
                                if not self._code_allowed(obs.elapsed_s)
                                else "inspect Big-Before frame and fix logic or write CODE: none"
                            )
                        )
                        self._controller = None
                    else:
                        self._controller.on = False
                        self._controller.stopped = "scene_change"
                        if self._controller.n >= 5 and not self._controller.err:
                            self._parked_ctl = self._controller
                            self._controller = None
                            if not state.ctl_note:
                                state.ctl_note = "working controller parked across round/menu; reply CODE: keep to resume"
            else:
                self._trail.observe(obs.elapsed_s, cur_vec, self._last_ran_cmd)
                self._trail_route = self._trail.route(obs.elapsed_s)

            if getattr(self.vlm, "enable_autopilot", False):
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

            self._consume_coach(state, obs, meta)

            # 1. Opening screen (offline VLM) or prolonged repeated stalemate
            vlm_ready = self.vlm.check_ready()
            rep_count, _ = self._vlm_repeat_streak(state)
            if not vlm_ready:
                need_click_start = state.require_click_start and state.click_start_attempts < 3 and state.turn <= 4
                if need_click_start or (not state.opening_escaped and state.turn <= 8 and vis.opening_diff < 1.5) or state.static_steps >= 6:
                    return self._dispatch(state, obs, vis, self._opener_or_unstuck_action(state, obs, meta), launch_coach=False)
            elif state.static_steps >= 16 and rep_count >= 5 and state.turn % 3 == 0:
                return self._dispatch(state, obs, vis, self._opener_or_unstuck_action(state, obs, meta), launch_coach=False)

            # 1b. Closed-loop 5Hz AutoPILOT pixel controller (runs before skip_running for real-time reaction)
            ctl_act = self._step_controller(state, obs, vis, meta)
            if ctl_act is not None:
                return ctl_act

            # 2. Active sequence running cleanly -> pre-fetch Actor and skip without interrupting
            prog_left = float(getattr(obs, "program_left_s", 0.0) or 0.0)
            if prog_left > 0.25 and not vis.is_scene_change:
                allow_concurrent = bool(
                    getattr(self.vlm, "enable_autopilot", False) or getattr(self.vlm, "coach_stateful", False)
                )
                if prog_left <= 1.0 and vlm_ready and not self.vlm.actor_busy:
                    self._maybe_launch_actor(state, obs, vis.step_diff, vis.screen_key)
                elif prog_left >= (0.35 if allow_concurrent else 1.8):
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

            # 4. System 2 Actor decision (or Coach fallback / non-destructive VLM wait)
            stagnant_repeat = rep_count >= 8 and (state.noop_streak >= 6 or vis.step_diff < 1.5)
            truly_static = state.turn == 1 or not state.opening_escaped or (vis.is_static and state.static_steps >= 2)
            if vlm_ready and not stagnant_repeat:
                dec = self.vlm.pop_actor_decision(state.game_index)
                if dec is None:
                    if not self.vlm.actor_busy:
                        self._maybe_launch_actor(
                            state, obs, vis.step_diff, vis.screen_key, truly_static=truly_static
                        )
                    if not truly_static:
                        wait_budget = min(self.actor_wait_s, self.actor_moving_wait_s)
                    elif state.turn == 1 or not state.opening_escaped:
                        wait_budget = max(1.35, self.actor_wait_s)
                    else:
                        wait_budget = min(self.actor_wait_s, 0.95)
                    if wait_budget > 0:
                        deadline = t_start + wait_budget
                        while time.monotonic() < deadline:
                            dec = self.vlm.pop_actor_decision(state.game_index)
                            if dec is not None:
                                break
                            time.sleep(0.01)
                if dec is not None:
                    state.record_action(f"vlm:{dec.summary[:40]}", vis.screen_key)
                    self._bridge_count = 0
                    self._last_bridge_step = self._extract_bridge_step(dec.action)
                    act = dec.action
                    act.meta = {**meta, "mode": "vlm_actor", "vlm_lat": round(dec.latency_s, 3), "dsl": dec.summary[:80]}
                    return self._dispatch(state, obs, vis, act)
                if self._pending_coach_act is not None:
                    p_act, p_line, p_t, p_sc = self._pending_coach_act
                    self._pending_coach_act = None
                    dead_here = state.screen_noops.get(vis.screen_key, ())
                    if (
                        (obs.elapsed_s - p_t) <= 10.0
                        and state.scene_changes == p_sc
                        and (truly_static or state.noop_streak >= 1)
                        and p_line[:40] not in dead_here
                    ):
                        self._bridge_count = 0
                        self._last_bridge_step = self._extract_bridge_step(p_act)
                        state.record_action(f"coach:{p_line[:40]}", vis.screen_key)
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
            if vlm_ready and not stagnant_repeat and not in_menu_or_open and self._last_moving_action is not None and state.noop_streak < 3:
                mv = self._last_moving_action
                rep_act = Action(mv.tool, copy.deepcopy(mv.params), {**meta, "mode": "repeat_moving"})
                state.record_action("repeat_moving", vis.screen_key)
                return self._dispatch(state, obs, vis, rep_act)

            if stagnant_repeat:
                state.noop_streak = 0
                use_unstuck = vis.step_diff < 1.5 and (in_menu_or_open or state.noop_streak >= 8)
                act = (
                    self._opener_or_unstuck_action(state, obs, meta)
                    if use_unstuck
                    else self._reflex_explore_action(state, obs, meta)
                )
                return self._dispatch(state, obs, vis, act)

            if state.probe_queue and (not vlm_ready or in_menu_or_open):
                probe = self._probe_action(state, meta)
                if probe is not None:
                    return self._dispatch(state, obs, vis, probe)

            return self._dispatch(state, obs, vis, self._reflex_explore_action(state, obs, meta))
        except Exception as exc:  # noqa: BLE001
            return fallback_action({"error": str(exc)[:120]})
