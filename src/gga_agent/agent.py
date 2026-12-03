"""Dual-loop Generalist Gaming Agent: System 0 (perception), System 1 (fast control), System 2 (async DSL VLM)."""
from __future__ import annotations

import os
import time
from typing import Any

from gga.protocol import Action, Observation, ToolSpec, fallback_action

from .dsl import compile_dsl
from .lifecycle import GameState, LifecycleTracker, ProbeRecord
from .perception import VisualMetrics, compute_visual_metrics, find_salient_targets
from .protocol_utils import build_sequence, make_click_sequence
from .vlm_client import VLMManager


class Agent:
    """Real-time generalist game agent supporting offline VLM and fast reflex fallback."""

    def __init__(self) -> None:
        self.lifecycle = LifecycleTracker()
        self.vlm = VLMManager()
        self.actor_wait_s = float(os.environ.get("GGA_ACTOR_WAIT_S", "1.20"))
        self.actor_moving_wait_s = float(os.environ.get("GGA_ACTOR_MOVING_WAIT_S", "0.32"))
        self.coach_interval_s = float(os.environ.get("GGA_COACH_INTERVAL_S", "24.0"))
        self.coach_min_gap_s = float(os.environ.get("GGA_COACH_MIN_GAP_S", "12.0"))
        self._prev_raw_jpeg: bytes | None = None
        self._last_opener_tried: str | None = None
        self._active_opener_tried: str | None = None
        self._opener_idx: int = 0
        self._salient_idx: int = 0
        self._explore_idx: int = 0
        self._last_coach_req_s: float = -999.0
        self._pending_coach_act: Action | None = None
        self._last_ptr_999: tuple[int, int] | None = None
        self._actor_launches: int = 0
        self._last_bridge_step: dict[str, Any] | None = None
        self._wait_bridged: bool = False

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

        state.record_effect(obs.elapsed_s, vis.step_diff, refused)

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
        state.coach_updated_elapsed_s = obs.elapsed_s
        state.coach_scene_hash = adv.scene_hash
        if adv.act_line:
            default_hold_ms = int(os.environ.get("GGA_DEFAULT_HOLD_MS", "1400"))
            compiled = compile_dsl(
                adv.act_line,
                state.width,
                state.height,
                default_hold_ms=default_hold_ms,
                meta={**meta, "mode": "coach_act", "dsl": adv.act_line[:80]},
            )
            if compiled is not None:
                self._pending_coach_act = compiled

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
    ) -> None:
        if not self.vlm.configured or self.vlm.coach_busy or self.vlm.actor_busy:
            return
        # Let Actor run uncontested on the opening turns before starting slow Coach calls.
        if state.turn < 6 and obs.elapsed_s < 3.0:
            return
        since_last = obs.elapsed_s - self._last_coach_req_s
        if since_last < self.coach_min_gap_s:
            return
        # Fire Coach only for initial orientation, true scene changes, safe long-hold windows, or sustained stalls.
        periodic_due = allow_periodic and (since_last >= self.coach_interval_s)
        fallback_due = (
            since_last >= max(60.0, self.coach_interval_s * 2.5)
            if self._last_coach_req_s >= 0
            else obs.elapsed_s >= 60.0
        )
        initial_orientation = state.turn == 6 and not state.coach_notes
        stuck_event = state.noop_streak >= 8 and since_last >= 24.0
        if not (periodic_due or fallback_due or initial_orientation or vis.is_scene_change or stuck_event):
            return
        need_hist = bool(obs.history) and (not state.coach_notes or vis.is_scene_change)
        imgs = ([obs.history[-1][1]] if need_hist else []) + [obs.image]
        probe_summary = ", ".join(
            f"{k}:diff={r.mean_diff:.1f}" for k, r in list(state.probe_stats.items())[:8]
        )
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
            prev_notes=state.coach_notes,
        )
        if launched:
            self._last_coach_req_s = obs.elapsed_s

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
    def _extract_ptr_999(act: Action, width: int, height: int) -> tuple[int, int] | None:
        p = act.params or {}
        if "x" in p and "y" in p:
            px, py = p["x"], p["y"]
        elif isinstance(p.get("steps"), list):
            pts = [(s["x"], s["y"]) for s in p["steps"] if isinstance(s, dict) and "x" in s and "y" in s]
            if not pts:
                return None
            px, py = pts[-1]
        else:
            return None
        gx = max(0, min(999, int(round(float(px) * 999.0 / max(1, width - 1)))))
        gy = max(0, min(999, int(round(float(py) * 999.0 / max(1, height - 1)))))
        return (gx, gy)

    def _dispatch(
        self,
        state: GameState,
        obs: Observation,
        vis: VisualMetrics,
        act: Action,
        *,
        launch_coach: bool = True,
    ) -> Action:
        ptr = self._extract_ptr_999(act, state.width, state.height)
        if ptr is not None:
            self._last_ptr_999 = ptr
        self._prev_raw_jpeg = obs.image
        if launch_coach:
            self._maybe_launch_coach(state, obs, vis)
        return act

    def _maybe_launch_actor(self, state: GameState, obs: Observation, step_diff: float = 999.0) -> bool:
        last_err = None
        if obs.last_action and obs.last_action.get("ok") is False:
            last_err = str(obs.last_action.get("error", "refused"))
        rep_count, last_dsl = self._vlm_repeat_streak(state)
        next_launch = self._actor_launches + 1
        # Attach previous frame only when starting gameplay, after no-ops, on jumps, or every 3rd moving turn.
        send_prev = (
            self._prev_raw_jpeg is not None
            and step_diff >= 1.2
            and (state.turn <= 6 or state.noop_streak >= 1 or step_diff >= 6.0 or (next_launch % 3 == 0))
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
            prev_image_bytes=self._prev_raw_jpeg if send_prev else None,
            coach_summary=state.coach_notes,
            responsive_keys=state.responsive_keys(),
            effect_log=state.effect_log,
            noop_streak=state.noop_streak,
            last_action_err=last_err,
            repeat_count=rep_count,
            last_dsl=last_dsl,
            cursor_xy_999=self._last_ptr_999,
            recent_noops=list(state.recent_noops),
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
                self._last_opener_tried = None
                self._active_opener_tried = None
                self._opener_idx = 0
                self._salient_idx = 0
                self._explore_idx = 0
                self._last_coach_req_s = -999.0
                self._pending_coach_act = None
                self._last_ptr_999 = None
                self._actor_launches = 0
                self._last_bridge_step = None
                self._wait_bridged = False
                self.vlm.reset_epoch()

            vis, cur_vec = compute_visual_metrics(
                obs.image, obs.frames, state.last_frame_vec, state.opening_frame_vec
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

            # 2. Active sequence running cleanly -> pre-fetch Actor and skip without interrupting
            prog_left = float(getattr(obs, "program_left_s", 0.0) or 0.0)
            if prog_left > 0.25 and not vis.is_scene_change:
                if prog_left <= 1.0 and vlm_ready and not self.vlm.actor_busy:
                    self._maybe_launch_actor(state, obs, vis.step_diff)
                elif prog_left >= 1.8:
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
                        self._maybe_launch_actor(state, obs, vis.step_diff)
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
                    state.record_action(f"vlm:{dec.summary[:40]}")
                    self._wait_bridged = False
                    self._last_bridge_step = self._extract_bridge_step(dec.action)
                    act = dec.action
                    act.meta = {**meta, "mode": "vlm_actor", "vlm_lat": round(dec.latency_s, 3), "dsl": dec.summary[:80]}
                    return self._dispatch(state, obs, vis, act)
                if self._pending_coach_act is not None:
                    act = self._pending_coach_act
                    self._pending_coach_act = None
                    self._wait_bridged = False
                    self._last_bridge_step = self._extract_bridge_step(act)
                    state.record_action("coach_act")
                    return self._dispatch(state, obs, vis, act)
                if self.vlm.actor_busy:
                    state.record_skip()
                    if (
                        not truly_static
                        and state.turn >= 4
                        and state.noop_streak == 0
                        and prog_left <= 0.05
                        and vis.step_diff >= 1.2
                        and not vis.is_scene_change
                        and not self._wait_bridged
                        and self._last_bridge_step is not None
                    ):
                        self._wait_bridged = True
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
            if stagnant_repeat:
                state.noop_streak = 0
                act = (
                    self._opener_or_unstuck_action(state, obs, meta)
                    if vis.step_diff < 1.5
                    else self._reflex_explore_action(state, obs, meta)
                )
                return self._dispatch(state, obs, vis, act)

            if state.probe_queue:
                probe = self._probe_action(state, meta)
                if probe is not None:
                    return self._dispatch(state, obs, vis, probe)

            return self._dispatch(state, obs, vis, self._reflex_explore_action(state, obs, meta))
        except Exception as exc:  # noqa: BLE001
            return fallback_action({"error": str(exc)[:120]})
