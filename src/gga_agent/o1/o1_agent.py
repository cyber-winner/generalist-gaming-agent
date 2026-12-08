"""The two-tier agent (O1): a slow orchestrator reads the screen and writes the option list, a fast
picker picks every step, and a start step in code gets the game off its menu.

    TwoTierAgent(orchestrator, picker)                      the orchestrator's list, refreshed in a background thread
    TwoTierAgent(None, picker, options=default_options)     a fixed list built from the controls text, no orchestrator
    TwoTierAgent(None, picker, options=starter_options(), start=False)
                                                            the host starter's 255 options, nothing else

step() never waits for the orchestrator. Until its first answer the list is default_options(controls);
when it fails or is slow, the last list stays. There is no sleep: a reply goes out as soon as it is ready.

The start step. The first frame of a game is taken as its opening screen (title, rules, PLAY). While the
current frame still shows that screen's layout (Scene.ink_match), the agent plays start candidates, one
every START_EVERY steps: the input that left this screen last time, the orchestrator's first option for a
menu or game-over screen, then start_candidates(controls). The picker takes over on the first frame that
no longer matches. A game that dies back to the same screen is caught on the first frame, with no model call.
A screen the orchestrator labels menu or gameover is remembered as a menu screen too, on trial: if the
start candidates do not get the game off it within START_PATIENCE_S, it was not a menu (or not one we
can leave) and it is forgotten. The opening screen is never forgotten.
"""
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from gga.protocol import Action
try:
    from .o1_actions import (MAX_OPTIONS, InputState, Plan, default_options, movement_keys, parse_option,
                             start_candidates)
    from .o1_perception import MIN_INK, Scene
except ImportError:
    from o1_actions import (MAX_OPTIONS, InputState, Plan, default_options, movement_keys, parse_option,
                            start_candidates)
    from o1_perception import MIN_INK, Scene

# Tuning numbers, in one block.
REFRESH_S = 25.0               # game seconds between orchestrator requests when the screen is steady
MIN_GAP_S = 4.0                # never ask more often than this, whatever the screen does
CHANGE_DISTANCE = 0.30         # colour-signature distance from the planned-on frame that counts as a new screen
STATIC_DISTANCE = 0.004        # below this between two steps, the screen "did not change"
STALL_STEPS = 15               # 3 s without a screen change: ask the orchestrator to look again
MENU_MATCH = 0.6               # share of a menu screen's layout still showing that counts as "on that menu"
OPENING_WINDOW_S = 3.0         # the opening screen is the first frame with a layout inside this time
START_EVERY = 2                # steps between start candidates (400 ms: time for the game to react)
START_PATIENCE_S = 10.0        # after this long on a menu, the picker plays too and candidates come every 5th step
MENU_STATIC_STEPS = 3          # a screen the orchestrator calls a menu is kept only if it stood still this long
MAX_LEARNED_MENUS = 2          # menu screens taken from the orchestrator per game, beside the opening screen
NOTES_CHARS = 600              # screen text kept for the prompts


class TwoTierAgent:
    def __init__(self, orchestrator, picker, options=None, start=True):
        self.orchestrator, self.picker, self.start = orchestrator, picker, start
        self.fixed_options = options                # a list, a callable(controls) -> list, or None
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="orchestrator") if orchestrator else None
        self.trace_path = os.environ.get("O1_TRACE")
        self.last_elapsed = float("inf")
        self.step_s = 0.0                           # how long the last step() took
        self.game = 0
        self._new_game(None)

    # ---- per-game state ----
    def _new_game(self, info):
        self.game += 1
        self.inputs = InputState()
        self.previous = "none"
        self.steps = 0
        self.static_steps = 0
        self.last_scene = None
        self.pending = None                         # (future, game, asked_at_elapsed_s, scene, screen stood still)
        self.asked_at = None
        self.retry = False                          # the last request failed: ask again after MIN_GAP_S
        self.asked_on_menu = None
        self.plan_scene = None
        self.plan = None
        self.menus = []                             # Scenes known to be menu screens; the opening screen first
        self.learned = 0                            # how many of them came from the orchestrator, ever
        self.menu_now = None                        # the menu Scene the current frame matches
        self.opening = None                         # the opening screen's Scene
        self.opening_dropped = False                # True once opening candidates were exhausted without leaving
        self.on_menu = False
        self.off_menu_streak = 0                    # consecutive off-menu steps before confirming menu exit
        self.menu_cand_used = False                 # a start candidate was actually sent during this menu stay
        self.menu_since = 0.0
        self.start_index = 0
        self.start_option = None                    # the orchestrator's input for a menu or game-over screen
        self.worked = None                          # the start candidate played last before a menu went away
        self.last_candidate = None
        self.notes = ""
        self.targets = {}
        self.world = {"keys4": movement_keys(info["controls"] if info else ""), "player": None, "player_at": None}
        self.candidates = start_candidates(info["controls"]) if info else []
        if info is not None:
            if callable(self.fixed_options):
                options = self.fixed_options(info["controls"])
            else:
                options = self.fixed_options or default_options(info["controls"])
            self.plan = Plan(None, options, "fixed" if self.fixed_options else "default")
            self._trace({"event": "plan", "t": 0.0, "source": self.plan.source,
                         "options": [o.label for o in options]})
        self.picker.new_game()

    def _trace(self, record):
        if self.trace_path:
            with open(self.trace_path, "a") as file:
                file.write(json.dumps({"game": self.game, **record}) + "\n")

    # ---- the slow tier ----
    def _take(self, plan, asked_scene, asked_static, t, asked_at):
        """A new plan: the list, the goal, and what the orchestrator read off the screen."""
        if plan.screen and plan.screen not in self.notes:
            self.notes = (self.notes + " / " + plan.screen).strip(" /")[:NOTES_CHARS]
        if plan.player:
            self.world["player"] = plan.player
        self.targets.update(plan.targets)
        if plan.phase in ("menu", "gameover"):
            self.start_option = plan.options[0]
            known = any(asked_scene.ink_match(menu) >= MENU_MATCH for menu in self.menus)
            # a new menu screen is remembered only if the screen stood still when it was read: a wrong
            # "menu" on a moving gameplay frame must not make the start step fire during play
            if not known and asked_static and self.learned < MAX_LEARNED_MENUS \
                    and len(asked_scene.ink()) >= MIN_INK * len(asked_scene.buckets):
                self.menus.append(asked_scene)
                self.learned += 1
                self._trace({"event": "menu_learned", "t": t})
        labels = {option.label for option in plan.options}
        extra = []                                  # the colour targets as options, right after the first option
        for colour, role in self.targets.items():
            option = parse_option(f"{'away' if role == 'avoid' else 'toward'} {colour} | {role}")
            if option.label not in labels:
                extra.append(option)
        plan.options = (plan.options[:1] + extra + plan.options[1:])[:MAX_OPTIONS]
        self.plan, self.plan_scene = plan, asked_scene
        self._trace({"event": "plan", "t": t, "asked_t": round(asked_at, 2), "source": plan.source,
                     "latency_s": round(plan.latency_s, 2), "phase": plan.phase, "goal": plan.goal,
                     "screen": plan.screen, "player": plan.player, "targets": plan.targets,
                     "options": [o.label for o in plan.options], "rejected": plan.rejected})

    def _orchestrate(self, obs, scene):
        t = round(obs.elapsed_s, 2)
        if self.pending is not None:
            future, game, asked_at, asked_scene, asked_static = self.pending
            if not future.done():
                return
            self.pending = None
            if game == self.game:                   # an answer for a game that is over is dropped
                try:
                    self._take(future.result(), asked_scene, asked_static, t, asked_at)
                except Exception as exc:            # the last list stays; ask again MIN_GAP_S from now
                    self.plan_scene = asked_scene
                    self.asked_at, self.retry = obs.elapsed_s, True
                    self._trace({"event": "plan_failed", "t": t, "asked_t": round(asked_at, 2),
                                 "error": f"{type(exc).__name__}: {exc}"[:400]})
        since = float("inf") if self.asked_at is None else obs.elapsed_s - self.asked_at
        why = None
        if since >= REFRESH_S:
            why = "timer"
        elif since >= MIN_GAP_S:
            if self.retry:
                why = "retry after a failure"
            elif self.asked_on_menu is not None and self.on_menu != self.asked_on_menu:
                why = "menu appeared" if self.on_menu else "menu left"
            elif self.plan_scene is not None and scene.distance(self.plan_scene) > CHANGE_DISTANCE:
                why = "screen changed"
            elif self.static_steps >= STALL_STEPS:
                why = "screen stalled"
        if why:
            self.retry = False
            self.asked_at, self.asked_on_menu = obs.elapsed_s, self.on_menu
            future = self.pool.submit(self.orchestrator.propose, obs.info["description"], obs.info["controls"],
                                      obs.image, self.plan.goal, self.notes)
            self.pending = (future, self.game, obs.elapsed_s, scene, self.static_steps >= MENU_STATIC_STEPS)
            self._trace({"event": "ask", "t": t, "why": why})

    # ---- the start step ----
    def _menu_state(self, obs, scene):
        if not self.menus and obs.elapsed_s <= OPENING_WINDOW_S and len(scene.ink()) >= MIN_INK * len(scene.buckets):
            self.menus.append(scene)
            self.opening = scene
        matched = next((menu for menu in self.menus if scene.ink_match(menu) >= MENU_MATCH), None)
        if matched is not None:
            self.menu_now = matched
            self.off_menu_streak = 0
        elif self.on_menu:
            self.off_menu_streak += 1
            if self.off_menu_streak < 2:
                matched = self.menu_now             # single-frame flicker stays on_menu to avoid false resets
            else:
                self.menu_now = None
        else:
            self.menu_now = None

        ordered = self._ordered_candidates()
        opening_limit = min(START_PATIENCE_S, max(2.8, 0.55 * max(1, len(ordered))))
        opening_exhausted = (
            self.menu_now is not None
            and self.menu_now is self.opening
            and self.on_menu
            and self.worked is None
            and self.menu_cand_used
            and self.start_index >= max(len(ordered), 4)
            and obs.elapsed_s - self.menu_since >= opening_limit
        )
        if self.menu_now is not None and self.on_menu and (
            (self.menu_now is not self.opening and obs.elapsed_s - self.menu_since >= START_PATIENCE_S)
            or opening_exhausted
        ):
            self.menus.remove(self.menu_now)        # a learned or exhausted opening "menu" we could not leave: forget it
            if self.menu_now is self.opening:
                self.opening_dropped = True
            self.menu_now = None
            self.off_menu_streak = 0
            self._trace({"event": "menu_forgotten", "t": round(obs.elapsed_s, 2)})
        on_menu = self.menu_now is not None
        if on_menu and not self.on_menu:
            self.menu_since, self.start_index = obs.elapsed_s, 0
            self.menu_cand_used = False
            self._trace({"event": "menu", "t": round(obs.elapsed_s, 2)})
        if self.on_menu and not on_menu:
            dist_ok = any(scene.distance(menu) >= 0.03 or scene.ink_match(menu) < 0.30 for menu in self.menus)
            if self.menu_cand_used and self.last_candidate is not None and dist_ok:
                self.worked = self.last_candidate
            self._trace({"event": "menu_left", "t": round(obs.elapsed_s, 2), "after_s": round(
                obs.elapsed_s - self.menu_since, 2), "last_candidate": self.worked.label if self.worked else None})
        self.on_menu = on_menu

    def _ordered_candidates(self):
        seen, ordered = set(), []
        for option in [self.worked, self.start_option, *self.candidates]:
            if option is not None and option.label not in seen:
                seen.add(option.label)
                ordered.append(option)
        return ordered

    def _start_candidate(self, obs):
        """The start candidate due at this step, or None when it is not a candidate's turn."""
        waited = obs.elapsed_s - self.menu_since
        if self.steps % (START_EVERY if waited < START_PATIENCE_S else 5):
            return None
        ordered = self._ordered_candidates()
        option = ordered[self.start_index % len(ordered)]
        self.start_index += 1
        self.last_candidate = option
        self.menu_cand_used = True
        return option

    # ---- one decision ----
    def step(self, obs, tools):
        began = time.time()
        if obs.elapsed_s < self.last_elapsed:       # the clock started again: a new game
            self._new_game(obs.info)
        self.last_elapsed = obs.elapsed_s
        self.steps += 1
        scene = Scene(obs.image)
        if self.last_scene is not None and scene.distance(self.last_scene) < STATIC_DISTANCE:
            self.static_steps += 1
        else:
            self.static_steps = 0
        self.last_scene = scene
        self._menu_state(obs, scene)
        if self.orchestrator is not None:
            self._orchestrate(obs, scene)
        if self.world["player"]:
            self.world["player_at"] = scene.player(self.world["player"], self.world["player_at"])
        options = self.plan.options
        mode, option = "pick", None
        if self.start and self.on_menu:
            option = self._start_candidate(obs)
            mode = "start" if option else "pick"
            if option is None and obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                mode = "hold"                       # between two candidates: let the last one take effect
        if mode == "pick":
            try:
                index = self.picker.pick(options, {
                    "jpeg": obs.image, "scene": scene, "description": obs.info["description"],
                    "controls": obs.info["controls"], "goal": self.plan.goal, "notes": self.notes,
                    "previous": self.previous, "static_steps": self.static_steps, "targets": self.targets,
                    "player": self.world["player"], "player_at": self.world["player_at"]})
            except Exception:                       # a picker failure must not cost the step: play the first option
                print(traceback.format_exc(), file=sys.stderr, flush=True)
                self._trace({"event": "pick_failed", "t": round(obs.elapsed_s, 2),
                             "error": traceback.format_exc()[-400:]})
                index = 0
            option = options[index]
        if option is None:
            action, label = Action("skip"), "skip"
        else:
            action = self.inputs.play(option, obs.info["width"], obs.info["height"], scene, self.world)
            label = self.previous = option.label
        last = obs.last_action or {}
        self._trace({"event": "step", "t": round(obs.elapsed_s, 2), "mode": mode, "pick": label, "n": len(options),
                     "menu": self.on_menu, "ms": round(1000 * (time.time() - began), 1), "last_ok": last.get("ok"),
                     "last_error": last.get("error"), "lat": last.get("wall_latency_s")})
        self.step_s = time.time() - began
        return action



