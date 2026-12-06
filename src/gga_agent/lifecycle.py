"""Game lifecycle tracking, boundary resets, reload handling, and cross-game meta-memory."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .protocol_utils import (
    controls_intro_wait_s,
    controls_mention_drag,
    controls_mention_mouse,
    controls_require_click_start,
    extract_candidate_keys,
    extract_trap_keys,
    sanitize_keys,
)


def _extract_effect_tokens(label: str) -> list[str]:
    """Extract normalized key/modality tokens from an action label for live effect tracking."""
    if not label or label.startswith(("open:", "unstuck:", "probe:", "menu_replay", "ctl:")):
        return []
    body = label.split(":", 1)[-1].strip()
    if not body or body in ("wait", "skip", "vlm_wait_skip", "release"):
        return []
    if label.startswith("reflex_mouse"):
        return ["click"]
    if label.startswith("reflex_move"):
        return ["move"]
    if label.startswith("reflex_drag"):
        return ["drag"]
    if label.startswith("reflex:"):
        return sanitize_keys(re.split(r"[+\s]+", body))
    first = body.split(";", 1)[0].strip()
    parts = re.sub(r"[,()=]", " ", first).split()
    if not parts:
        return []
    cmd = parts[0].lower()
    args = parts[1:]
    if cmd in ("click", "clicks", "lclick", "rclick", "rightclick", "dblclick", "doubleclick"):
        return ["click"]
    if cmd in ("move", "hover", "aim"):
        return ["move"]
    if cmd in ("drag", "swipe"):
        return ["drag"]
    if cmd in ("scroll", "wheel"):
        return ["scroll"]
    if cmd in ("wait", "skip", "release", "clear", "type"):
        return []
    if cmd in ("tap", "press", "key", "hold") and args:
        if args[0].lower() in ("key", "keys") and len(args) >= 2:
            args = args[1:]
        toks: list[str] = []
        for raw_k in args[0].split("+"):
            rk = raw_k.strip()
            if rk.lower() in ("mouse", "left", "lmb", "right", "rmb") and cmd == "hold":
                if "click" not in toks:
                    toks.append("click")
            else:
                toks.extend(sanitize_keys([rk]))
        return toks
    return sanitize_keys([parts[0]])


@dataclass
class ProbeRecord:
    """Tracks visual responsiveness observed after testing an input."""

    action_label: str
    attempts: int = 0
    total_diff: float = 0.0
    max_diff: float = 0.0
    refused: int = 0

    @property
    def mean_diff(self) -> float:
        return self.total_diff / max(1, self.attempts)


@dataclass
class GameState:
    """Per-game working memory; cleanly reset at every game boundary."""

    game_index: int
    description: str
    controls: str
    width: int
    height: int
    candidate_keys: list[str]
    uses_mouse: bool
    require_click_start: bool = False
    uses_drag: bool = False
    avoid_keys: list[str] = field(default_factory=list)
    pause_keys: list[str] = field(default_factory=list)
    intro_wait_s: float = 0.0
    click_start_attempts: int = 0
    turn: int = 0
    restarts: int = 0
    static_steps: int = 0
    opening_escaped: bool = False
    opening_frame_vec: Any = None
    last_frame_vec: Any = None
    probe_queue: list[str] = field(default_factory=list)
    probe_stats: dict[str, ProbeRecord] = field(default_factory=dict)
    pending_probe: str | None = None
    active_probe: str | None = None
    tried_clicks: list[tuple[int, int]] = field(default_factory=list)
    coach_notes: str = ""
    coach_goal: str = ""
    coach_genre: str = ""
    coach_updated_elapsed_s: float = -1.0
    coach_scene_hash: str = ""
    last_actor_summary: str = ""
    action_history: list[str] = field(default_factory=list)
    effect_log: list[str] = field(default_factory=list)
    last_sent_label: str = ""
    pending_action_label: str = ""
    active_action_label: str = ""
    pending_screen_key: str = ""
    active_screen_key: str = ""
    _last_turn_skipped: bool = False
    recent_noops: list[str] = field(default_factory=list)
    screen_noops: dict[str, list[str]] = field(default_factory=dict)
    noop_streak: int = 0
    scene_changes: int = 0
    crop_union: tuple[int, int, int, int] | None = None
    crop_full: bool = False
    crop_box: tuple[int, int, int, int] | None = None
    ctl_note: str = ""
    big_before: tuple[float, bytes, float] | None = None
    title: str = ""
    genre: str = ""
    score_history: list[tuple[float, str]] = field(default_factory=list)
    reflections: list[str] = field(default_factory=list)
    _startup_noop_cleared: bool = False

    def _note_noop_action(self, label: str, screen_key: str = "") -> None:
        clean = label.split(":", 1)[-1].strip()
        if not clean or clean in ("wait", "skip", "vlm_wait_skip"):
            return
        if clean in self.recent_noops:
            self.recent_noops.remove(clean)
        self.recent_noops.append(clean)
        if len(self.recent_noops) > 6:
            del self.recent_noops[:-6]
        if screen_key:
            bucket = self.screen_noops.setdefault(screen_key, [])
            if clean not in bucket:
                bucket.append(clean)
                if len(bucket) > 5:
                    del bucket[:-5]
            if len(self.screen_noops) > 24:
                oldest = next(iter(self.screen_noops))
                if oldest != screen_key:
                    self.screen_noops.pop(oldest, None)

    def record_action(self, label: str, screen_key: str = "") -> None:
        self.last_sent_label = label
        self.pending_action_label = label
        self.pending_screen_key = screen_key
        self._last_turn_skipped = False
        self.action_history.append(label)
        if len(self.action_history) > 24:
            del self.action_history[:-24]

    def record_skip(self) -> None:
        """Mark current turn as continuing an already-running sequence without starting a new label."""
        self._last_turn_skipped = True

    def record_effect(
        self,
        elapsed_s: float,
        step_diff: float,
        refused: bool,
        diff_bbox_999: tuple[int, int, int, int] | None = None,
        screen_key: str = "",
    ) -> None:
        # GGA runs with 1-turn pipeline lag (latency_frames=4): vis.step_diff at turn t
        # measures execution of the prior active action, whereas obs.last_action.ok=False
        # reports whether the newly dispatched pending action was refused.
        if not self.opening_escaped:
            if elapsed_s >= 2.2 and not self._startup_noop_cleared:
                self._startup_noop_cleared = True
                self.recent_noops.clear()
                self.screen_noops.clear()
        if self.active_action_label:
            loc = ""
            if diff_bbox_999 is not None and step_diff >= 1.2:
                x0, y0, x1, y1 = diff_bbox_999
                loc = f"@({x0}..{x1},{y0}..{y1})"
            self.effect_log.append(f"{elapsed_s:.1f}s {self.active_action_label} -> diff={step_diff:.1f}{loc}")
            if self.opening_escaped or elapsed_s >= 2.2 or step_diff >= 1.5:
                for tok in _extract_effect_tokens(self.active_action_label):
                    rec = self.probe_stats.setdefault(tok, ProbeRecord(action_label=tok))
                    rec.attempts += 1
                    rec.total_diff += step_diff
                    rec.max_diff = max(rec.max_diff, step_diff)
            if step_diff < 0.8:
                self.noop_streak += 1
                self._note_noop_action(self.active_action_label, self.active_screen_key or screen_key)
            else:
                self.noop_streak = 0
                if step_diff >= 2.0:
                    self.recent_noops.clear()
        elif not refused:
            if step_diff < 0.8:
                self.noop_streak += 1
            else:
                self.noop_streak = 0
                if step_diff >= 2.0:
                    self.recent_noops.clear()

        if refused:
            ref_label = self.pending_action_label or self.last_sent_label or "action"
            self.effect_log.append(f"{elapsed_s:.1f}s {ref_label} -> REFUSED")
            self.noop_streak += 1
            self._note_noop_action(ref_label, self.pending_screen_key or screen_key)
            self.pending_action_label = ""
            self.pending_screen_key = ""
            if not self._last_turn_skipped:
                self.active_action_label = ""
                self.active_screen_key = ""
        else:
            if self.pending_action_label:
                self.active_action_label = self.pending_action_label
                self.active_screen_key = self.pending_screen_key
                self.pending_action_label = ""
                self.pending_screen_key = ""
            elif not self._last_turn_skipped:
                self.active_action_label = ""
                self.active_screen_key = ""

        self._last_turn_skipped = False
        if len(self.effect_log) > 14:
            del self.effect_log[:-14]

    def responsive_keys(self, min_diff: float = 1.2) -> list[str]:
        """Keys ranked by measured screen change."""
        ranked = [
            (rec.mean_diff, k)
            for k, rec in self.probe_stats.items()
            if rec.refused == 0 and rec.max_diff >= min_diff
        ]
        ranked.sort(reverse=True)
        return [k for _, k in ranked]

    def dead_inputs(self, min_attempts: int = 4, max_diff: float = 1.0, limit: int = 5) -> list[str]:
        """Return repeatedly tried inputs whose maximum observed visual diff stayed negligible."""
        if not any(rec.max_diff >= 2.0 for rec in self.probe_stats.values()):
            return []
        dead = [
            (rec.attempts, rec.mean_diff, k)
            for k, rec in self.probe_stats.items()
            if rec.attempts >= min_attempts and rec.max_diff < max_diff
        ]
        dead.sort(key=lambda item: (-item[0], item[1]))
        return [f"{k}({mean_d:.1f}%x{att})" for att, mean_d, k in dead[:limit]]

    def untried_keys(self, limit: int = 6) -> list[str]:
        """Candidate keys from controls/description not yet tested in live play."""
        return [k for k in self.candidate_keys if k not in self.probe_stats][:limit]

    def effect_summary(self, limit: int = 6) -> str:
        """Compact empirical input responsiveness + dead-input summary for Coach."""
        working = [
            f"{k}:{self.probe_stats[k].mean_diff:.1f}%(x{self.probe_stats[k].attempts})"
            for k in self.responsive_keys()[:limit]
        ]
        dead = self.dead_inputs(limit=4)
        parts: list[str] = []
        if working:
            parts.append(", ".join(working))
        if dead:
            parts.append("dead=" + ", ".join(dead))
        return " | ".join(parts)


@dataclass
class MetaMemory:
    """Safe cross-game meta-knowledge accumulated over the 32-game session.

    Stores only genre-agnostic interaction statistics (never game-specific rules
    or coordinates from previous games).
    """

    games_played: int = 0
    opener_success_counts: dict[str, int] = field(
        default_factory=lambda: {"Space": 0, "Enter": 0, "click_center": 0, "click_salient": 0}
    )

    def preferred_opener_order(self) -> list[str]:
        """Rank universal opening inputs by how often they unlocked prior games."""
        base = ["Space", "Enter", "click_center", "click_salient"]
        return sorted(base, key=lambda k: self.opener_success_counts.get(k, 0), reverse=True)

    def note_opener_success(self, opener: str) -> None:
        if opener in self.opener_success_counts:
            self.opener_success_counts[opener] += 1


class LifecycleTracker:
    """Detects game transitions and intra-game browser reloads/relaunches."""

    def __init__(self) -> None:
        self.last_elapsed: float = float("inf")
        self.game_count: int = 0
        self.meta = MetaMemory()
        self.state: GameState | None = None

    def update(self, obs: Any) -> tuple[GameState, bool, bool]:
        """Update lifecycle state for current observation.

        Returns:
            (state, is_new_game, is_reload)
        """
        last_action = getattr(obs, "last_action", None) or {}
        is_new_game = (
            self.state is None
            or obs.elapsed_s < self.last_elapsed
            or (obs.elapsed_s == self.last_elapsed and not last_action)
        )
        is_reload = False

        if is_new_game:
            self.game_count += 1
            self.meta.games_played = self.game_count
            info = obs.info or {}
            desc = str(info.get("description", ""))
            ctrl = str(info.get("controls", ""))
            w = int(info.get("width", 800))
            h = int(info.get("height", 600))
            keys = extract_candidate_keys(ctrl, desc)
            self.state = GameState(
                game_index=self.game_count,
                description=desc,
                controls=ctrl,
                width=w,
                height=h,
                candidate_keys=keys,
                uses_mouse=controls_mention_mouse(ctrl, desc),
                require_click_start=controls_require_click_start(ctrl, desc),
                uses_drag=controls_mention_drag(ctrl, desc),
                avoid_keys=extract_trap_keys(ctrl, desc),
                intro_wait_s=controls_intro_wait_s(ctrl, desc),
                probe_queue=list(keys[:8]),
                title=str(info.get("title", "")).strip(),
                genre=str(info.get("genre", "")).strip(),
            )
        else:
            assert self.state is not None
            dropped = last_action.get("dropped") or []
            if any(d.get("code") in ("reload", "relaunch") for d in dropped):
                is_reload = True
                if self.state.restarts < 4:
                    self.state.restarts += 1
                    self.state.opening_escaped = False
                    self.state.static_steps = 0
                    self.state.pending_action_label = ""
                    self.state.active_action_label = ""
                    self.state.pending_screen_key = ""
                    self.state.active_screen_key = ""
                    self.state.pending_probe = None
                    self.state.active_probe = None
                    self.state._last_turn_skipped = False
                    self.state._startup_noop_cleared = False
                    self.state.recent_noops.clear()
                    self.state.screen_noops.clear()

        self.last_elapsed = float(obs.elapsed_s)
        assert self.state is not None
        self.state.turn += 1
        return self.state, is_new_game, is_reload
