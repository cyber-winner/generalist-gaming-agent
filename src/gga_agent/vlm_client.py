"""Asynchronous OpenAI-compatible System 2 VLM client (Fast DSL Actor + Background Coach)."""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx

from gga.protocol import Action

from .dsl import compile_dsl
from .perception import annotate_grid_999_jpeg
from .protocol_utils import validate_safe_action

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)

_DSL_GRAMMAR = (
    "Commands (0-999 magenta grid: 0=left/top, 999=right/bottom):\n"
    "  click X Y                move+left click (menus/buttons/tiles/targets)\n"
    "  rclick X Y               move+right click\n"
    "  clicks X Y N             move+N rapid left clicks\n"
    "  move X Y [MS]            steer/aim pointer WITHOUT clicking (default 450ms)\n"
    "  drag X1 Y1 X2 Y2         press at X1 Y1, drag to X2 Y2, release (shaping roads, aiming pulses)\n"
    "  tap Space [N]            quick press (N=1 on menus/turn-based grids; or MS hold if >=80)\n"
    "  hold d [MS]              hold key(s) joined with '+' (e.g. `hold d 800`, `hold d+Space 500`)\n"
    "  hold Mouse X Y [MS]      move to X Y and hold left button MS ms (auto-releases)\n"
    "  hold d+Mouse X Y [MS]    move to X Y and hold key+left button\n"
    "  wait MS                  idle MS\n"
    "  type TEXT                type text\n"
    "Prefer ONE clean command; use ';' only for arm-and-move (`hold Mouse 500 500 400; move 550 200 400`) or multi-key combos. "
    "Never prepend `move X Y` to `click`/`hold Mouse` at same coords. Never write 'KEY', 'KEYS', or 'release'."
)

ACTOR_SYSTEM_PROMPT = (
    "You are a real-time browser game agent (20 FPS, 200ms ticks).\n"
    f"{_DSL_GRAMMAR}\n"
    "Rules:\n"
    "- Escape menus/game-over screens immediately (click Start/Play/Retry or tap key shown on screen like Space/Enter/r).\n"
    "- Never combine opposing directions (no w+s, a+d, ArrowUp+ArrowDown, ArrowLeft+ArrowRight).\n"
    "- Match input style to controls: use `move X Y 500` WITHOUT clicking when controls say ONLY move mouse; for arm-move-release/pulse/drag games use `drag X1 Y1 X2 Y2` or `hold Mouse X1 Y1 400; move X2 Y2 400`; for sliding grids try Arrow keys (`tap ArrowUp 1`) if clicking fails.\n"
    "- Commit to purposeful 500-1200ms holds/drags for thrust/bridge/dig/road games, 300-450ms ONLY for tight steering, or 1 crisp tap/click on turn-based grids. Reply ONE line starting directly with a DSL command (NO prose)."
)

COACH_SYSTEM_PROMPT = (
    "You are the strategic coach for a real-time browser game agent. "
    "Analyze the brief, frames (last is NOW), and input/diff log.\n"
    f"{_DSL_GRAMMAR}\n"
    "Reply in 5 terse lines (<6 words per line):\n"
    "SCREEN: <menu|playing|game_over|paused + key object>\n"
    "SCORE: <score/status or ?>\n"
    "LEARNED: <what worked vs failed>\n"
    "PLAN: <concise tactic + 0-999 coords>\n"
    "ACT: <one short DSL command now>"
)


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    m = _JSON_BLOCK_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def _b64_jpeg(raw_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(raw_bytes).decode("ascii")


def resolve_pct_params(params: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Convert x_pct/y_pct (or nested sequence step x_pct/y_pct) into pixel coordinates."""
    out = dict(params or {})

    def _conv_obj(obj: dict[str, Any]) -> dict[str, Any]:
        res = dict(obj)
        if "x_pct" in res and "y_pct" in res:
            res["x"] = int(round(float(res.pop("x_pct")) * max(1, width - 1) / 100.0))
            res["y"] = int(round(float(res.pop("y_pct")) * max(1, height - 1) / 100.0))
        if "x2_pct" in res and "y2_pct" in res:
            res["x2"] = int(round(float(res.pop("x2_pct")) * max(1, width - 1) / 100.0))
            res["y2"] = int(round(float(res.pop("y2_pct")) * max(1, height - 1) / 100.0))
        return res

    out = _conv_obj(out)
    if isinstance(out.get("steps"), list):
        out["steps"] = [_conv_obj(s) if isinstance(s, dict) else s for s in out["steps"]]
    return out


def parse_actor_reply(
    raw_text: str,
    width: int,
    height: int,
    meta: dict[str, Any] | None = None,
) -> tuple[Action, str] | None:
    """Parse either compact DSL command line or JSON tool reply into a validated Action."""
    cleaned = re.sub(r"(?s)<think>.*?</think>", "", raw_text).strip()
    cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*|\s*```$", "", cleaned).strip()
    if not cleaned:
        return None

    # First try compact DSL (first non-empty, non-fence line)
    first_line = next(
        (ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("```")),
        "",
    )
    if first_line and not first_line.startswith("{"):
        default_hold_ms = int(os.environ.get("GGA_DEFAULT_HOLD_MS", "1400"))
        act = compile_dsl(first_line, width, height, default_hold_ms=default_hold_ms, meta=meta)
        if act is not None:
            return act, first_line[:100]

    # Fallback: JSON reply
    parsed = _extract_json(cleaned)
    if parsed and isinstance(parsed.get("tool"), str):
        params = resolve_pct_params(parsed.get("params") or {}, width, height)
        act = validate_safe_action(parsed["tool"].strip(), params, width, height, meta=meta)
        return act, str(parsed.get("obs", ""))[:100]
    return None


def parse_coach_reply(raw_text: str) -> dict[str, str]:
    """Parse 5-line SCREEN/SCORE/LEARNED/PLAN/ACT coach output."""
    cleaned = re.sub(r"(?s)<think>.*?</think>", "", raw_text).strip()
    fields = {"SCREEN": "", "SCORE": "", "LEARNED": "", "PLAN": "", "ACT": ""}
    for line in cleaned.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        ku = k.strip().upper()
        if ku in fields:
            fields[ku] = v.strip()
    return fields


@dataclass
class ActorDecision:
    action: Action
    summary: str
    game_index: int
    elapsed_s: float
    created_wall_t: float
    latency_s: float


@dataclass
class CoachAdvice:
    screen_state: str
    score_text: str
    learned: str
    plan: str
    act_line: str
    game_index: int
    elapsed_s: float
    scene_hash: str


class VLMManager:
    """Manages non-blocking DSL Actor and background Coach calls to an OpenAI-compatible VLM server."""

    def __init__(self) -> None:
        self.base_url = os.environ.get("GGA_VLM_URL", "").strip().rstrip("/")
        self.model = os.environ.get("GGA_VLM_MODEL", "flashnext").strip()
        self.coach_model = os.environ.get("GGA_COACH_MODEL", self.model).strip()
        self.api_key = os.environ.get("GGA_VLM_API_KEY", "EMPTY").strip()
        self.actor_max_tokens = int(os.environ.get("GGA_ACTOR_MAX_TOKENS", "30"))
        self.coach_max_tokens = int(os.environ.get("GGA_COACH_MAX_TOKENS", "84"))
        self.actor_timeout_s = float(os.environ.get("GGA_ACTOR_TIMEOUT_S", "4.0"))
        self.coach_timeout_s = float(os.environ.get("GGA_COACH_TIMEOUT_S", "12.0"))
        self.disable_thinking = os.environ.get("GGA_DISABLE_THINKING", "1").strip() in {"1", "true", "yes"}

        self._lock = threading.Lock()
        self._actor_busy = False
        self._coach_busy = False
        self._latest_actor: ActorDecision | None = None
        self._latest_coach: CoachAdvice | None = None
        self._min_valid_wall_t: float = 0.0
        self._server_up = False
        self._last_health_check = 0.0
        self._consecutive_errors = 0
        self.last_error: str = ""
        self.total_calls: int = 0
        self.total_ok: int = 0

        self._client = (
            httpx.Client(
                base_url=self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=httpx.Timeout(connect=1.5, read=15.0, write=5.0, pool=1.5),
            )
            if self.base_url
            else None
        )

    @property
    def configured(self) -> bool:
        return self._client is not None

    def check_ready(self, force: bool = False) -> bool:
        if self._client is None:
            return False
        now = time.monotonic()
        if not force and (now - self._last_health_check) < (5.0 if not self._server_up else 30.0):
            return self._server_up
        self._last_health_check = now
        try:
            resp = self._client.get("/models", timeout=1.5)
            self._server_up = resp.status_code == 200
            if self._server_up:
                self._consecutive_errors = 0
        except Exception:
            self._server_up = False
        return self._server_up

    def _chat_text(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        timeout_s: float,
        stop: list[str] | None = None,
    ) -> str | None:
        if self._client is None:
            return None
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if stop:
            payload["stop"] = stop
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        try:
            self.total_calls += 1
            resp = self._client.post("/chat/completions", json=payload, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            raw_text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            self._consecutive_errors = 0
            if raw_text:
                self.total_ok += 1
                self.last_error = ""
            else:
                self.last_error = "empty_reply"
            return raw_text
        except Exception as exc:
            self._consecutive_errors += 1
            self.last_error = repr(exc)[:100]
            if self._consecutive_errors >= 5:
                self._server_up = False
            return None

    def reset_epoch(self) -> None:
        """Invalidate any buffered or in-flight decisions from before a game boundary or reload."""
        with self._lock:
            self._min_valid_wall_t = time.monotonic()
            self._latest_actor = None
            self._latest_coach = None

    def pop_actor_decision(self, game_index: int, max_age_s: float = 2.0) -> ActorDecision | None:
        with self._lock:
            dec = self._latest_actor
            if dec is None:
                return None
            self._latest_actor = None
            min_t = self._min_valid_wall_t
        if dec.game_index != game_index or dec.created_wall_t < min_t or (time.monotonic() - dec.created_wall_t) > max_age_s:
            return None
        return dec

    def pop_coach_advice(self, game_index: int, cur_elapsed_s: float, max_game_lag_s: float = 14.0) -> CoachAdvice | None:
        with self._lock:
            adv = self._latest_coach
            if adv is None:
                return None
            self._latest_coach = None
        if adv.game_index != game_index or (cur_elapsed_s - adv.elapsed_s) > max_game_lag_s:
            return None
        return adv

    @property
    def actor_busy(self) -> bool:
        with self._lock:
            return self._actor_busy

    @property
    def coach_busy(self) -> bool:
        with self._lock:
            return self._coach_busy

    def trigger_actor(
        self,
        *,
        game_index: int,
        elapsed_s: float,
        remaining_s: float,
        width: int,
        height: int,
        description: str,
        controls: str,
        image_bytes: bytes,
        prev_image_bytes: bytes | None,
        coach_summary: str,
        responsive_keys: list[str],
        effect_log: list[str],
        noop_streak: int,
        last_action_err: str | None,
        repeat_count: int = 0,
        last_dsl: str = "",
        cursor_xy_999: tuple[int, int] | None = None,
        recent_noops: list[str] | None = None,
    ) -> bool:
        if not self.check_ready():
            return False
        req_start_t = time.monotonic()
        with self._lock:
            if self._actor_busy:
                return False
            self._actor_busy = True

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                grid_jpg = annotate_grid_999_jpeg(
                    image_bytes, max_side=896, quality=86, cursor_xy_999=cursor_xy_999
                )
                content: list[dict[str, Any]] = []
                if prev_image_bytes is not None:
                    prev_jpg = annotate_grid_999_jpeg(prev_image_bytes, max_side=512, quality=72)
                    content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(prev_jpg)}})
                content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(grid_jpg)}})

                warns: list[str] = []
                noops = list(recent_noops or [])
                if noop_streak >= 3:
                    extra = f" Failed inputs: {noops[-4:]}" if noops else ""
                    warns.append(
                        f"WARNING: screen unchanged for {noop_streak} turns;{extra} "
                        "check HUD for Press R/Start/Retry or switch target/key completely."
                    )
                elif len(noops) >= 3:
                    warns.append(f"NOTE: zero effect from {noops[-3:]}; prefer other targets/keys.")
                if repeat_count >= 3 and last_dsl:
                    warns.append(f"WARNING: repeated `{last_dsl}` {repeat_count}x; pick a DIFFERENT command/coords.")
                warn = ("\n".join(warns) + "\n") if warns else ""
                # Strip probe prefixes so Actor never echoes telemetry strings as DSL commands.
                clean_diffs = [
                    e.replace("probe:", "").replace("unstuck:", "").replace("vlm:", "")
                    for e in effect_log[-6:]
                ]
                ptr_str = f"last_ptr={cursor_xy_999[0]},{cursor_xy_999[1]} " if cursor_xy_999 is not None else ""
                state_txt = (
                    f"t={elapsed_s:.1f}s left={remaining_s:.1f}s viewport={width}x{height} {ptr_str}\n"
                    f"effective_keys={responsive_keys[:6]}\n"
                    f"coach={coach_summary or 'none'}\n"
                    f"diff_log={clean_diffs}\n"
                    f"{warn}"
                    f"last_err={last_action_err or 'none'}\n"
                    "Next DSL command:"
                )
                content.append({"type": "text", "text": state_txt})

                messages = [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    # Static game brief kept at message[1] for prefix-cache hits across turns.
                    {"role": "user", "content": f"Game brief:\nGoal: {description}\nControls: {controls}"},
                    {"role": "user", "content": content},
                ]
                raw = self._chat_text(
                    self.model,
                    messages,
                    self.actor_max_tokens,
                    self.actor_timeout_s,
                    stop=["\n"],
                )
                if raw:
                    parsed = parse_actor_reply(raw, width, height)
                    if parsed is not None:
                        act, summary = parsed
                        dec = ActorDecision(
                            action=act,
                            summary=summary,
                            game_index=game_index,
                            elapsed_s=elapsed_s,
                            created_wall_t=time.monotonic(),
                            latency_s=time.monotonic() - t0,
                        )
                        with self._lock:
                            if req_start_t >= self._min_valid_wall_t:
                                self._latest_actor = dec
                    else:
                        self.last_error = f"unparsed_dsl:{raw[:60]}"
            finally:
                with self._lock:
                    self._actor_busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def trigger_coach(
        self,
        *,
        game_index: int,
        elapsed_s: float,
        scene_hash: str,
        width: int,
        height: int,
        description: str,
        controls: str,
        images: list[bytes],
        probe_report: str,
        effect_log: list[str],
        prev_notes: str,
    ) -> bool:
        if not self.check_ready():
            return False
        req_start_t = time.monotonic()
        with self._lock:
            if self._coach_busy:
                return False
            self._coach_busy = True

        def _worker() -> None:
            try:
                content: list[dict[str, Any]] = []
                for idx, raw_jpg in enumerate(images[-3:]):
                    max_s = 896 if idx == len(images[-3:]) - 1 else 512
                    ann = annotate_grid_999_jpeg(raw_jpg, max_side=max_s, quality=82)
                    content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(ann)}})
                content.append(
                    {
                        "type": "text",
                        "text": (
                            f"t={elapsed_s:.1f}s viewport={width}x{height}\n"
                            f"probed_keys={probe_report}\n"
                            f"recent_effects={effect_log[-10:]}\n"
                            f"prev_notes={prev_notes or 'none'}"
                        ),
                    }
                )
                messages = [
                    {"role": "system", "content": COACH_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Goal: {description}\nControls: {controls}"},
                    {"role": "user", "content": content},
                ]
                raw = self._chat_text(self.coach_model, messages, self.coach_max_tokens, self.coach_timeout_s)
                if raw:
                    fields = parse_coach_reply(raw)
                    adv = CoachAdvice(
                        screen_state=fields["SCREEN"][:120],
                        score_text=fields["SCORE"][:60],
                        learned=fields["LEARNED"][:200],
                        plan=fields["PLAN"][:280],
                        act_line=fields["ACT"][:120],
                        game_index=game_index,
                        elapsed_s=elapsed_s,
                        scene_hash=scene_hash,
                    )
                    with self._lock:
                        if req_start_t >= self._min_valid_wall_t:
                            self._latest_coach = adv
            finally:
                with self._lock:
                    self._coach_busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True
