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

from .autopilot import extract_controller_source
from .dsl import compile_dsl, has_opposing_dirs
from .perception import annotate_grid_999_jpeg, make_diff_image_jpeg
from .protocol_utils import validate_safe_action

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)

_DSL_GRAMMAR = (
    "Commands (0-999 magenta grid: 0=left/top, 999=right/bottom):\n"
    "  click X Y                move+left click (menus/buttons/tiles/targets)\n"
    "  rclick X Y               move+right click\n"
    "  clicks X Y N             move+N rapid left clicks\n"
    "  move X Y [MS]            steer/aim pointer WITHOUT clicking (default 450ms)\n"
    "  drag X1 Y1 X2 Y2         press at X1 Y1, drag while held to X2 Y2, release\n"
    "  tap Space [N]            quick press (N=1 on menus/turn-based grids; or MS hold if >=80)\n"
    "  hold d [MS]              hold key(s) joined with '+' (e.g. `hold d 800`, `hold d+Space 500`)\n"
    "  hold Mouse X Y [MS]      move to X Y and hold left button MS ms (releases at end)\n"
    "  hold d+Mouse X Y [MS]    move to X Y and hold key+left button\n"
    "  wait MS                  idle MS\n"
    "  scroll X Y DY            scroll wheel at X Y (DY>0 down, DY<0 up)\n"
    "  clear                    clear focused text box\n"
    "  type TEXT                type text\n"
    "Chain with ';', e.g. `hold d 400; hold d+Space 400` or `hold a+ArrowLeft 600; tap Space 1`. "
    "Never prepend `move X Y` to `click`/`hold Mouse` at the same coords. Never write 'KEY', 'KEYS', or 'release'."
)

_TURN_GRID_TIP = (
    "\nTurn-based/grid games: read the HUD first (energy, steps, health, floor, score), "
    "route toward the goal, exit, or pickup, avoid walls, and never repeat moves that changed nothing."
)

ACTOR_SYSTEM_PROMPT = (
    "You are a real-time browser game agent (20 FPS, 200ms ticks).\n"
    f"{_DSL_GRAMMAR}\n"
    "Rules:\n"
    "- Escape menus/game-over screens immediately (click Start/Play/Retry/Next — prefer Easy/Cadet if modes shown — or tap key shown like Space/Enter).\n"
    "- Never combine opposing directions (no w+s, a+d, ArrowUp+ArrowDown, ArrowLeft+ArrowRight, or Left;Right).\n"
    "- Never idle with `wait` unless waiting out an active cutscene/cooldown; act decisively on targets, tiles, controls, or upgrades.\n"
    "- Match controls: use `move X Y 500` WITHOUT clicking when steering/aiming pointer (never follow with `click` at the same spot); use `drag X1 Y1 X2 Y2` when pointer must stay held while moving; in grid/puzzle/turn-based games one `tap KEY 1` is one move (holding moves only once).\n"
    "- Use 500-900ms holds/drags (or an open-ended final hold) in fast action games, 200-400ms for tight steering, exact 350-750ms `hold Mouse X Y MS` for hold-and-release timing/charge gauges, or `tap`/`click` on grids. Reply ONE concise DSL command line (max 2 clauses, NO prose)."
    f"{_TURN_GRID_TIP}"
)

COACH_SYSTEM_PROMPT = (
    "You are the strategic coach for a real-time browser game agent. "
    "Analyze the brief, frames (last is NOW), and input/diff log.\n"
    f"{_DSL_GRAMMAR}\n"
    "Reply in 5 ultra-terse lines (<5 words per line):\n"
    "SCREEN: <menu|playing|game_over|paused + key object>\n"
    "SCORE: <score/status or ?>\n"
    "LEARNED: <what worked vs failed>\n"
    "PLAN: <tactic + 0-999 coords>\n"
    "ACT: <one short DSL command>"
)

AUTOPILOT_COACH_EXT = (
    "\nFor fast reflex games (shooters, arcade dodgers, catchers, paddle/pong, line-followers) where VLM latency is too slow, "
    "append `CODE:` with a short Python `def control(s):` running every 0.2s from pixels, returning one full DSL line "
    "(e.g. 'hold a+Mouse 600 300', 'hold ArrowLeft', 'move 600 300'), '' to keep current hold, 'release' to stop moving, or 'DONE' to exit. Pixel API (0-999 grid):\n"
    "  s.me() -> player Blob once tracking locks (COLOURS says `= s.me()`), else None -> find player by RGB!\n"
    "  s.find((r,g,b), tol=30) -> Blobs largest-first (.x,.y,.w,.h,.n,.rgb,.static); skip `.static` for enemies/targets.\n"
    "  s.moving(tol=30) -> changed Blobs; s.nearest(blobs, x, y=None); s.lead(blob, sec=0.2) -> predicted (x,y); s.dist(a, b); s.pixel(x, y); s.mem (dict); math, random\n"
    "Rules for `control(s)`:\n"
    "- Use s.me() when COLOURS identifies it, else find by RGB from COLOURS (tol 30-55). If not found, return '' or fire rather than pinning into a corner.\n"
    "- NEVER return an unconditional constant movement hold (like `return 'hold ArrowRight'`); always branch on live `s.me()`, `s.find(...)`, or `s.moving()` positions relative to targets/line/hazards, else return '' or 'DONE'.\n"
    "- NEVER emit oscillating opposing holds in one command (never 'hold d 100; hold a 100' or 'Left;Right').\n"
    "- Paddle/catcher/line-follower: return 'hold ArrowLeft' when left of target, 'hold ArrowRight' when right, 'release' when aligned (never return '' to stop; '' keeps the previous hold running!).\n"
    "- Shooter example:\n"
    "```python\n"
    "def control(s):\n"
    "    p = s.me() or s.nearest(s.find((240, 240, 240)), 500, 500)\n"
    "    foes = [f for f in s.find((200, 40, 40), tol=50) if not f.static] or [b for b in s.moving() if not p or s.dist(b, p) > 45]\n"
    "    if not p or not foes:\n"
    "        return f'hold Mouse {int(500 + 220 * math.cos(s.t * 3))} {int(500 + 220 * math.sin(s.t * 3))}'\n"
    "    f = s.nearest(foes, p.x, p.y)\n"
    "    tx, ty = s.lead(f, 0.2)\n"
    "    kx = 'a' if (f.x > p.x and p.x > 110) else ('d' if p.x < 890 else '')\n"
    "    ky = 'w' if (f.y > p.y and p.y > 110) else ('s' if p.y < 890 else '')\n"
    "    mv = '+'.join(k for k in (kx, ky) if k)\n"
    "    return f'hold {mv + \"+\" if mv else \"\"}Mouse {tx} {ty}'\n"
    "```\n"
    "- CRITICAL: On menus, game-over, tutorials, strategy/artillery/network, puzzle/tile-sliding/rotation, flying/pitch/heading-rotation games, road/terrain `drag` games, timed hold-to-extend bridges, platformer jump-timing, clicker/upgrade-buyer, and tower defence, ALWAYS write `CODE: none`!\n"
    "- No imports/while loops/comments. To resume or preserve a working controller: `CODE: keep`."
)

AUTOPILOT_COACH_PROMPT = (
    "You are the strategic coach for a real-time browser game agent. "
    "Analyze the brief, frames, CHANGES diff image, COLOURS blobs, CONTROLLER telemetry, and recent_effects.\n"
    f"{_DSL_GRAMMAR}\n"
    "Tactics by genre (score tracks best value reached; restart fast on game over and carry learned rules forward):\n"
    "- Clicker / idle / strategy / tycoon / management: click main action fast (`clicks`), buy affordable upgrades/workers/units, explore panels/tabs; never wait idly or hit Prestige/Reset.\n"
    "- Tower defence: place towers beside path bends, upgrade strong ones, send next wave early.\n"
    "- Sliding / merge / rotation puzzles (`2048`, `15-puzzle`, `sokoban`, element-drop): single `tap` steps (`tap ArrowUp 1`), track zero-effect moves; for merge puzzles lock one corner by alternating two main directions (a controller cycling them plays fast).\n"
    "- Card / tableau games: move aces and low cards to foundations first, uncover face-down stacks, build alternating colors, draw from stock.\n"
    "- Sports / physics / golf: aim carefully and adjust angle/power from where the previous shot landed; rhythm: press lane keys as notes hit the line.\n"
    "- Roguelike / exploration: explore, fight, grab pickups/upgrades, take exits/stairs to advance.\n"
    "- Platformer / runner / bridge-timing: move right/up, jump hazards; on hold-to-extend bridges estimate gap width vs screen (`400ms`~short, `700ms`~medium) and command `hold Mouse 500 500 MS`, adjusting MS from diff (`CODE: none`).\n"
    "- Racing / road-shaping: on `drag` road games draw gentle paths ahead of the vehicle (`CODE: none`); if Left/Right rotate car heading (rather than moving sideways), steer by heading-to-road angle and reverse briefly if stuck.\n"
    "- Shooter / arena / dodger / line-follower: keep moving away from walls, dodge projectiles, aim at nearest threat, grab power-ups; on flight games maintain airspeed and gentle nose-up pitch.\n"
    "- Tutorials / dialogs / menus / game-over: obey on-screen prompt or click Play/Start/Retry immediately.\n"
    "MODE: `live` (default for action/shooters/racers/platformers/clickers/2048-like rapid games) OR `turns` (ONLY when screen sits still waiting for deliberate mouse clicks/drags like turn-based puzzles, board/card games, strategy, or golf/aiming between shots: Actor pauses and ONLY your ACT plays once per reply).\n"
    "Keep internal thinking brief (<300 words) so replies finish quickly without truncating.\n"
    "Verify coordinates and COLOURS carefully, then output concisely in this exact format:\n"
    "SCREEN: <menu|playing|game_over|paused + key object>\n"
    "SCORE: <score/money/level or ?>\n"
    "LEARNED: <rules established + what recent inputs changed or failed>\n"
    "PLAN: <concrete tactic with 0-999 coords/RGBs for next 20s>\n"
    "MODE: <live|turns>\n"
    "ACT: <one valid DSL command>"
    f"{AUTOPILOT_COACH_EXT}"
    f"{_TURN_GRID_TIP}"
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
    crop_box: tuple[int, int, int, int] | None = None,
) -> tuple[Action, str] | None:
    """Parse either compact DSL command line or JSON tool reply into a validated Action."""
    cleaned = re.sub(r"(?s)<think>.*?</think>", "", raw_text).strip()
    cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*|\s*```$", "", cleaned).strip()
    if not cleaned:
        return None

    # First try compact DSL across up to 4 non-empty lines (stripping prose wrappers/comments)
    default_hold_ms = int(os.environ.get("GGA_ACTOR_DEFAULT_HOLD_MS", os.environ.get("GGA_DEFAULT_HOLD_MS", "900")))
    for ln in cleaned.splitlines()[:4]:
        cand = ln.strip()
        cand = re.sub(r"^(?:next|cmd|command|dsl|action)\s*:\s*", "", cand, flags=re.I)
        cand = re.sub(r"\s+(?:--|//).*$", "", cand).strip().strip("`").strip()
        if not cand or cand.startswith("{"):
            continue
        if has_opposing_dirs(cand) and ";" in cand:
            cand = cand.split(";", 1)[0].strip()
        act = compile_dsl(cand, width, height, default_hold_ms=default_hold_ms, meta=meta, crop_box=crop_box)
        if act is not None:
            return act, cand[:100]

    # Fallback: JSON reply
    parsed = _extract_json(cleaned)
    if parsed and isinstance(parsed.get("tool"), str):
        params = resolve_pct_params(parsed.get("params") or {}, width, height)
        act = validate_safe_action(parsed["tool"].strip(), params, width, height, meta=meta)
        return act, str(parsed.get("obs", ""))[:100]
    return None


def parse_coach_reply(raw_text: str) -> dict[str, str]:
    """Parse SCREEN/SCORE/LEARNED/REFLECT/PLAN/MODE/ACT and optional CODE block coach output."""
    cleaned = re.sub(r"(?s)<think>.*?</think>", "", raw_text).strip()
    fields = {"SCREEN": "", "SCORE": "", "LEARNED": "", "REFLECT": "", "PLAN": "", "MODE": "", "ACT": "", "CODE": ""}
    lines = cleaned.splitlines()
    for idx, line in enumerate(lines):
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        ku = k.strip().strip("*").upper()
        if ku not in fields:
            continue
        if ku == "CODE":
            rest = v.strip()
            low = rest.lower()
            if low in ("none", "keep", "off"):
                fields["CODE"] = low
            else:
                src = extract_controller_source(rest + "\n" + "\n".join(lines[idx + 1 :]))
                fields["CODE"] = src or rest
            break
        fields[ku] = v.strip()
    if not fields["CODE"] and fields["ACT"]:
        m_act = re.search(r"(?im)^\s*\**\s*ACT\s*\**\s*:[^\n]*\n(.*)$", cleaned, re.S)
        if m_act and "def control" in m_act.group(1):
            tail = m_act.group(1).strip()
            blk = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", tail, re.I | re.S)
            if blk and "```" not in blk.group(1):
                src = extract_controller_source(blk.group(1))
                if src:
                    fields["CODE"] = src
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
    crop_box: tuple[int, int, int, int] | None = None
    code_text: str = ""
    reflect_line: str = ""
    mode_line: str = ""
    scene_changes: int | None = None


def _format_brief(description: str, controls: str, title: str = "", genre: str = "") -> str:
    """Build brief header including title/genre when supplied by the harness."""
    lines: list[str] = []
    if title:
        lines.append(f"Title: {title}")
    if genre:
        lines.append(f"Genre: {genre}")
    lines.append(f"Goal: {description}")
    lines.append(f"Controls: {controls}")
    return "\n".join(lines)


class CoachConvo:
    """Per-game stateful Coach conversation preserving reasoning prefix for KV reuse."""

    def __init__(self, trim_tokens: int = 8000, keep_pairs: int = 2) -> None:
        self.trim_tokens = trim_tokens
        self.keep_pairs = keep_pairs
        self.messages: list[dict[str, Any]] = []
        self.turns: int = 0
        self.tokens: int = 0
        self.think_in_content: bool = False
        self.think_used: bool = False

    def add(
        self,
        user_msg: dict[str, Any],
        reply_text: str,
        thought: str,
        total_tokens: int,
        *,
        used_think: bool = False,
    ) -> None:
        assistant: dict[str, Any] = {"role": "assistant", "content": reply_text}
        if thought:
            if self.think_in_content:
                assistant["content"] = f"<think>\n{thought}\n</think>\n\n{reply_text}"
            else:
                assistant["reasoning_content"] = thought
        self.messages.extend([user_msg, assistant])
        self.turns += 1
        self.tokens = total_tokens
        if used_think or thought:
            self.think_used = True

    def maybe_trim(self, head_summary: str) -> None:
        if self.tokens < self.trim_tokens or not self.messages:
            return
        if len(self.messages) >= 2 * (self.keep_pairs + 1):
            kept = json.loads(json.dumps(self.messages[-2 * self.keep_pairs :]))
            for m in kept[:-2]:
                if m.get("role") == "user" and isinstance(m.get("content"), list):
                    m["content"] = [p for p in m["content"] if p.get("type") == "text"]
            first = kept[0]
            prefix = f"{head_summary}\n(Earlier turns omitted; build on your prior conclusions.)\n\n"
            if isinstance(first.get("content"), list):
                for part in first["content"]:
                    if part.get("type") == "text":
                        part["text"] = prefix + part["text"]
                        break
            else:
                first["content"] = prefix + str(first.get("content", ""))
            self.messages = kept
            self.tokens = 0
            return
        # Below keep_pairs depth, strip stale image attachments when token budget is reached.
        for m in self.messages[:-2]:
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                m["content"] = [p for p in m["content"] if p.get("type") == "text"]
        self.tokens = 0


class VLMManager:
    """Manages non-blocking DSL Actor and background Coach calls to an OpenAI-compatible VLM server."""

    def __init__(self) -> None:
        self.base_url = os.environ.get("GGA_VLM_URL", "").strip().rstrip("/")
        self.model = os.environ.get("GGA_VLM_MODEL", "flashnext").strip()
        self.coach_model = os.environ.get("GGA_COACH_MODEL", self.model).strip()
        self.api_key = os.environ.get("GGA_VLM_API_KEY", "EMPTY").strip()
        self.actor_max_tokens = int(os.environ.get("GGA_ACTOR_MAX_TOKENS", "34"))
        self.coach_max_tokens = int(os.environ.get("GGA_COACH_MAX_TOKENS", "56"))
        self.actor_timeout_s = float(os.environ.get("GGA_ACTOR_TIMEOUT_S", "4.0"))
        self.coach_timeout_s = float(os.environ.get("GGA_COACH_TIMEOUT_S", "12.0"))
        self.disable_thinking = os.environ.get("GGA_DISABLE_THINKING", "1").strip() in {"1", "true", "yes"}
        self.coach_think_tokens = int(os.environ.get("GGA_COACH_THINK_TOKENS", "0"))
        self.coach_trim_tokens = int(os.environ.get("GGA_COACH_TRIM_TOKENS", "8000"))
        self.coach_keep_pairs = int(os.environ.get("GGA_COACH_KEEP_PAIRS", "2"))
        self.coach_keep_prefix_think = os.environ.get("GGA_COACH_KEEP_PREFIX_THINK", "0").strip() in {"1", "true", "yes"}
        self.coach_stateful = os.environ.get("GGA_COACH_STATEFUL", "0").strip() in {"1", "true", "yes"}
        self.enable_autopilot = os.environ.get("GGA_ENABLE_AUTOPILOT", "0").strip() in {"1", "true", "yes"}
        self._coach_convo = CoachConvo(trim_tokens=self.coach_trim_tokens, keep_pairs=self.coach_keep_pairs)

        self._lock = threading.Lock()
        self._actor_busy = False
        self._actor_done = threading.Event()
        self._actor_done.set()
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

    def _post_chat_raw(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any] | None:
        if self._client is None:
            return None
        try:
            self.total_calls += 1
            resp = self._client.post("/chat/completions", json=payload, timeout=timeout_s)
            resp.raise_for_status()
            self._consecutive_errors = 0
            return resp.json()
        except Exception as exc:
            self._consecutive_errors += 1
            self.last_error = repr(exc)[:100]
            if self._consecutive_errors >= 5:
                self._server_up = False
            return None

    def _chat_text(
        self,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        timeout_s: float,
        stop: list[str] | None = None,
    ) -> str | None:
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
        data = self._post_chat_raw(payload, timeout_s)
        if not data:
            return None
        msg = data["choices"][0]["message"]
        raw_text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        if raw_text:
            self.total_ok += 1
            self.last_error = ""
        else:
            self.last_error = "empty_reply"
        return raw_text

    def _chat_coach(
        self,
        sys_prompt: str,
        brief_text: str,
        user_content: list[dict[str, Any]],
        head_summary: str,
        *,
        allow_think: bool = True,
    ) -> str | None:
        if (self.coach_think_tokens <= 0 or not allow_think) and not self.coach_stateful:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": brief_text},
                {"role": "user", "content": user_content},
            ]
            return self._chat_text(self.coach_model, messages, self.coach_max_tokens, self.coach_timeout_s)

        if self._client is None:
            return None
        convo = self._coach_convo
        user_msg: dict[str, Any] = {
            "role": "user",
            "content": user_content if convo.turns else ([{"type": "text", "text": brief_text + "\n"}] + user_content),
        }
        convo.maybe_trim(head_summary)
        hist = convo.messages if self.coach_stateful else []
        messages = [{"role": "system", "content": sys_prompt}] + hist + [user_msg]
        use_think = (
            allow_think or (self.coach_keep_prefix_think and convo.think_used)
        ) and self.coach_think_tokens > 0
        payload: dict[str, Any] = {
            "model": self.coach_model,
            "messages": messages,
            "max_tokens": (self.coach_think_tokens if use_think else 0) + self.coach_max_tokens,
            "temperature": 0.6 if use_think else 0.0,
            "chat_template_kwargs": {"enable_thinking": use_think, "preserve_thinking": True},
        }
        if use_think:
            payload["top_p"] = 0.95
            payload["top_k"] = 20

        timeout_s = max(self.coach_timeout_s, 90.0 if use_think else self.coach_timeout_s)
        try:
            self.total_calls += 1
            resp = self._client.post("/chat/completions", json=payload, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            self._consecutive_errors = 0
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (400, 422) and hist and not convo.think_in_content:
                convo.think_in_content = True
                for m in convo.messages:
                    rc = m.pop("reasoning_content", None)
                    if rc:
                        m["content"] = f"<think>\n{rc}\n</think>\n\n{m.get('content', '')}"
                payload["messages"] = [{"role": "system", "content": sys_prompt}] + convo.messages + [user_msg]
                data = self._post_chat_raw(payload, timeout_s)
            else:
                if exc.response.status_code in (400, 413, 422):
                    convo.tokens = 10**9
                self.last_error = repr(exc)[:100]
                return None
        except Exception as exc:
            self._consecutive_errors += 1
            self.last_error = repr(exc)[:100]
            return None

        if not data:
            return None
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        thought = (msg.get("reasoning_content") or "").strip()
        if not thought and "<think>" in raw_content:
            m_think = re.search(r"(?s)<think>(.*?)(?:</think>|$)", raw_content)
            if m_think:
                thought = m_think.group(1).strip()
        out = re.sub(r"(?s)<think>.*?(?:</think>|$)", "", raw_content).strip()
        usage = data.get("usage") or {}
        tot_toks = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)

        if use_think and (not out or choice.get("finish_reason") == "length" or "SCREEN" not in out.upper()):
            fb_user = json.loads(json.dumps(user_msg))
            fb_user["content"][-1]["text"] += (
                f"\n\nANALYSIS SO FAR (unfinished):\n{thought[-3000:]}\n"
                "Reply concisely now starting with SCREEN:, SCORE:, LEARNED:, PLAN:, MODE:, ACT:"
                + (", CODE:" if self.enable_autopilot else ".")
            )
            fb_msgs = [{"role": "system", "content": sys_prompt}] + hist + [fb_user]
            fb_data = self._post_chat_raw(
                {
                    "model": self.coach_model,
                    "messages": fb_msgs,
                    "max_tokens": max(220, self.coach_max_tokens),
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True},
                },
                max(self.coach_timeout_s, 20.0),
            )
            if fb_data:
                fb_raw = (fb_data["choices"][0].get("message") or {}).get("content") or ""
                out = re.sub(r"(?s)<think>.*?(?:</think>|$)", "", fb_raw).strip()
                fb_u = fb_data.get("usage") or {}
                tot_toks = max(tot_toks, int(fb_u.get("prompt_tokens") or 0) + int(fb_u.get("completion_tokens") or 0))

        if out:
            self.total_ok += 1
            self.last_error = ""
            if self.coach_stateful:
                convo.add(user_msg, out, thought, tot_toks, used_think=use_think)
        return out or None

    def reset_epoch(self) -> None:
        """Invalidate any buffered or in-flight decisions from before a game boundary or reload."""
        with self._lock:
            self._min_valid_wall_t = time.monotonic()
            self._latest_actor = None
            self._latest_coach = None
            self._coach_convo = CoachConvo(trim_tokens=self.coach_trim_tokens, keep_pairs=self.coach_keep_pairs)
            self._actor_done.set()

    def wait_for_actor(self, timeout_s: float) -> bool:
        """Wait up to timeout_s for the active Actor HTTP worker to publish a decision or finish."""
        if not self.actor_busy:
            return True
        return self._actor_done.wait(timeout=max(0.0, float(timeout_s)))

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

    def pop_coach_advice(self, game_index: int, cur_elapsed_s: float, max_game_lag_s: float = 120.0) -> CoachAdvice | None:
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
        dead_on_screen: list[str] | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
        prev_age_s: float | None = None,
        reflections: list[str] | None = None,
        cycle_warning: str = "",
        menu_hint: str = "",
        title: str = "",
        genre: str = "",
        untried_keys: list[str] | None = None,
        dead_inputs: list[str] | None = None,
        score_alert: str = "",
    ) -> bool:
        if not self.check_ready():
            return False
        req_start_t = time.monotonic()
        with self._lock:
            if self._actor_busy:
                return False
            self._actor_busy = True
            self._actor_done.clear()

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                grid_jpg = annotate_grid_999_jpeg(
                    image_bytes,
                    max_side=800,
                    quality=90,
                    cursor_xy_999=cursor_xy_999,
                    crop_box=crop_box,
                )
                content: list[dict[str, Any]] = []
                frame_hint = ""
                if prev_image_bytes is not None:
                    prev_jpg = annotate_grid_999_jpeg(prev_image_bytes, max_side=512, quality=72, crop_box=crop_box)
                    content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(prev_jpg)}})
                    age_lbl = f"{prev_age_s:.1f}s ago" if prev_age_s is not None else "earlier"
                    frame_hint = f"First image: {age_lbl}; last image: NOW (use NOW for coords).\n"
                content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(grid_jpg)}})

                warns: list[str] = []
                noops = list(recent_noops or [])
                dead_here = list(dead_on_screen or [])
                if noop_streak >= 3:
                    extra = f" Failed inputs: {noops[-4:]}" if noops else ""
                    warns.append(
                        f"WARNING: screen unchanged for {noop_streak} turns;{extra} "
                        "switch direction, target, or input type completely."
                    )
                elif len(noops) >= 3:
                    warns.append(f"NOTE: zero effect from {noops[-3:]}; prefer other targets/keys.")
                if dead_here:
                    warns.append(f"AVOID dead inputs on this screen: {dead_here[-4:]}")
                if dead_inputs:
                    warns.append(f"DEAD controls overall (zero progress): {dead_inputs[:4]}")
                if score_alert:
                    warns.append(score_alert)
                if untried_keys and (noop_streak >= 3 or bool(score_alert) or elapsed_s >= 4.0):
                    if score_alert or elapsed_s >= 10.0:
                        warns.append(f"TRY UNTRIED key `{untried_keys[0]}` next (untried: {untried_keys[:6]})")
                    else:
                        warns.append(f"UNTRIED control keys: {untried_keys[:6]}")
                discrete_rep = (
                    repeat_count >= 2
                    and last_dsl
                    and not last_dsl.startswith(("hold ", "move ", "drag "))
                    and (noop_streak >= 1 or last_dsl[:40] in dead_here)
                )
                if (repeat_count >= 3 or discrete_rep) and last_dsl:
                    warns.append(f"WARNING: repeated `{last_dsl}` {repeat_count}x; pick a DIFFERENT command/coords.")
                if cycle_warning:
                    warns.append(
                        f"LOOP WARNING: repeating `{cycle_warning}` returned to same view; break cycle with a different first move."
                    )
                warn = ("\n".join(warns) + "\n") if warns else ""
                # Strip probe prefixes so Actor never echoes telemetry strings as DSL commands.
                clean_diffs = [
                    e.replace("probe:", "").replace("unstuck:", "").replace("vlm:", "")
                    for e in effect_log[-6:]
                ]
                ptr_str = f"last_ptr={cursor_xy_999[0]},{cursor_xy_999[1]} " if cursor_xy_999 is not None else ""
                lessons_line = (
                    "lessons=" + " | ".join(reflections) + "\n"
                    if reflections
                    else ""
                )
                menu_line = f"{menu_hint}\n" if menu_hint else ""
                state_txt = (
                    f"{frame_hint}"
                    f"t={elapsed_s:.1f}s left={remaining_s:.1f}s viewport={width}x{height} {ptr_str}\n"
                    f"effective_keys={responsive_keys[:6]}\n"
                    f"coach={coach_summary or 'none'}\n"
                    f"{lessons_line}"
                    f"{menu_line}"
                    f"diff_log={clean_diffs}\n"
                    f"{warn}"
                    f"last_err={last_action_err or 'none'}\n"
                    "Next DSL command:"
                )
                content.append({"type": "text", "text": state_txt})

                messages = [
                    {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
                    # Static game brief kept at message[1] for prefix-cache hits across turns.
                    {"role": "user", "content": f"Game brief:\n{_format_brief(description, controls, title, genre)}"},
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
                    parsed = parse_actor_reply(raw, width, height, crop_box=crop_box)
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
                    self._actor_done.set()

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
        crop_box: tuple[int, int, int, int] | None = None,
        palette_report: str = "",
        controller_status: str = "",
        ctl_note: str = "",
        big_before_frame: tuple[float, bytes] | None = None,
        allow_think: bool = True,
        allow_code: bool = True,
        prev_age_s: float | None = None,
        reflections: list[str] | None = None,
        ask_reflect: bool = False,
        cycle_warning: str = "",
        turn_note: str = "",
        scene_changes: int = 0,
        title: str = "",
        genre: str = "",
        score_history: list[tuple[float, str]] | None = None,
        remaining_s: float | None = None,
        untried_keys: list[str] | None = None,
        score_alert: str = "",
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
                raw_imgs = list(images[-3:])
                if big_before_frame is not None and raw_imgs:
                    raw_imgs = [big_before_frame[1]] + raw_imgs
                content: list[dict[str, Any]] = []
                for idx, raw_jpg in enumerate(raw_imgs):
                    max_s = 1024 if idx == len(raw_imgs) - 1 else 640
                    ann = annotate_grid_999_jpeg(raw_jpg, max_side=max_s, quality=90, crop_box=crop_box)
                    content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(ann)}})
                diff_note = ""
                if (self.enable_autopilot or self.coach_stateful) and len(images) >= 2:
                    diff_jpg = make_diff_image_jpeg(
                        images[-2],
                        images[-1],
                        crop_box=crop_box,
                        max_side=896,
                        quality=90,
                        draw_grid=True,
                    )
                    if diff_jpg is not None:
                        content.append({"type": "image_url", "image_url": {"url": _b64_jpeg(diff_jpg)}})
                        age_txt = f" ({prev_age_s:.1f}s ago -> NOW)" if prev_age_s is not None else ""
                        diff_note = f"\nLast image highlights changed pixels{age_txt} in color on dark grey (with 0-999 grid)."
                if big_before_frame is not None:
                    diff_note += f"\nFirst image is frame at t={big_before_frame[0]:.1f}s right before scene change."
                extra_blocks: list[str] = []
                if score_history:
                    extra_blocks.append("Scores: " + ", ".join(f"{t:.0f}s={s}" for t, s in score_history[-6:]))
                if untried_keys:
                    extra_blocks.append(f"Untried control keys: {untried_keys}")
                if score_alert:
                    extra_blocks.append(score_alert)
                if reflections:
                    extra_blocks.append("LESSONS (apply these changes on retry):\n- " + "\n- ".join(reflections))
                if cycle_warning:
                    extra_blocks.append(f"LOOP_WARNING: repeating route `{cycle_warning}` without progress; break loop.")
                if turn_note:
                    extra_blocks.append(turn_note)
                if palette_report:
                    extra_blocks.append(f"COLOURS:\n{palette_report}")
                if controller_status:
                    extra_blocks.append(f"CONTROLLER:\n{controller_status}")
                if ctl_note:
                    extra_blocks.append(f"CTL_NOTE: {ctl_note}")
                if ask_reflect:
                    extra_blocks.append(
                        "If a run/life/level just ended or reset, add `REFLECT: cause: <what ended it>; change: <one fix for retry>`, else `REFLECT: none`."
                    )
                extra_str = ("\n" + "\n".join(extra_blocks)) if extra_blocks else ""
                warmup_note = (
                    "\nWarmup orientation turn: reply 5 terse lines + CODE: none."
                    if (self.enable_autopilot and not allow_code)
                    else ""
                )
                rem_str = f" left={float(remaining_s):.0f}s" if remaining_s is not None else ""
                state_txt = (
                    f"t={elapsed_s:.1f}s{rem_str} viewport={width}x{height}\n"
                    f"probed_keys={probe_report}\n"
                    f"recent_effects={effect_log[-10:]}\n"
                    f"prev_notes={prev_notes or 'none'}{extra_str}{diff_note}{warmup_note}"
                )
                content.append({"type": "text", "text": state_txt})
                sys_prompt = (
                    AUTOPILOT_COACH_PROMPT if self.enable_autopilot else COACH_SYSTEM_PROMPT
                )
                brief_text = _format_brief(description, controls, title, genre)
                head_summary = f"{brief_text}\nNotes: {prev_notes or 'none'}"
                raw = self._chat_coach(sys_prompt, brief_text, content, head_summary, allow_think=allow_think)
                if raw:
                    fields = parse_coach_reply(raw)
                    adv = CoachAdvice(
                        screen_state=fields["SCREEN"][:120],
                        score_text=fields["SCORE"][:60],
                        learned=fields["LEARNED"][:280],
                        plan=fields["PLAN"][:360],
                        act_line=fields["ACT"][:120],
                        game_index=game_index,
                        elapsed_s=elapsed_s,
                        scene_hash=scene_hash,
                        crop_box=crop_box,
                        code_text=fields.get("CODE", ""),
                        reflect_line=fields.get("REFLECT", "")[:200],
                        mode_line=fields.get("MODE", "")[:32],
                        scene_changes=scene_changes,
                    )
                    with self._lock:
                        if req_start_t >= self._min_valid_wall_t:
                            self._latest_coach = adv
            finally:
                with self._lock:
                    self._coach_busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True
