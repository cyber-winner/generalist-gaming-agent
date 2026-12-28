"""Qwen3.8 Two-Tier Generalist Engine (StartStepAgent / QwenAgent / CtlTracker), v102."""
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from .looks import Looks as _Looks, look_names as _look_names, look_view as _look_view, looks_prompt as _looks_prompt
except ImportError:
    from looks import Looks as _Looks, look_names as _look_names, look_view as _look_view, looks_prompt as _looks_prompt

try:
    from .forecast import ForecastTracker as _ForecastTracker, forecast_enabled as _forecast_enabled
except ImportError:
    from forecast import ForecastTracker as _ForecastTracker, forecast_enabled as _forecast_enabled

try:
    from .flight import FlightMemory as _FlightMemory, flight_controls as _flight_controls, flight_enabled as _flight_enabled
except ImportError:
    from flight import FlightMemory as _FlightMemory, flight_controls as _flight_controls, flight_enabled as _flight_enabled

try:
    from .wayfinder import (
        Wayfinder as _Wayfinder,
        navigable as _wf_navigable,
        played_direction as _wf_played_direction,
        wayfinder_enabled as _wf_enabled,
    )
except ImportError:
    from wayfinder import (
        Wayfinder as _Wayfinder,
        navigable as _wf_navigable,
        played_direction as _wf_played_direction,
        wayfinder_enabled as _wf_enabled,
    )

try:
    from .lab import (
        BackgroundLab as _BackgroundLab,
        LAB_GAP_S as _LAB_GAP_S,
        LAB_MIN_FRAMES as _LAB_MIN_FRAMES,
        LAB_REC_MAX as _LAB_REC_MAX,
        LAB_SETTLE_S as _LAB_SETTLE_S,
        LAB_STALE_S as _LAB_STALE_S,
        LAB_VIEWS_MAX as _LAB_VIEWS_MAX,
        build_lab_system_prompt as _build_lab_system_prompt,
        lab_enabled as _lab_enabled,
        lab_stall_s as _lab_stall_s,
        run_lab_round as _run_lab_round,
    )
except ImportError:
    from lab import (
        BackgroundLab as _BackgroundLab,
        LAB_GAP_S as _LAB_GAP_S,
        LAB_MIN_FRAMES as _LAB_MIN_FRAMES,
        LAB_REC_MAX as _LAB_REC_MAX,
        LAB_SETTLE_S as _LAB_SETTLE_S,
        LAB_STALE_S as _LAB_STALE_S,
        LAB_VIEWS_MAX as _LAB_VIEWS_MAX,
        build_lab_system_prompt as _build_lab_system_prompt,
        lab_enabled as _lab_enabled,
        lab_stall_s as _lab_stall_s,
        run_lab_round as _run_lab_round,
    )

def _looks_enabled():
    return os.environ.get("GGA_LOOKS", "0").strip().lower() in ("1", "true", "yes", "on")

_O1_DIR = str(Path(__file__).resolve().parent / "o1")
if _O1_DIR not in sys.path:
    sys.path.insert(0, _O1_DIR)

def _trace_enabled():
    return os.environ.get("GGA_TRACE_STDERR", "").strip().lower() in ("1", "true", "yes", "on")

def _tlog(msg):
    if _trace_enabled():
        print(f"[TRACE {msg}]", file=sys.stderr, flush=True)

NOTEBOOK_START_TIME = time.time()
SERVED_MODEL_NAME = os.environ.get("GGA_VLM_MODEL", "flashnext").strip() or "flashnext"
SERVED_MODEL_PORT = 8001
_raw_vlm_url = os.environ.get("GGA_VLM_URL", f"http://127.0.0.1:{SERVED_MODEL_PORT}/v1").strip().rstrip("/")
FLASH_URL = _raw_vlm_url[:-3] if _raw_vlm_url.endswith("/v1") else _raw_vlm_url
COACH_MODEL_NAME = os.environ.get("GGA_COACH_MODEL", SERVED_MODEL_NAME).strip() or SERVED_MODEL_NAME
_raw_coach_url = os.environ.get("GGA_COACH_URL", "").strip().rstrip("/")
COACH_URL = (_raw_coach_url[:-3] if _raw_coach_url.endswith("/v1") else _raw_coach_url) if _raw_coach_url else None
LOG = "/kaggle/working/sglang_serve.log"
FLASH_PROC = None
FLASH_ARGS = None


def _flash_healthy(timeout=2.0):
    try:
        with urllib.request.urlopen(f"{FLASH_URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _coach_healthy(timeout=1.5):
    if not COACH_URL or COACH_URL == FLASH_URL:
        return _flash_healthy(timeout)
    try:
        with urllib.request.urlopen(f"{COACH_URL}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def launch_flash():
    return None


def show_log_tail(n=6000):
    return None

# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# 3. Model backend: Qwen3.8-Flash-Next over SGLang's OpenAI-compatible API, plus a manager that waits for the server
#    and relaunches it if it dies.
import base64, contextlib, io, json, os, re, signal, threading, time, urllib.request
from PIL import Image


COACH_THINK = int(os.environ.get('GGA_COACH_THINK_TOKENS', '2000') or 2000) if COACH_URL else 2000   # Coach reasoning budget per call (dual mode can cap lower for dense Coach)
V34_COACH_CACHE_FB = False   # v94/v82 fallback path (faster & higher-scoring than assistant-prefill fallback)
V34_DRAG_FIX = True
COACH_STATS = {'calls': 0, 'fallbacks': 0, 'think_chars': 0, 'seconds': 0.0}


CONVO_TRIM_AT = 44000   # tokens (prompt + reply of the coach's last call): past this the conversation is cut
CONVO_KEEP_PAIRS = 3    # ... back to its last exchanges (older images dropped, brief + journal up front)
COACH_STATS.update(prompt_tokens=0, cached_tokens=0, trims=0, errors=0, think_in_content=0)
CONVO_THINK_IN_CONTENT = False   # set if the server refuses reasoning_content in earlier assistant turns


class CoachConvo:
    """One game's coach conversation: user turns and the coach's replies with their reasoning, appended and
    never rewritten between trims, so SGLang reuses the cached prefix."""

    def __init__(self):
        self.messages, self.turns, self.trims, self.tokens = [], 0, 0, 0

    def add(self, user, out, thought, size):
        a = {'role': 'assistant', 'content': out}
        if thought and CONVO_THINK_IN_CONTENT:
            a['content'] = '<think>\n' + thought + '\n</think>\n\n' + out
        elif thought:
            a['reasoning_content'] = thought
        self.messages += [user, a]
        self.turns += 1
        self.tokens = size


class FlashNextBackend:
    """Qwen3.8-Flash-Next (125B MoE, 6B active) behind SGLang's OpenAI-compatible API; thinking off, greedy."""
    name = 'flashnext'
    # 6B active params + MTP drafting -> no artificial actor sleep (proven best in v82 0.400 LB & v94 0.5097 10g)
    timing = dict(ACT_SECONDS=0.0, PLAN_SECONDS=2.5, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
                  ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000)

    def __init__(self, url, model, coach_url=None, coach_model=None):
        self.url, self.model = url.rstrip('/'), model
        self.coach_url = (coach_url or url).rstrip('/')
        self.coach_model = coach_model or model
        self._tls = threading.local()

    def _endpoint(self):
        return (getattr(self._tls, 'url', None) or self.url).rstrip('/')

    @contextlib.contextmanager
    def _use_coach(self):
        prev = getattr(self._tls, 'url', None)
        self._tls.url = self.coach_url
        try:
            yield
        finally:
            self._tls.url = prev

    @staticmethod
    def _extract_thought(msg):
        return (msg.get('reasoning_content') or msg.get('reasoning') or '').strip()

    def _coach_chat_kwargs(self, enable_thinking, preserve=True):
        kwargs = {'enable_thinking': bool(enable_thinking)}
        cmodel = (getattr(self, 'coach_model', None) or self.model or '').lower()
        if os.environ.get('GGA_VLM_ENGINE', 'sglang').strip().lower() == 'vllm' and 'nemotron' in cmodel:
            # Keep prior-turn <think> blocks intact so vLLM prefix cache holds across Nemotron Coach turns.
            kwargs['truncate_history_thinking'] = False
        elif preserve:
            kwargs['preserve_thinking'] = True
        return kwargs

    @staticmethod
    def _data_url(im):
        cached = getattr(im, 'info', None)
        if isinstance(cached, dict) and '_gga_url' in cached:
            return cached['_gga_url']
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=90)
        url = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
        if isinstance(cached, dict):
            cached['_gga_url'] = url
        return url

    def generate(self, system, images, text, prefill, max_new, mode, budget=None, convo=None):
        if mode == 'plan' and convo is not None:
            return self._converse(convo, system, images, text, prefill, max_new, budget=budget)
        content = [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}} for im in images]
        content.append({'type': 'text', 'text': text})
        body = {
            'model': self.model,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
            'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': int(max_new),
            'chat_template_kwargs': {'enable_thinking': False},
            'skip_special_tokens': True,
        }
        if mode == 'line':
            body['stop'] = ['\n']
        if mode == 'plan' and COACH_THINK > 0:
            body['model'] = self.coach_model
            return self._think_plan(body, prefill, max_new, budget=budget)
        req = urllib.request.Request(f'{self.url}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15 if mode == 'line' else 60) as r:   # a hung actor call must not freeze a game for a minute
            msg = json.loads(r.read())['choices'][0]['message']
        out = (msg.get('content') or self._extract_thought(msg)).strip()
        out = re.sub(r'(?s)<think>.*?</think>', '', out).strip()
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post(self, body, timeout):
        req = urllib.request.Request(f'{self._endpoint()}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())['choices'][0]

    @staticmethod
    def _strip_think(raw):
        return re.sub(r'(?s)<think>.*?</think>', '', (raw or '')).strip()

    @staticmethod
    def _coach_first_max_tokens(think_toks, max_new, budgeted):
        pad = int(os.environ.get('GGA_COACH_THINK_PAD', '0') or 0)
        headroom = min(int(max_new), pad) if (budgeted and pad > 0) else int(max_new)
        return int(think_toks) + headroom

    _THOUGHT_TAIL_CHARS = 3600

    def _think_plan(self, body, prefill, max_new, budget=None):
        t0 = time.time()
        think_toks = COACH_THINK if budget is None else int(budget)
        tb = dict(body, model=self.coach_model, temperature=0.6, top_p=0.95, top_k=20,
                  max_tokens=self._coach_first_max_tokens(think_toks, max_new, budget is not None),
                  chat_template_kwargs=self._coach_chat_kwargs(True, preserve=False))
        _pp = float(os.environ.get('GGA_COACH_PRESENCE_PENALTY', '0') or 0)
        if _pp > 0:
            tb['presence_penalty'] = _pp
        with self._use_coach():
            ch = self._post(tb, 150)
        msg = ch.get('message') or {}
        out = self._strip_think(msg.get('content'))
        thought = self._extract_thought(msg)
        COACH_STATS['calls'] += 1
        COACH_STATS['think_chars'] += len(thought)
        if not out or ch.get('finish_reason') == 'length' or 'SCREEN' not in out.upper():
            COACH_STATS['fallbacks'] += 1
            fb = json.loads(json.dumps(body))
            fb.update(model=self.coach_model, temperature=0.0, top_p=1.0, top_k=1, max_tokens=int(max_new),
                      chat_template_kwargs=self._coach_chat_kwargs(False, preserve=False))
            last = fb['messages'][1]['content'][-1]
            last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-self._THOUGHT_TAIL_CHARS:]
                            + '\n\nNow reply in exactly the required format.')
            with self._use_coach():
                out2 = self._strip_think((self._post(fb, 60).get('message') or {}).get('content'))
            if out2:
                out = out2
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        return out

    def _post_full(self, body, timeout):
        req = urllib.request.Request(f'{self._endpoint()}/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return d['choices'][0], d.get('usage') or {}

    def _legacy_fallback_post(self, body, thought, max_new):
        fb = json.loads(json.dumps(body))
        fb.update(model=self.coach_model, temperature=0.0, top_p=1.0, top_k=1, max_tokens=int(max_new),
                  chat_template_kwargs=self._coach_chat_kwargs(False, preserve=True))
        last = fb['messages'][-1]['content'][-1]
        last['text'] = (last['text'] + '\n\nYOUR ANALYSIS SO FAR (unfinished):\n' + thought[-self._THOUGHT_TAIL_CHARS:]
                        + '\n\nNow reply in exactly the required format.')
        with self._use_coach():
            return self._post_full(fb, 60)

    def _converse(self, convo, system, images, text, prefill, max_new, budget=None):
        """A coach call inside the game's conversation (STATEFUL); the turn and reply are appended to it."""
        t0 = time.time()
        think_toks = COACH_THINK if budget is None else int(budget)
        user = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}}
                                            for im in images] + [{'type': 'text', 'text': text}]}
        body = {'model': self.coach_model, 'messages': [{'role': 'system', 'content': system}] + convo.messages + [user],
                'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
                'max_tokens': self._coach_first_max_tokens(think_toks, max_new, budget is not None),
                'skip_special_tokens': True,
                'chat_template_kwargs': self._coach_chat_kwargs(True, preserve=True)}
        _pp = float(os.environ.get('GGA_COACH_PRESENCE_PENALTY', '0') or 0)
        if _pp > 0:
            body['presence_penalty'] = _pp
        global CONVO_THINK_IN_CONTENT
        with self._use_coach():
            try:
                ch, usage = self._post_full(body, 150)
            except urllib.error.HTTPError as e:
                COACH_STATS['errors'] += 1
                if e.code in (400, 422) and not CONVO_THINK_IN_CONTENT and any('reasoning_content' in m for m in convo.messages):
                    # the server refused the separate reasoning field: carry the reasoning inside the content
                    CONVO_THINK_IN_CONTENT = True
                    COACH_STATS['think_in_content'] = 1
                    for m in convo.messages:
                        r = m.pop('reasoning_content', None)
                        if r:
                            m['content'] = '<think>\n' + r + '\n</think>\n\n' + m['content']
                    body['messages'] = [{'role': 'system', 'content': system}] + convo.messages + [user]
                    ch, usage = self._post_full(body, 150)
                else:
                    convo.tokens = 10 ** 9  # a too-long conversation must not fail every call: trim before the next
                    raise
            except Exception:
                COACH_STATS['errors'] += 1
                convo.tokens = 10 ** 9
                raise
            msg = ch.get('message') or {}
            out = self._strip_think(msg.get('content'))
            thought = self._extract_thought(msg)
            COACH_STATS['calls'] += 1
            COACH_STATS['think_chars'] += len(thought)
            COACH_STATS['prompt_tokens'] += int(usage.get('prompt_tokens') or 0)
            COACH_STATS['cached_tokens'] += int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
            size = int(usage.get('prompt_tokens') or 0) + int(usage.get('completion_tokens') or 0)
            if not out or ch.get('finish_reason') == 'length' or 'SCREEN' not in out.upper():
                COACH_STATS['fallbacks'] += 1
                if V34_COACH_CACHE_FB:
                    partial = {'role': 'assistant', 'content': out or '(thinking truncated)'}
                    if thought:
                        tail = thought[-self._THOUGHT_TAIL_CHARS:]
                        if CONVO_THINK_IN_CONTENT:
                            partial['content'] = '<think>\n' + tail + '\n</think>\n\n' + partial['content']
                        else:
                            partial['reasoning_content'] = tail
                    follow = {'role': 'user', 'content': 'Stop thinking and output ONLY the final formatted fields now '
                              '(SCREEN, SCORE, LEARNED, PLAN, MODE, ACT, CODE).'}
                    fb = {'model': self.coach_model,
                          'messages': [{'role': 'system', 'content': system}] + convo.messages + [user, partial, follow],
                          'temperature': 0.0, 'top_p': 1.0, 'top_k': 1, 'max_tokens': int(max_new),
                          'skip_special_tokens': True,
                          'chat_template_kwargs': self._coach_chat_kwargs(False, preserve=True)}
                    try:
                        ch2, usage2 = self._post_full(fb, 60)
                    except Exception:
                        ch2, usage2 = self._legacy_fallback_post(body, thought, max_new)
                else:
                    ch2, usage2 = self._legacy_fallback_post(body, thought, max_new)
                out2 = self._strip_think((ch2.get('message') or {}).get('content'))
                if out2:
                    out = out2
                size = max(size, int(usage2.get('prompt_tokens') or 0) + int(usage2.get('completion_tokens') or 0))
        COACH_STATS['seconds'] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            out = prefill + ' ' + out
        convo.add(user, out, thought, size)
        return out

    def warmup(self):
        # Pre-compile Actor ViT/prefill kernels for 1024px/640px and cropped 800px 16:10 / 16:9 shapes
        for w, h in ((1024, 640), (1024, 576), (800, 500), (800, 450)):
            img = Image.new('RGB', (w, h), (40, 44, 52))
            self.generate('Reply with one word.', [img], 'Say ok.', '', 4, 'line')


class BackendManager:
    """Waits for the VLM servers; relaunches Actor (once per crash, up to 2 times) if it dies mid-run."""

    def __init__(self):
        self.flash = FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME, COACH_URL, COACH_MODEL_NAME)
        self.backend, self.state, self.errors, self.relaunches = None, 'starting', 0, 0
        self._last_poll = 0.0
        self._coach_ok = self.flash.coach_url == self.flash.url
        self._coach_poll = 0.0
        self.timing = FlashNextBackend.timing

    def coach_ready(self):
        if self.flash.coach_url == self.flash.url:
            return self.ready()
        if self._coach_ok:
            return True
        now = time.time()
        if now - self._coach_poll < 3.0:
            return False
        self._coach_poll = now
        if _coach_healthy(1.5):
            self._coach_ok = True
            return True
        return False

    def _relaunch(self, why):
        print(f'SGLang problem: {why}')
        show_log_tail()
        if self.relaunches >= 2 or FLASH_ARGS is None:
            return
        self.relaunches += 1
        with contextlib.suppress(Exception):
            if FLASH_PROC is not None and FLASH_PROC.poll() is None:
                os.killpg(FLASH_PROC.pid, signal.SIGKILL)
                FLASH_PROC.wait(timeout=60)
        time.sleep(5)   # let the driver release GPU memory
        launch_flash()
        self.backend, self.state = None, 'starting'

    def ready(self):
        if self.state == 'ready':
            return True
        now = time.time()
        if now - self._last_poll < 3.0:
            return False
        self._last_poll = now
        if _flash_healthy(1.5):
            try:
                self.flash.warmup()
                self.backend, self.state, self.errors = self.flash, 'ready', 0
                print(f'Flash-Next ready at notebook {now - NOTEBOOK_START_TIME:.0f}s')
                return True
            except Exception as e:
                print('Flash-Next warm-up failed:', repr(e)[:200])
        if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
            self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
        return False

    def wait_until(self, deadline_s, poll=2.0):
        while time.time() - NOTEBOOK_START_TIME < deadline_s:
            if self.ready():
                return True
            if FLASH_PROC is not None and FLASH_PROC.poll() is not None and self.relaunches >= 2:
                raise RuntimeError('SGLang keeps exiting; see /kaggle/working/serve.log')
            time.sleep(poll)
        return self.ready()

    def generate(self, *args, **kwargs):
        try:
            out = self.flash.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not _flash_healthy(2.0):
                self.state, self.backend = 'starting', None
                if FLASH_PROC is not None and FLASH_PROC.poll() is not None:
                    self._relaunch(f'server exited with code {FLASH_PROC.returncode}')
            raise


if 'MANAGER' not in globals():
    MANAGER = BackendManager()




# From GGA: QwenFN agent by nihilisticneuralnet (Version 4): https://www.kaggle.com/code/nihilisticneuralnet/gga-qwenfn-agent?scriptVersionId=373376666
# ======================================================================================================
# Generalist Gaming Agent — planner/actor harness around Qwen3.8-Flash-Next
#
# Problem notes
#  - Metric: per game, progress mapped to [0,1] between "do nothing" (0) and a human baseline (1), capped;
#    mean over 16 hidden games decides the rank. Rewards: never idling, escaping menus/game-over fast,
#    understanding unseen rules, and sustained input. Being stuck = 0.
#  - Real-time: 20 fps, decision point every 200 ms, the game never waits. A VLM answers in ~1 s, so
#    one-key-per-reply play wastes ~80% of game time. The `sequence` tool runs a timed input program
#    while the model thinks -> every reply is a 1-2 s program.
#  - Only pixels + a brief reach the agent for 28/32 games; score is read from the screen by the model.
#
# Design (chosen over: RL/decision model — no training signal for unseen games; one big JSON call per
#   step — too many tokens/slow; free chain-of-thought each step — 5-10 s latency kills real-time play)
#  0. MODEL: Qwen3.8-Flash-Next (125B MoE, 6B active, MTP drafting) on SGLang — the same serving stack as the
#     ARC-AGI-3 milestone-2 winner — behind MANAGER (local OpenAI-compatible API, greedy, thinking off).
#  1. ACTOR (every step, ~0.3 s): screenshot + brief + planner notes + input/effect log -> ONE line of a
#     compact command language (~15-25 tokens instead of ~50 JSON tokens), compiled to a `sequence`.
#  2. PLANNER (game start, every 20 s, on stagnation or scene change, ~2 s): 3 screenshots across the
#     last ~8 s + log -> SCREEN/SCORE/LEARNED/PLAN notes (persistent world model, as in the ARC-3
#     winners' harness) + an immediate action.
#  3. GUARDS: frame-diff feedback for every input, a soft no-op memory (screen hash + input that changed
#     nothing, adapted from the ARC-3 noop_repeat_guard), loop detection, refusal tracking with a
#     fallback to single-tool actions, and a deterministic scripted "unstick" cycle for frozen screens.
#  4. PERCEPTION (from GUI-grounding work): faint 0-999 axis grid on every screenshot (axis-grid scaffold).
#  4b. REFLECTION (Gemini-Plays-Pokemon critic, GameVerse failure reflection): the planner reviews the
#     input/effect log like a replay and records causes of lost lives / stalls in LEARNED.
#  4c. SPEED: 6B-active MoE + MTP speculative decoding, newline stop for the actor, no chat history
#     (constant prompt length), server warm-up before the first game.
#  5. DETERMINISM: greedy decoding, one request at a time, replies padded to fixed wall-time slots
#     (ACT_SECONDS / PLAN_SECONDS), all triggers depend on game time and pixels only, no threads.
# ======================================================================================================
import contextlib, dataclasses, io, re, time, hashlib
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gga.protocol import Action

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}

# ---- closed-loop controllers written by the coach (after AutoPILOT, Zhao et al. 2026) -----------------
# The actor answers every ~0.5 s, far too slow for shooters, dodging, steering or paddle games. The coach may
# write a small Python function `control(s)` that runs on every observation (every 0.2 s grid point) between
# model replies and plays from the pixels: find objects by colour or motion, aim, steer, dodge. It hands back
# to the actor on a frozen screen, a scene change (menu / game over), a refused input, an error, a slow call,
# 'DONE', or when the coach has not renewed it for CTL_MAX_S.
import ast as _ast
import builtins as _builtins
import collections as _collections
import math as _math
import random as _random
import re as _re
import sys as _sys
import time as _time

import numpy as _np
from PIL import Image as _Image

CTL_SIDE = 256          # long side (px) of the controller's view of the game area; coordinates are on the 0-999 grid
CTL_CELL = 4            # blobs: pixels within one 4 px cell of each other belong to one blob
CTL_TOL = 30            # default colour tolerance (largest |difference| over R, G, B)
CTL_MAX_S = 75.0        # a controller runs at most this long (game time) without the coach renewing it
CTL_MAX_ERR = 3         # consecutive failing calls before the controller is dropped
CTL_SLOW_S = 0.12       # a call taking longer than this is a failure
CTL_MAX_LINES = 20000   # lines of controller code one call may execute
CTL_RESEND_S = 1.0      # an unchanged command is re-sent after this long (open-ended holds last 1.6 s)
CTL_SRC_MAX = 3000      # longest controller source accepted (characters, without comment lines)
CTL_STILL = 8           # calls (0.2 s each) without a changed pixel in the game area before handing back
CTL_STILL_PX = 4        # fewer changed pixels (|diff| > CTL_TOL) than this between two calls = no change
CTL_STAG_CALLS = 25     # consecutive calls (~5 s) with unchanged command and near-zero screen delta before handing back
CTL_STAG_EPS = 0.002    # mean |diff| threshold below which a repeated unchanged command counts as stagnant
CTL_IDLE_WAIT = 15      # consecutive wait-only calls (~3 s) with no active input before handing back
CTL_TRACE = 50          # recent calls summarised for the coach (what each query found, what was sent)
CTL_STATIC_S = 5.0      # pixels unchanged this long are static (HUD text, labels, walls): blob.static
CTL_TRACK_R = 120       # largest move (0-999 grid) of one object between two observations that is still tracked
CTL_ME_N = 10           # unambiguous observations of an object before it can be called the player
CTL_ME_EV = 3           # ... over which the movement keys changed at least this many times
CTL_ME_R = 0.75         # correlation of its motion (relative to the scene) with the movement keys
CTL_SHIFT_MIN = 0.12    # phase-correlation peak below which the scene's shift is unknown (no evidence then)

_SAFE_BUILTINS = {k: getattr(_builtins, k) for k in (
    'abs', 'min', 'max', 'len', 'range', 'sorted', 'enumerate', 'zip', 'int', 'float', 'round', 'sum', 'any', 'all',
    'list', 'dict', 'tuple', 'set', 'bool', 'str', 'isinstance', 'reversed', 'map', 'filter', 'divmod', 'pow',
    'hasattr', 'callable', 'next', 'iter', 'ord', 'chr', 'repr', 'format', 'frozenset', 'slice', 'hex', 'bin',
    'Exception', 'ValueError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'TypeError')}
_SAFE_BUILTINS['print'] = lambda *a, **k: None
_BAD_NAMES = {'eval', 'exec', 'compile', 'open', 'input', 'globals', 'locals', 'vars', 'getattr', 'setattr',
              'delattr', 'breakpoint', 'exit', 'quit', 'help', 'memoryview', 'type', 'object', 'super', 'dir'}
_BAD_NODES = (_ast.Import, _ast.ImportFrom, _ast.AsyncFunctionDef, _ast.Await, _ast.Yield,
              _ast.YieldFrom, _ast.Global, _ast.Nonlocal, _ast.ClassDef, _ast.With, _ast.AsyncWith, _ast.AsyncFor)
_MATH_NAMES = {k: getattr(_math, k) for k in dir(_math) if not k.startswith('_')}
_IMPORT_OK = _re.compile(r'^\s*(import\s+(math|random)(\s+as\s+\w+)?|from\s+(math|random)\s+import\s+[\w\s,*]+)\s*$')
_FIELD = _re.compile(r'^\s*\**\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|OBJECTS|CODE)\s*\**\s*:', _re.I)
_CTL_FILE = '<controller>'


def _make_point(x, y, w=1, h=1):
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


class Blob:
    """A connected patch of pixels; x, y = centre, w, h = size, x0..y1 = box, all on the 0-999 grid; n = pixels."""
    __slots__ = ('x', 'y', 'w', 'h', 'n', 'x0', 'y0', 'x1', 'y1', 'r', 'g', 'b', 'static', 'score', '_vel', 'name')

    def __init__(self, x, y, w, h, n, x0, y0, x1, y1, r=0, g=0, b=0, static=False):
        self.x, self.y, self.w, self.h, self.n = x, y, w, h, n
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.r, self.g, self.b = r, g, b                # mean colour
        self.static = static                            # unchanged for CTL_STATIC_S (HUD, text, walls)
        self.score = 1.0
        self._vel = (0.0, 0.0)
        self.name = ''

    @property
    def rgb(self):
        return (self.r, self.g, self.b)

    def __repr__(self):
        return f'({self.x},{self.y} {self.w}x{self.h}{" static" if self.static else ""})'

    # controllers written for (x, y) tuples work too: p[0], p[1] (p[2], p[3] = w, h), x, y = p, p['x']
    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in Blob.__slots__ and k != 'rgb':
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


def ctl_view(frame, fbox=None):
    """Keep the most distinct RGB pixel per block, with bounded scratch temporaries."""
    im = frame.crop(fbox) if fbox else frame
    pixels = _np.asarray(im.convert('RGB'))
    h, w, _ = pixels.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return pixels.astype(_np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    pixels = pixels[:H2, :W2]
    sample = pixels[::2 * k, ::2 * k].reshape(-1, 3).astype(_np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, counts = _np.unique(code, return_counts=True)
    bg = sample[code == vals[counts.argmax()]].mean(0).astype(_np.int16)
    distance = _np.empty((H2, W2), dtype=_np.int16)
    scratch = _np.empty_like(distance)
    _np.subtract(pixels[..., 0], bg[0], dtype=_np.int16, out=distance)
    _np.abs(distance, out=distance)
    for channel in (1, 2):
        _np.subtract(pixels[..., channel], bg[channel], dtype=_np.int16, out=scratch)
        _np.abs(scratch, out=scratch)
        _np.maximum(distance, scratch, out=distance)
    blocks = distance.reshape(H2 // k, k, W2 // k, k).transpose(0, 2, 1, 3).reshape(H2 // k, W2 // k, k * k)
    by, bx = _np.divmod(blocks.argmax(-1), k)
    yy = _np.arange(H2 // k)[:, None] * k + by
    xx = _np.arange(W2 // k)[None, :] * k + bx
    return pixels[yy, xx].astype(_np.int16)


def ctl_blobs(mask, limit=40, min_n=1, img=None, static=None):
    """Blobs of a boolean (h, w) mask, largest first (8-connected 4 px cells, so fragments within a cell join);
    with img (h, w, 3) each blob also gets its mean colour; with static (h, w) bool, blob.static = at least 90% of
    its pixels are static."""
    h, w = mask.shape
    C = CTL_CELL
    H2, W2 = -(-h // C) * C, -(-w // C) * C
    m = _np.zeros((H2, W2), bool)
    m[:h, :w] = mask
    cm = m.reshape(H2 // C, C, W2 // C, C).any(axis=(1, 3))
    ys, xs = _np.nonzero(cm)
    if len(ys) == 0:
        return []
    on = set(zip(ys.tolist(), xs.tolist()))
    lab = _np.zeros(cm.shape, _np.int32)
    n = 0
    for cell in list(on):
        if cell not in on:
            continue
        n += 1
        on.discard(cell)
        stack = [cell]
        while stack:
            cy, cx = stack.pop()
            lab[cy, cx] = n
            for nb in ((cy - 1, cx - 1), (cy - 1, cx), (cy - 1, cx + 1), (cy, cx - 1), (cy, cx + 1),
                       (cy + 1, cx - 1), (cy + 1, cx), (cy + 1, cx + 1)):
                if nb in on:
                    on.discard(nb)
                    stack.append(nb)
    plab = _np.repeat(_np.repeat(lab, C, 0), C, 1)[:h, :w]
    plab = _np.where(mask, plab, 0).ravel()
    cnt = _np.bincount(plab, minlength=n + 1)
    order = [int(i) for i in _np.argsort(-cnt[1:], kind='stable') + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    X = _np.tile(_np.arange(w), h)
    Y = _np.repeat(_np.arange(h), w)
    sx = _np.bincount(plab, weights=X, minlength=n + 1)
    sy = _np.bincount(plab, weights=Y, minlength=n + 1)
    sel = plab > 0
    lb, xb, yb = plab[sel], X[sel], Y[sel]
    x0 = _np.full(n + 1, w)
    y0 = _np.full(n + 1, h)
    x1 = _np.zeros(n + 1, int)
    y1 = _np.zeros(n + 1, int)
    _np.minimum.at(x0, lb, xb)
    _np.minimum.at(y0, lb, yb)
    _np.maximum.at(x1, lb, xb)
    _np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img.reshape(-1, 3)[sel]
        col = [_np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (_np.bincount(lb, weights=static.ravel()[sel].astype(_np.float64), minlength=n + 1)
           if static is not None and static.shape == (h, w) else None)
    gx, gy = 1000.0 / w, 1000.0 / h
    out = []
    for i in order:
        c = cnt[i]
        rgb = (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c)) if col is not None else (0, 0, 0)
        out.append(Blob(int((sx[i] / c + 0.5) * gx), int((sy[i] / c + 0.5) * gy),
                        max(1, int((x1[i] - x0[i] + 1) * gx)), max(1, int((y1[i] - y0[i] + 1) * gy)), int(c),
                        int(x0[i] * gx), int(y0[i] * gy), int((x1[i] + 1) * gx) - 1, int((y1[i] + 1) * gy) - 1,
                        *rgb, static=bool(stc is not None and stc[i] >= 0.9 * c)))
    return out


def ctl_still(cur, prev):
    """True when (almost) no pixel of the game area changed between two controller views."""
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int((_np.abs(cur - prev).max(-1) > CTL_TOL).sum()) < CTL_STILL_PX


_DIRS = {'a': (-1, 0), 'arrowleft': (-1, 0), 'left': (-1, 0), 'd': (1, 0), 'arrowright': (1, 0), 'right': (1, 0),
         'w': (0, -1), 'arrowup': (0, -1), 'up': (0, -1), 's': (0, 1), 'arrowdown': (0, 1), 'down': (0, 1)}


def ctl_keys_dir(cmd):
    """Unit direction (x, y on the 0-999 grid, y down) of the movement keys in a command line, or None:
    'hold d+w+Mouse 500 500' -> (0.71, -0.71); opposite keys cancel; no movement keys -> None."""
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in _re.split(r'[\s;+,]+', str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = _math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a, b, tol=48):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _gray(v):
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


_WIN = {}


def ctl_scene_shift(prev, cur, static=None):
    """(dx, dy, strength): how far (px) the scene as a whole moved from prev to cur, i.e. the camera scrolling.
    Candidate shifts are the top peaks of a phase correlation (static pixels, the HUD, left out); the one kept is
    the shift that explains most of the change between the two views, and only if it explains most of it and a
    sizeable part of the view (a few sprites moving together do not make a scroll).
    (0, 0, 1.0) = the scene did not scroll; strength 0 = unknown (a flash, a fade, a new screen)."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = _np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    c0 = int(((_np.abs(cur - prev).max(-1) > CTL_TOL) & live).sum())
    if c0 < max(20, 0.03 * area):                  # little changed: sprites moved, the scene did not scroll
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0       # a large unexplained change = unknown
    a, b = _gray(prev).astype(_np.float32), _gray(cur).astype(_np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = _np.outer(_np.hanning(h), _np.hanning(w)).astype(_np.float32)
    F = _np.fft.rfft2((a - a.mean()) * win)
    G = _np.fft.rfft2((b - b.mean()) * win)
    R = G * _np.conj(F)
    R /= _np.abs(R) + 1e-9
    r = _np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0                                 # no shift is the default, not a candidate
    best = None
    for i in _np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy, dx = (dy - h if dy > h // 2 else dy), (dx - w if dx > w // 2 else dx)
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int(((_np.abs(c - prev[ys0, xs0]).max(-1) > CTL_TOL) & m).sum())
        cz = int(((_np.abs(c - prev[ys, xs]).max(-1) > CTL_TOL) & m).sum())
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]


def _key_events(h):
    """How many times the held keys changed over a track's history."""
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h):
    """How many key changes the track answered by moving along the new keys (in that observation or the next):
    a correlation can rest on one lucky sample, this counts separate answers."""
    h = list(h)
    n = 0
    for i in range(1, len(h)):
        ux, uy = h[i][0], h[i][1]
        if (ux, uy) == (h[i - 1][0], h[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        # a move along the new keys: at least 3 units their way, and more their way than across them (terrain
        # whose outline shifts as it scrolls in can wobble the keys' way by chance while it mostly moves across)
        if any(h[j][2] * ux + h[j][3] * uy >= max(3.0, abs(h[j][2] * uy - h[j][3] * ux))
               for j in (i, i + 1) if j < len(h) and (h[j][0], h[j][1]) == (ux, uy)):
            n += 1
    return n


def _sprite(b):
    """Shaped like a sprite: bars and lines are not, nor are chunks of ground or sky."""
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h):
    """Most of a track's own moves were made by distant objects too: it is part of the world."""
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


class CtlTracker:
    """Follows the objects of the game area from observation to observation (whoever plays, actor or controller)
    and finds the player: the object whose motion follows the movement keys, i.e. changes when they change (it
    stops, turns, starts with them). Motion is measured relative to the scene, whose own shift (the camera
    scrolling) is found by phase correlation, so scrolling ground does not count as moving; objects that drift, fly
    in formation or fall like rain move the same whatever the keys do and are not taken for the player. The keys
    must have changed CTL_ME_EV times while the object was followed (chance agreement over fewer changes is
    common), else me() is None. When the scene scrolls against the keys the camera follows the player, who then
    keeps its place on screen like the HUD and parallax layers do: me() is None and describe() says so.
    Pixels unchanged for CTL_STATIC_S are static (HUD text, labels, walls).
    Objects = blobs of each colour (8 levels per channel) that is neither the background nor a large area."""

    def __init__(self):
        self.prior = None                          # (rgb, pixels) of the last player, kept across scene changes
        self.reset()

    def reset(self):
        self.view = self.prev = None
        self.changed_t = None
        self.tracks = []
        self.t = 0.0
        self.moves = 0                             # observations with movement keys held since the reset
        self.u_prev = (0.0, 0.0)
        self.shift = (0.0, 0.0, 0.0)               # scene shift of the last observation (grid units) and strength
        self.ghist = _collections.deque(maxlen=40)  # (keys, -scene shift) samples: does the camera follow?
        self.follow = False
        self.follow_known = False                  # enough key changes seen to tell whether the camera follows
        self.me_ref = None                         # the player's track, kept while it lives
        self._me = (None, None)                    # (t, me_track() result) cache

    def static_mask(self):
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(self, view, t, cmd=None, scene_change=False):
        """view: ctl_view() of this observation; cmd: the command line whose inputs were held during the interval
        that just ended (None when none or expired); scene_change: drop the tracks (the prior colour stays)."""
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = _np.full(view.shape[:2], self.t, _np.float32)
        elif self.prev is not None:
            self.changed_t[_np.abs(view - self.prev).max(-1) > CTL_TOL] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        self.last_cmd, self.last_scene = cmd, bool(scene_change)   # (for recordings)
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += u != (0.0, 0.0)
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            dx, dy, pk = ctl_scene_shift(self.prev, view, static)
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                # (hysteresis: once the camera is seen to follow, a few quiet observations do not undo it)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(self._objects(view), u)
        self.u_prev = u

    def _objects(self, view):
        h, w, _ = view.shape
        q = (view >> 5).astype(_np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = _np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = _np.argsort(-counts, kind='stable')
        out, static = [], self.static_mask()
        for c in order[:24]:
            nc = counts[c]
            if nc < 3:
                break
            if nc > 0.2 * total:                   # the background, floors, sky: not one object
                continue
            out.extend(b for b in ctl_blobs(code == c, limit=12, min_n=2, img=view, static=static)
                       if b.n <= 0.04 * total and b.w <= 300 and b.h <= 300)
            if len(out) >= 80:
                break
        return out

    def _match(self, objs, u):
        t, cand = self.t, {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                r = b.n / max(1, tr['n'])
                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr['rgb']):
                    d = _math.hypot(b.x - tr['x'], b.y - tr['y'])
                    if known_shift:                # or it moved with the scene
                        d = min(d, _math.hypot(b.x - tr['x'] - gx, b.y - tr['y'] - gy))
                    if d <= CTL_TRACK_R:
                        cand.setdefault(i, []).append((d, j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for d, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            # a look-alike nearly as close (textures, formations): the match may be wrong, so it is no evidence
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))
        # this observation's raw moves: a move that objects far away made too is the world's (a scroll too faint
        # to measure, e.g. a dark scene, or a formation), not one object's own
        mv = [(b.x, b.y, b.x - tr['x'], b.y - tr['y'], max(b.w, b.h)) for tr, b, amb in matched if not b.static]
        mv = _np.array(mv, _np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr['x'], b.y - tr['y']
                rx, ry = dx - gx, dy - gy          # its own move, the scene's taken out
                shared = False
                m = _math.hypot(dx, dy)
                if m >= 4 and len(mv) > 2:
                    far = _np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > _np.maximum(120.0, 0.75 * (mv[:, 4] + max(b.w, b.h)))
                    same = _np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr['hist'].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr['mt'] = t                   # last time it moved along the keys
            update_motion(tr, b, t, amb)
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t)
        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append({'x': b.x, 'y': b.y, 'n': b.n, 'rgb': b.rgb, 'blob': b, 'seen': t, 'known': known,
                                'hist': _collections.deque(maxlen=24), 'mt': -1e9})
        self.tracks = [tr for tr in self.tracks if t - tr['seen'] <= 1.0][-150:]

    @staticmethod
    def _fit(h):
        """(correlation, gain) of a track's moves with the held keys over its history, best of lag 0 and lag 1
        (the keys of this interval or of the one before); keys that never changed give (0, 0)."""
        n = len(h)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in h) / n
            muy = sum(s[k + 1] for s in h) / n
            mdx = sum(s[2] for s in h) / n
            mdy = sum(s[3] for s in h) / n
            cov = vu = vd = 0.0
            for s in h:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / _math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self):
        """The player's track (its 'blob' is in this observation), or None."""
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            # (while the scene scrolls and it is not yet clear whether the camera follows the player, wait)
            # when the camera follows the player, everything fixed on screen (HUD, sky, parallax layers, the
            # player) moves against the scene alike, so the player cannot be told apart by its motion: None
            cands = []
            for tr in self.tracks:
                h, kn, b = tr['hist'], tr['known'], tr['blob']
                tr['r'] = 0.0
                if (tr['seen'] != self.t or b.static or len(h) < (4 if kn else CTL_ME_N)
                        or _key_events(h) < (1 if kn else CTL_ME_EV) or _responses(h) < (1 if kn else 2)
                        or not _sprite(b) or _worldly(h)):
                    continue
                r, gain = self._fit(h)
                tr['r'] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr['r'])
                # fragments of one sprite move together: the largest qualifying one close by stands for it
                near = [tr for tr in cands if _math.hypot(tr['x'] - best['x'], tr['y'] - best['y']) < 60]
                best = max(near, key=lambda tr: tr['n'])
                self.prior = (best['rgb'], best['n'])
            else:
                # the player found before keeps the role while its track lives (missed matches up to 0.6 s: a
                # sprite flickers or touches its own shots) and its moves do not go against the keys, also when
                # no movement keys are held for a while; its blob is then where it was last seen
                last = self.me_ref
                if (last is not None and self.t - last['seen'] <= 0.6 and not last['blob'].static
                        and _sprite(last['blob']) and not _worldly(last['hist'])
                        and any(tr is last for tr in self.tracks)):
                    h = last['hist']
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self):
        """The player's blob in this observation, or None."""
        tr = self.me_track()
        return tr['blob'] if tr is not None else None

    def describe(self):
        """One line for the coach about the player."""
        tr = self.me_track()
        if tr is not None:
            b = tr['blob']
            return (f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
                    f'rgb({b.r},{b.g},{b.b}) = s.me()')
        if self.moves < 8:
            return '  player: not identified yet (s.me() is None until movement keys have moved it)'
        if self.follow:
            return ('  player: the scene scrolls against your movement keys, so the camera follows the player, who '
                    'keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)')
        return '  player: no object followed the movement keys (s.me() is None; find it by colour)'


def ctl_palette(cur, prev=None, k=9, tracker=None):
    """Text for the coach: the main colours of the game area with their largest blobs (static ones marked), what
    moved, and (with a tracker) which object is the player."""
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(_np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = _np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines, shown, bg = [], 0, None
    for c in _np.argsort(-counts, kind='stable'):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f'  background ({r},{g},{b}) {share:.0%}')
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue                                  # too close to the background to find by colour
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f' (+{len(bl) - 6} more)' if len(bl) > 6 else ''
        lines.append(f'  ({r},{g},{b}) {100 * share:.1f}%: ' + ' '.join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mv = ctl_blobs(_np.abs(cur - prev).max(-1) > CTL_TOL, limit=6, min_n=2)
        lines.append('  moving now: ' + (' '.join(map(repr, mv)) if mv else 'nothing'))
    if tracker is not None:
        lines.append(tracker.describe())
    return '\n'.join(lines)


def ctl_motion_mask(current, previous, tolerance):
    moving = _np.abs(current[..., 0] - previous[..., 0]) > tolerance
    for band in (1, 2):
        moving |= _np.abs(current[..., band] - previous[..., band]) > tolerance
    return moving


class CtlState:
    """What a controller call gets as `s`."""

    def __init__(self, cur, prev, mem, t, n, last, tracker=None):
        self._cur, self._prev, self._cache = cur, prev, {}
        self.mem, self.t, self.n, self.last = mem, t, n, last
        self.W = self.H = 1000
        self.seen = {}                                # query -> blobs it found in this call (trace)
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._looks = getattr(tracker, 'looks', None) if tracker is not None else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)   # camera moved

    def find(self, rgb, tol=CTL_TOL, min_n=1):
        key = ('f', tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n))
        if key not in self._cache:
            d = _np.abs(self._cur - _np.array(key[1], dtype=_np.int16)).max(-1)
            self._cache[key] = ctl_blobs(d <= tol, min_n=min_n, img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('find', key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol=CTL_TOL, min_n=1):
        key = ('m', int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = ctl_blobs(ctl_motion_mask(self._cur, self._prev, tol), min_n=min_n,
                                             img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[('moving', key[1])] = self._cache[key]
        return list(self._cache[key])

    def me(self):
        """The player: the object that has been moving along the held movement keys, or None."""
        if 'me' not in self._cache:
            self._cache['me'] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache['me']
            self.seen[('me',)] = [b] if b is not None else []
        return self._cache['me']

    @staticmethod
    def _xy(a):
        if isinstance(a, (list, tuple)) and a and isinstance(a[0], Blob):
            a = a[0]
        if isinstance(a, (list, tuple)) and not a:
            raise ValueError('expected Blob or (x, y), got empty sequence')
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, *args):
        """Euclidean distance accepting Blobs, (x, y) pairs, or flat scalar coordinates."""
        if len(args) == 2:
            p1, p2 = self._xy(args[0]), self._xy(args[1])
        elif len(args) == 3:
            if isinstance(args[0], (Blob, tuple, list)):
                p1, p2 = self._xy(args[0]), (float(args[1]), float(args[2]))
            else:
                p1, p2 = (float(args[0]), float(args[1])), self._xy(args[2])
        elif len(args) == 4:
            p1, p2 = (float(args[0]), float(args[1])), (float(args[2]), float(args[3]))
        else:
            raise TypeError(f'dist() takes 2 to 4 coordinate arguments but {len(args)} were given')
        return _math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def nearest(self, blobs, x, y=None):
        p = self._xy(x) if y is None else (float(x), float(y))
        blobs = [b for b in (blobs or []) if isinstance(b, Blob)]
        return min(blobs, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if blobs else None

    def _look_blobs(self, name, every):
        key_name = str(name).strip().lower().replace(' ', '_')
        if self._looks is None or key_name not in self._looks.items:
            if self._looks is not None and len(self.seen) < 12:
                self.seen[('see', key_name)] = []
            raise KeyError(f"no object named '{name}': give its box in the OBJECTS line")
        raw = self._looks.get(key_name, every=every)
        lk = self._looks.items[key_name]
        r, g, b = lk.rgb
        blobs = []
        for gx, gy, gw, gh, sc, (vx, vy) in raw:
            bl = Blob(gx, gy, gw, gh, max(1, gw * gh),
                      max(0, gx - gw // 2), max(0, gy - gh // 2),
                      min(999, gx + gw // 2), min(999, gy + gh // 2),
                      r=r, g=g, b=b, static=False)
            bl.score = sc
            bl._vel = (vx, vy)
            bl.name = key_name
            blobs.append(bl)
        if len(self.seen) < 12:
            self.seen[('all' if every else 'see', key_name)] = blobs
        return blobs

    def see(self, name):
        """Return the best match (Blob) for a named object from OBJECTS:, or None."""
        found = self._look_blobs(name, False)
        return found[0] if found else None

    def all(self, name):
        """Return all matches (list[Blob]) for a named object from OBJECTS:, best first."""
        return self._look_blobs(name, True)

    def lead(self, blob, seconds=0.2):
        return lead(self, blob, seconds)

    @property
    def img(self):
        return self._cur

    def pixel(self, x, y):
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])


class _Budget(Exception):
    pass


def _limited(fn, args, max_lines=CTL_MAX_LINES):
    """Run fn(*args), counting only lines of controller code; too many raises _Budget inside it."""
    left = [max_lines]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != _CTL_FILE:
            return None                               # helpers (s.find ...) run untraced
        if event == 'line':
            left[0] -= 1
            if left[0] < 0:
                raise _Budget('too many steps (a loop that does not end?)')
        return tracer
    old = _sys.gettrace()
    _sys.settrace(tracer)
    try:
        return fn(*args)
    finally:
        _sys.settrace(old)


def ctl_source(text):
    """The controller code in a coach reply (the part after 'CODE:'), without fences or trailing prose."""
    t = text.strip()
    in_fence = '```' in t
    if in_fence:
        parts = t.split('```')
        if len(parts) >= 2:
            t = next((p for p in parts[1::2] if 'def control' in p),
                     parts[0] if 'def control' in parts[0] else parts[1])
            if _re.match(r'^(python|py)\b', t.lstrip(), _re.I):
                t = _re.sub(r'^\s*(?:python|py)\b', '', t, count=1, flags=_re.I)
    lines = [l.rstrip() for l in t.splitlines()]
    ctrl_idx = next((i for i, l in enumerate(lines) if l.lstrip().startswith('def control')), None)
    if ctrl_idx is None:
        return ''
    if in_fence:
        start = next((i for i, l in enumerate(lines[:ctrl_idx + 1]) if l.strip()), ctrl_idx)
    else:
        start = ctrl_idx
        while start > 0 and (not lines[start - 1].strip()
                             or _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|\s+|#)', lines[start - 1])):
            if not _re.match(r'^([A-Za-z_][A-Za-z0-9_]*\s*=|def\s+\w+|#)', lines[start - 1]):
                if start < 2 or not lines[start - 1].startswith((' ', '\t')):
                    break
            start -= 1
    end = next((i for i in range(ctrl_idx + 1, len(lines)) if _FIELD.match(lines[i])), len(lines))
    body = lines[start:end]
    lead = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    body = [l[lead:] for l in body]
    # math and random are preloaded in _CTL_GLOBALS; strip benign imports so controllers don't trip Import checks
    body = [
        ((l[:len(l) - len(l.lstrip())] + 'pass') if l[:len(l) - len(l.lstrip())] else '')
        if _re.match(r'^\s*import\s+(?:math|random)(?:\s*,\s*(?:math|random))*\s*$', l) else l
        for l in body
    ]
    while body and not body[-1].strip():
        body.pop()
    for cut in range(min(12, len(body))):             # drop prose written after the code until it parses
        src = '\n'.join(body[:len(body) - cut]).rstrip()
        try:
            _ast.parse(src)
            return src
        except SyntaxError:
            continue
    return '\n'.join(body)


def ctl_compile(src):
    """(control function, '') or (None, reason). Static checks, then exec with a small set of builtins."""
    if not src or 'def control' not in src:
        return None, 'no def control(s)'
    cleaned = []
    for l in src.splitlines():
        if l.lstrip().startswith('#'):
            continue
        if _IMPORT_OK.match(l):
            indent = l[:len(l) - len(l.lstrip())]
            cleaned.append(f'{indent}pass' if indent else '')
        else:
            cleaned.append(l)
    src = '\n'.join(cleaned)
    if len(src) > CTL_SRC_MAX:                         # (comment lines do not count: they are dropped)
        return None, f'too long ({len(src)} characters)'
    try:
        tree = _ast.parse(src)
    except SyntaxError as e:
        return None, f'syntax error line {e.lineno}: {e.msg}'
    for node in _ast.walk(tree):
        if isinstance(node, _BAD_NODES):
            return None, f'{type(node).__name__} is not allowed'
        if isinstance(node, _ast.Attribute) and node.attr.startswith('_'):
            return None, f'attribute {node.attr} is not allowed'
        if isinstance(node, _ast.Name) and (node.id in _BAD_NAMES or node.id.startswith('__')):
            return None, f'{node.id} is not allowed'
    g = dict(_MATH_NAMES)
    g.update({'__builtins__': _SAFE_BUILTINS, 'math': _math, 'random': _random, 'Point': _make_point, 'Blob': Blob})
    try:
        _limited(exec, (compile(tree, _CTL_FILE, 'exec'), g), 5000)
    except BaseException as e:
        return None, f'{type(e).__name__}: {str(e)[:80]}'
    fn = g.get('control')
    if not callable(fn):
        return None, 'no def control(s)'
    return fn, ''



def update_motion(track, blob, t, ambiguous):
    """Measure screen velocity only across two consistent, short matches."""
    dt = t - track['seen']
    last = track.pop('sample_velocity', None)
    track.pop('velocity', None)
    if ambiguous or dt < 0.08 or dt > 0.85:
        return
    v = ((blob.x - track['x']) / dt, (blob.y - track['y']) / dt)
    track['sample_velocity'] = v
    if last and _math.dist(v, last) <= max(24, 0.55 * _math.hypot(*v)):
        track['velocity'] = tuple((2 * x + y) / 3 for x, y in zip(v, last))


def lead(state, blob, seconds=0.2):
    """Aim at predicted future position for moving targets as a Blob/Point (supports .x/.y and unpacking)."""
    if isinstance(blob, (list, tuple)) and blob and isinstance(blob[0], Blob):
        blob = blob[0]
    point = state._xy(blob)
    dt = min(0.45, max(0.0, float(seconds)))
    if isinstance(blob, Blob) and getattr(blob, '_vel', None):
        vx, vy = blob._vel
        if vx != 0.0 or vy != 0.0:
            px = int(_clamp(round(point[0] + _clamp(dt * vx, -100, 100)), 0, 999))
            py = int(_clamp(round(point[1] + _clamp(dt * vy, -100, 100)), 0, 999))
            return _make_point(px, py)
    tracker = state._tracker
    if not tracker or not isinstance(blob, Blob):
        return _make_point(point[0], point[1])
    matches = [tr for tr in tracker.tracks
               if tr['seen'] == tracker.t and _near_rgb(tr['rgb'], blob.rgb)
               and abs(tr['x'] - blob.x) + abs(tr['y'] - blob.y) <= 14]
    if len(matches) != 1 or not matches[0].get('velocity'):
        return _make_point(point[0], point[1])
    px, py = (int(_clamp(round(q + _clamp(dt * v, -100, 100)), 0, 999))
              for q, v in zip(point, matches[0]['velocity']))
    return _make_point(px, py)


def ctl_trial(fn, src, samples, tracker):
    """Dry-run compiled controller on recent pixel frames before live activation."""
    if not samples:
        return ''
    shadow = Controller(fn, src, samples[0][0])
    prev = None
    error = ''
    for t, view in samples:
        text, error = shadow.call(view, prev, t, tracker)
        if text and not text.upper().startswith('DONE') and not parse_program(text):
            error = 'unreadable command ' + text[:60]
        if error:
            shadow = Controller(fn, src, t)
        elif text:
            shadow.last = text
        prev = view
    return error

class Controller:
    """A compiled controller and its run state."""

    def __init__(self, fn, src, el):
        self.fn, self.src = fn, src
        self.t0 = self.renewed = el
        self.mem, self.n, self.errors, self.still, self.low_motion = {}, 0, 0, 0, 0
        self.idle_wait = 0
        self.last, self.last_t, self.err, self.on, self.stopped, self.stop_t = '', -1e9, '', True, '', -1e9
        self.trace = _collections.deque(maxlen=CTL_TRACE)   # (command or '(error)', {query: blobs found})
        self.last_seen = {}

    def call(self, cur, prev, el, tracker=None):
        """(command line, '') or (None, failure). An empty command line means: keep the current input."""
        s = CtlState(cur, prev, self.mem, el - self.t0, self.n, self.last, tracker)
        t0 = _time.perf_counter()
        why = ''
        try:
            out = _limited(self.fn, (s,))
        except BaseException as e:
            out, why = None, f'{type(e).__name__}: {str(e)[:100]}'
        dt = _time.perf_counter() - t0
        self.n += 1
        if not why and dt > CTL_SLOW_S:
            why = f'call took {dt * 1000:.0f} ms'
        if not why and out is not None and not isinstance(out, str):
            why = f'returned {type(out).__name__}, not a command line'
        self.last_seen = s.seen
        if why:
            self.errors += 1
            self.err = why
            self.trace.append(('(error)', {q: len(b) for q, b in s.seen.items()}))
            return None, why
        out = (out or '').strip()
        line = out.splitlines()[0].strip() if out else ''
        if not line or line.upper().startswith('DONE') or parse_program(line):
            self.errors = 0
        self.trace.append((line, {q: len(b) for q, b in s.seen.items()}))
        return line, ''

    def status(self, el):
        """For the coach: running / paused, what each query found in the recent calls, what was sent."""
        if self.on:
            head = f'running for {el - self.t0:.0f} s ({self.n} calls)'
        else:
            head = f'paused ({self.stopped}) after {self.n} calls; CODE: keep resumes it'
        out = [head]
        if self.trace:
            hits, total = _collections.Counter(), _collections.Counter()
            for _, seen in self.trace:
                for q, k in seen.items():
                    total[q] += 1
                    hits[q] += k > 0
            for q in list(total)[:8]:
                name = (f's.find({q[1]}, tol={q[2]})' if q[0] == 'find' else 's.me()' if q[0] == 'me' else
                        f's.moving(tol={q[1]})')
                last = self.last_seen.get(q)
                shown = (' '.join(f'{b!r} rgb({b.r},{b.g},{b.b})' for b in last[:4]) + (f' +{len(last) - 4}' if len(last) > 4 else '')
                         if last else 'nothing')
                out.append(f'  {name}: found something in {hits[q]} of the last {total[q]} calls; last call: {shown}')
            cmds = _collections.Counter(c for c, _ in self.trace)
            out.append(f'  commands (last {len(self.trace)} calls): '
                       + ', '.join(f'{(c or "(keep)")[:60]} x{k}' for c, k in cmds.most_common(4)))
        if self.err:
            out.append(f'  last error: {self.err}')
        return '\n'.join(out)


CTL_PLAN_EVERY_S = 6.0   # coach period while a controller plays
PROBE_OPEN_S = 15.0     # start-step candidates play freely this long into a game before Coach+Actor take over
MENU_SCREEN_RE = re.compile(r'title|main menu|start menu|pause menu|game menu|difficulty menu|menu screen|'
                            r'menu overlay|instruction(?:s)? overlay|difficulty overlay|on the menu|'
                            r'start screen|splash|press (any key|a key|space|enter|start)|'
                            r'select (?:a )?(?:difficulty|mode)|choose (?:a )?(?:difficulty|mode)|'
                            r'click (to |on )?(start|play|begin|continue)|tap to (start|play)|'
                            r'play button|start button|game ?over|you (died|lose|lost)|try again|retry|'
                            r'continue\?|paused|level (complete|cleared|select)|stage clear|victory|'
                            r'you win|dialog|pop-?up|modal|enter (your )?name|loading', re.I)
LIVE_SCREEN_RE = re.compile(r'already\s+(?:passed|started|in play|left|exited)|just\s+started|'
                            r'restarted\s+after|game\s+restarted|previous\s+run|'
                            r'game\s+resumed|resumed\s+(?:earlier|play)|score\s+(?:climbed|rose|increased)|'
                            r'back\s+in\s+(?:play|game|action)|now\s+playing|currently\s+playing|'
                            r'actively\s+(?:playing|running)|live\s+game|in\s+progress|gameplay\s+running|'
                            r'no longer\s+(?:on|in)\b|not a menu|left the menu|'
                            r'fading\s+out|disappear(?:ed|ing)?|cleared|gone', re.I)


def _screen_is_menu(screen):
    """Return True when a SCREEN description indicates a menu/overlay and not live-gameplay transition text."""
    return bool(screen and MENU_SCREEN_RE.search(screen) and not LIVE_SCREEN_RE.search(screen))


def coach_reads_menu(notes):
    """The coach's latest SCREEN line names a screen that waits for a start / continue input."""
    screen = next((l for l in (notes or '').splitlines() if l.upper().startswith('SCREEN')), '')
    return _screen_is_menu(screen)


def _open_probe_limit(candidates):
    """Cap initial menu probing proportionally to candidate count (4.0s min for keys, up to PROBE_OPEN_S)."""
    step_s = float(os.environ.get('GGA_PROBE_OPEN_STEP_S', '0.5') or 0.5)
    return min(PROBE_OPEN_S, max(4.0, step_s * max(1, len(candidates or ()))))


CTL_COACH = "\nFast real-time games (shooters, dodging, racing / steering, paddle and ball, runners, flyers): your replies come every few seconds and the player's every half second, too slow to react. There, write CODE: a Python controller that runs every 0.2 s between replies and plays from the pixels. control(s) returns one line of commands (as above, 0-999 grid), '' to keep the current input, or 'DONE' to hand back. Return the whole input state every call, keys, pointer and fire together (hold ArrowLeft+Space; hold w+Mouse 610 340; wait 100 releases everything).\n  s.me() -> the player once its motion has followed your movement keys (COLOURS says so); None while unsure (often): then find it by colour\n  s.find((r, g, b), tol=30) -> blobs of that colour, largest first; blob.x, blob.y = centre, blob.w, blob.h = size, blob.n = pixels, blob.rgb = mean colour, blob.static = unchanged for 5 s (HUD text, labels, walls)\n  s.moving() -> blobs that changed since the last call;  s.nearest(blobs, x, y) -> the closest blob or None;  s.lead(blob, 0.2) -> predicted (x, y) ahead of moving blob\n  s.dist(a, b) -> distance of blobs or (x, y) points;  s.mem -> dict kept between calls;  s.t -> seconds running;  math, random\nUse s.me() when COLOURS names the player, else its colour; if you cannot find it, fire or keep still rather than hold one direction (that pins it in a corner). Skip static blobs when looking for enemies or targets. Take colours from COLOURS (approximate: tol 30-60). No imports, no while loops, no comments; keep it short. CONTROLLER shows what each s.find / s.moving found in the recent calls and the commands sent: fix a colour that finds nothing or the wrong objects. Example (aim at the nearest red enemy and fire, keep a distance):\ndef control(s):\n    p = s.me() or s.nearest(s.find((240, 240, 240)), 500, 500)\n    foes = [f for f in s.find((200, 40, 40), tol=50) if not f.static]\n    if not p or not foes:\n        return 'hold Mouse 500 500'\n    f = s.nearest(foes, p.x, p.y)\n    away = 'a' if f.x > p.x else 'd'\n    return f'hold {away}+Mouse {f.x} {f.y}'\nPaddle / catcher / steering: move toward the target's x (or the track's centre): 'hold ArrowLeft' when it is left of you, 'hold ArrowRight' when right, '' when close.\nCODE: keep keeps the running controller (and resumes it after a pause), CODE: none stops it. Menus, puzzles that need thought, idle / clicker and management games: CODE: none (2048-like merge puzzles are the exception: a controller cycling the keys plays them fast).\n"

# ---- timing / budget knobs ---------------------------------------------------------------------------
# reply timing and token limits live with the backend (MANAGER.timing), with env overrides for per-slot tuning
_TIMING_ENV = {
    'ACT_MAX_TOKENS': ('GGA_ACTOR_MAX_TOKENS', int),
    'PLAN_MAX_TOKENS': ('GGA_COACH_MAX_TOKENS', int),
    'PLAN_EVERY_S': ('GGA_COACH_INTERVAL_S', float),
}


def T(key):
    spec = _TIMING_ENV.get(key)
    if spec:
        env_name, cast = spec
        raw = os.environ.get(env_name, '').strip()
        if raw:
            try:
                val = cast(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
    return MANAGER.timing[key]


TRAIL_HOLD_MS = 1600     # a final open-ended hold lasts this long (covers the next think time, then releases)
MAX_PROGRAM_MS = 5000
IMG_SIDE = 1024          # screenshot long side handed to the processor
FROZEN_EPS = 0.004       # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.28        # scene change (level / game over / menu) -> re-plan
UNSTICK_AFTER = 6        # frozen replies before scripted probes are interleaved
GRID_OVERLAY = True      # faint 0-999 axis grid drawn on the screenshot (axis-grid grounding scaffold)

COMMANDS = '''Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  scroll X Y DY           turn mouse wheel at X Y (DY>0 down, DY<0 up, e.g. 300 or -300)
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  clear                   clear pre-filled text in a focused input field (use before type)
  type TEXT               type letters
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
Your program runs to its end (up to 1.5 s) before you are asked again; a final hold without MS keeps going until your next reply, about half a second later. So in fast action games write short programs (0.3-0.8 s) that end with an open hold; write a whole combo (move then jump, click then buy) when you need one; never pad with long waits.
In grid, puzzle and turn-based games each tap is one move and holding a key usually moves only once: use tap KEY N there.'''

SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines are a coordinate aid, not part of the game.
Reply with ONE line of commands and nothing else.'''

SYSTEM_PLAN = f'''You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

Tactics by kind of game (the score is the best value reached in the 10 minutes: after a game over start again at once and try to beat it):
- Clicker / idle / incremental / tycoon / management: click the main resource button fast (clicks), buy every upgrade, producer or better job as soon as it is affordable, look through every tab and panel for new actions; never press reset, restart, new game or prestige.
- Tower defence: build towers on free tiles right beside the path (near its start and at bends), upgrade the best ones with spare money, and call the next wave early (Send Next / Next Wave / Start Wave) whenever your towers stand: the wave reached is usually the score.
- Merge / slide puzzles (2048-like): move fast with a corner strategy: alternate two directions (e.g. Down and Left), use a third when nothing moves, the fourth only when forced; a controller cycling these keys plays it well.
- Platformer / runner: move toward the goal (usually right or up), jump over gaps, hazards and enemies, collect items; in endless runners jump or duck as each obstacle comes close.
- Shooter / arena / space: keep firing at the nearest enemy, keep moving but stay away from walls and corners, dodge bullets, pick up power-ups.
- Racing / driving: hold accelerate and follow the road. In top-down racers Left/Right usually ROTATE the car instead of moving it sideways: steer by the angle between the car's heading and the road ahead; when stuck off the road, reverse briefly, then turn toward it.
- Puzzle / board / logic / grid movement: work out the rule, make deliberate moves that make progress, never repeat moves that did nothing, restart or skip a level you cannot solve; one tap = one move (tap KEY N), holding a key moves once.
- Card games (solitaire): move aces and low cards to the foundations first, uncover face-down cards, build down in alternating colours, draw from the stock when nothing else moves.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / golf: aim with care and adjust direction and power from what the last shot did. Rhythm: press each lane's key as its note reaches the line.
- Tutorials and dialogs: read the text and do exactly what it says ("Press SPACE to continue", "Press W several times"); the game often waits until you do.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space).

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, say in LEARNED what caused it and how to avoid it; keep what worked, drop what did not. Ignore the magenta grid lines, they are not part of the game.

MODE says who plays between your replies. live: the game moves on its own (action, shooters, racing, platformers, rhythm, idle and clicker games, tower defence while a wave runs), or many quick moves beat a few careful ones (2048 and other sliding-tile merge games are always live: their score grows with the number of moves): a fast player follows your PLAN several times a second until your next reply. turns: nothing on screen changes until an input is made, each move counts, and moves are made with the mouse (puzzles with few or limited moves, board and card games, turn-based strategy, golf or aiming between shots): then ONLY your ACT runs, once, exactly as written, and nothing else touches the game until your next reply, which comes as soon as the screen settles. An ACT with no click or drag always plays live. In turns mode think each move through, take positions from the NOW screenshot, chain several moves with ; only when you are sure of them, and check in LEARNED what your last ACT did. When unsure, say live.

This is one conversation for the whole game: your earlier replies and your reasoning are above, and each new message shows what happened since. Build on what you established; change it where the new screenshots contradict it.

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
LEARNED: the rules and facts established so far in this game (carry earlier ones forward while they hold) and what your last inputs did
PLAN: the best concrete tactic for the next 30 seconds (where to click, which keys, what to avoid)
MODE: live or turns
ACT: one line of commands to run now (turns: your move, played once as written)'''
SYSTEM_PLAN = (SYSTEM_PLAN.replace('\nReply in exactly this format', CTL_COACH + '\nReply in exactly this format')
               + '\nCODE: none, keep, or a controller in a ```python block (fast real-time games only)')
_TB_TIP = '''
TURN-BASED / GRID GAMES: read the HUD first (battery, energy, steps, health, floor, score) and plan a route to the goal, exit or next pickup before moving. Never walk into walls, and never repeat a move that changed nothing: try another direction or key instead. Prefer moves that make progress (new tiles, next floor, score up).'''
SYSTEM_ACT = SYSTEM_ACT + _TB_TIP
SYSTEM_PLAN = SYSTEM_PLAN + _TB_TIP

# ---- key normalisation -------------------------------------------------------------------------------
_ALIAS = {
    'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape',
    'escape': 'Escape', 'tab': 'Tab', 'shift': 'Shift', 'shiftleft': 'Shift', 'leftshift': 'Shift', 'lshift': 'Shift', 'rightshift': 'Shift', 'rshift': 'Shift',
    'ctrl': 'Control', 'control': 'Control', 'controlleft': 'Control', 'leftctrl': 'Control', 'leftcontrol': 'Control', 'lctrl': 'Control', 'rightctrl': 'Control', 'rightcontrol': 'Control', 'rctrl': 'Control',
    'alt': 'Alt', 'leftalt': 'Alt', 'rightalt': 'Alt', 'lalt': 'Alt', 'ralt': 'Alt', 'backspace': 'Backspace',
    'delete': 'Delete', 'del': 'Delete', 'up': 'ArrowUp', 'arrowup': 'ArrowUp', 'uparrow': 'ArrowUp',
    'down': 'ArrowDown', 'arrowdown': 'ArrowDown', 'downarrow': 'ArrowDown', 'left': 'ArrowLeft',
    'arrowleft': 'ArrowLeft', 'leftarrow': 'ArrowLeft', 'right': 'ArrowRight', 'arrowright': 'ArrowRight',
    'rightarrow': 'ArrowRight', 'pageup': 'PageUp', 'pagedown': 'PageDown', 'home': 'Home', 'end': 'End',
    'insert': 'Insert', '↑': 'ArrowUp', '↓': 'ArrowDown', '←': 'ArrowLeft', '→': 'ArrowRight',
}
_LMB = {'mouse', 'lmb', 'mouseleft', 'leftmouse', 'leftclick', 'mouse1', 'leftbutton', 'left_button', 'mouse_left', 'lclick'}
_RMB = {'rmb', 'mouseright', 'rightmouse', 'rightclick', 'mouse2', 'rightbutton'}
_NUM = re.compile(r'^-?\d+(?:\.\d+)?$')


def norm_key(tok):
    t = tok.strip().strip('"\'`.,:[]{}()')
    if not t:
        return None
    low = re.sub(r'[\s_-]+', '', t.lower())
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r'f\d{1,2}', low):
        k = low.upper()
    elif re.fullmatch(r'key[a-z]', low):
        k = low[3]
    elif re.fullmatch(r'digit\d', low):
        k = low[5]
    else:
        return None
    if NAMED_KEYS and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
_VERBS = {'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'scroll', 'wheel', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'clear', 'type', 'skip', 'noop'}


def _pick_line(text):
    text = text.replace('`', ' ').replace('*', ' ')
    m = re.search(r'ACT\s*:\s*([^\n]*)', text)
    if m and m.group(1).strip():
        return m.group(1)
    for line in text.splitlines():
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ''


_KEY_PHRASE_RE = re.compile(
    r'\b(left|right|up|down)\s+arrow\b|\barrow\s+(left|right|up|down)\b|'
    r'\bpage\s+(up|down)\b|\bspace\s+bar\b|\b(?:left|l)\s+(shift|ctrl|control|alt)\b|'
    r'\b(?:right|r)\s+(shift|ctrl|control|alt)\b',
    re.I,
)


def _collapse_key_phrases(part):
    """Collapse two-word key names ('Left Arrow', 'Left Shift', 'Page Up', 'Space Bar') before splitting."""
    def _repl(m):
        return re.sub(r'\s+', '', m.group(0))
    return _KEY_PHRASE_RE.sub(_repl, part)


def parse_program(text):
    ops = []
    for part in re.split(r'[;|]', _pick_line(text)):
        toks = re.sub(r'[,()=]', ' ', _collapse_key_phrases(part)).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        if verb in ('tap', 'press', 'key', 'hold', 'keys') and args and re.fullmatch(r'\d', args[0]):
            words = [args[0]]
            nums = [float(a) for a in args[1:] if _NUM.match(a)]
        else:
            nums = [float(a) for a in args if _NUM.match(a)]
            words = [a for a in args if not _NUM.match(a)]
        xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb in ('click', 'lclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'left'})
            elif verb in ('rclick', 'rightclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'right'})
            elif verb in ('dblclick', 'doubleclick') and len(nums) >= 2:
                ops.append({'op': 'clicks', 'xy': xy(), 'n': 2})
            elif verb == 'clicks' and len(nums) >= 2:
                n = int(nums[2]) if len(nums) >= 3 else 10
                ops.append({'op': 'clicks', 'xy': xy(), 'n': _clamp(n, 1, 40)})
            elif verb in ('move', 'hover', 'aim') and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({'op': 'move', 'xy': xy(), 'ms': _clamp(ms, 0, 3000)})
            elif verb in ('drag', 'swipe') and len(nums) >= 4:
                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})
            elif verb in ('scroll', 'wheel') and len(nums) >= 3:
                dy = int(_clamp(int(nums[2]), -2000, 2000))
                if dy != 0:
                    ops.append({'op': 'scroll', 'xy': xy(0), 'dy': dy})
            elif verb in ('tap', 'press', 'key') and words:
                keys = [norm_key(k) for w in words for k in w.split('+')]
                keys = [k for k in keys if k]
                n = _clamp(int(nums[0]), 1, 20) if nums else 1
                if len(keys) == 1:
                    ops.append({'op': 'tap', 'key': keys[0], 'n': n})
                elif keys:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
            elif verb in ('hold', 'keys') or (
                    verb not in _VERBS and ((norm_key(toks[0]) and len(toks[0]) > 1) or verb in _LMB or verb in _RMB)):
                if verb not in ('hold', 'keys'):
                    words = [toks[0]] + words
                keys, buttons = [], []
                for w in words:
                    for k in w.split('+'):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append('left')
                        elif lk in _RMB:
                            buttons.append('right')
                        else:
                            nk = norm_key(k)
                            if nk and nk not in keys:
                                keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': sorted(set(buttons)), 'xy': pos,
                                'ms': None if ms is None else _clamp(ms, 0, 3000)})
            elif verb in ('wait', 'sleep', 'idle'):
                ops.append({'op': 'wait', 'ms': _clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == 'clear':
                ops.append({'op': 'clear'})
            elif verb == 'type':
                txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
                if txt:
                    ops.append({'op': 'type', 'text': txt[:30]})
            elif verb in ('skip', 'noop'):
                ops.append({'op': 'wait', 'ms': 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
    return ops


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == 'scroll':
            out.append(f"scroll {o['xy'][0]} {o['xy'][1]} {o['dy']}")
        elif k == 'clear':
            out.append("clear")
        elif k == 'tap':
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o['n'] > 1 else ''))
        elif k == 'hold':
            ks = '+'.join(o['keys'] + (['Mouse'] if 'left' in o['buttons'] else []))
            s = f"hold {ks}"
            if o['xy']:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o['ms'] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == 'wait':
            out.append(f"wait {o['ms']}")
        elif k == 'type':
            out.append(f"type {o['text']}")
    return '; '.join(out)


# ---- tool schemas (read at runtime, so compiled actions respect the harness' bounds) -----------------
def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, 'model_dump'):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, '__dict__', {}))


class ToolTable:
    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get('name') or getattr(t, 'name', None)
            schema = d.get('parameters') or d.get('input_schema') or d.get('schema') or d.get('params') or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get('sequence', {})
        steps = (seq.get('properties') or {}).get('steps') or {}
        items = steps.get('items') or {}
        self.step_fields = set((items.get('properties') or {}).keys())
        self.max_steps = int(steps.get('maxItems') or 200)
        dur = (items.get('properties') or {}).get('duration_ms') or {}
        self.max_dur = int(dur.get('maximum') or 10000)

    def props(self, name):
        return set(((self.schemas.get(name) or {}).get('properties') or {}).keys())


# ---- compile ops -> Action -----------------------------------------------------------------------------
class Compiler:
    def __init__(self, W, H, table, pointer, box=None):
        self.W, self.H, self.t = W, H, table
        self.box = box or (0, 0, W, H)      # the 0-999 grid covers this box (the game area the model sees)
        px, py = pointer if pointer else (W // 2, H // 2)
        self.px, self.py = int(_clamp(px, 0, max(0, W - 1))), int(_clamp(py, 0, max(0, H - 1)))
        self.committed_ms = 0               # timed part of the last compiled program (not its open-ended hold)

    def pix(self, xy):
        x0, y0, x1, y1 = self.box
        bw, bh = max(1, x1 - x0), max(1, y1 - y0)
        rx = int(round(x0 + xy[0] * (bw - 1) / 999))
        ry = int(round(y0 + xy[1] * (bh - 1) / 999))
        return (int(_clamp(rx, 0, max(0, self.W - 1))), int(_clamp(ry, 0, max(0, self.H - 1))))

    def single(self, o):
        """One op as a plain tool, when that is enough (fewer moving parts, never refused for length)."""
        t = self.t
        if o['op'] == 'click' and t.has('click'):
            x, y = self.pix(o['xy'])
            p = {'x': x, 'y': y}
            if o['b'] != 'left':
                if 'button' not in t.props('click'):
                    return None
                p['button'] = o['b']
            self.px, self.py = x, y
            return Action('click', p)
        if o['op'] == 'tap' and o['n'] == 1 and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'move' and not o['ms'] and t.has('move'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('move', {'x': x, 'y': y})
        if o['op'] == 'drag' and t.has('drag'):
            props = t.props('drag')
            (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
            if {'x', 'y', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x': x1, 'y': y1, 'x2': x2, 'y2': y2})
            if {'x1', 'y1', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        if o['op'] == 'scroll' and t.has('scroll'):
            dy = int(o['dy'])
            if dy == 0:
                return None  # competition protocol refuses zero scrolls when dx and dy are both 0
            props = t.props('scroll')
            req = set((t.schemas.get('scroll') or {}).get('required') or ())
            x, y = self.pix(o['xy'])
            p = {}
            if not props or 'x' in props:
                p['x'], p['y'] = x, y
            if not props or 'delta_y' in props:
                p['delta_y'] = dy
            elif 'dy' in props:
                p['dy'] = dy
            if 'delta_x' in req:
                p['delta_x'] = 0
            elif 'dx' in req:
                p['dx'] = 0
            if p:
                self.px, self.py = x, y
                return Action('scroll', p)
        return None

    def sequence(self, ops):
        steps, total, open_ms = [], 0, 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({'keys': list(keys), 'buttons': list(buttons), 'x': self.px, 'y': self.py,
                          'duration_ms': ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o['op']
            if k == 'click':
                add([], [], 20, self.pix(o['xy'])); add([], [o['b']], 50); add([], [], 40)
            elif k == 'clicks':
                add([], [], 20, self.pix(o['xy']))
                for _ in range(o['n']):
                    add([], ['left'], 30); add([], [], 30)
            elif k == 'move':
                add([], [], max(40, o['ms']), self.pix(o['xy']))
            elif k == 'drag':
                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                nseg = int(_clamp(_math.hypot(x2 - x1, y2 - y1) / 35.0, 6, 16)) if V34_DRAG_FIX else 6
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, nseg + 1):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // nseg, y1 + (y2 - y1) * j // nseg))
                add([], ['left'], 60, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                if last and o['ms'] is None:
                    open_ms = ms                  # runs until the next reply: not part of the committed time
                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)
            elif k == 'wait':
                add([], [], o['ms'])
            elif k == 'scroll':
                add([], [], 30, self.pix(o['xy']))
                skey = 'PageDown' if o['dy'] >= 0 else 'PageUp'
                if not NAMED_KEYS or skey in NAMED_KEYS:
                    add([skey], [], 60); add([], [], 30)
            elif k == 'clear':
                ctrl = 'Control' if (not NAMED_KEYS or 'Control' in NAMED_KEYS) else None
                bs = 'Backspace' if (not NAMED_KEYS or 'Backspace' in NAMED_KEYS) else None
                if ctrl and bs:
                    add([ctrl, 'a'], [], 45); add([], [], 20); add([bs], [], 45); add([], [], 20)
                if bs:
                    for _ in range(8):
                        add([bs], [], 25); add([], [], 15)
            elif k == 'type':
                for ch in o['text']:
                    key = 'Space' if ch == ' ' else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50); add([], [], 30)
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})  # release all
        self.committed_ms = max(0, total - open_ms)
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        """Without `sequence`: the first op as the closest single tool."""
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o['op'] in ('click', 'clicks') and t.has('click'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('click', {'x': x, 'y': y})
        if o['op'] == 'tap' and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'hold' and o['keys']:
            props = t.props('hold_keys')
            if 'hold_keys' in t.schemas and 'keys' in props:
                p = {'keys': o['keys']}
                for name in ('duration_ms', 'ms', 'duration'):
                    if name in props:
                        p[name] = o['ms'] if o['ms'] is not None else TRAIL_HOLD_MS
                return Action('hold_keys', p)
            if t.has('press_key'):
                return Action('press_key', {'key': o['keys'][0]})
        if o['op'] == 'hold' and o['xy'] and t.has('click'):
            x, y = self.pix(o['xy'])
            return Action('click', {'x': x, 'y': y})
        return Action('skip')

    def compile(self, ops, use_sequence):
        if not ops:
            return Action('skip')
        if len(ops) == 1 or any(o['op'] == 'scroll' for o in ops):
            target_op = next((o for o in ops if o['op'] == 'scroll'), ops[0])
            a = self.single(target_op)
            if a is not None:
                return a
        if use_sequence and self.t.has('sequence'):
            return self.sequence(ops)
        return self.fallback(ops[0])


# ---- perception scaffolds ------------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


_GRID_CACHE = {}


def grid_overlay(img):
    """Faint lines every 100 units of the 0-999 action grid with edge labels (cached per resolution)."""
    im = img.convert('RGBA')
    w, h = im.size
    layer = _GRID_CACHE.get((w, h))
    if layer is None:
        if len(_GRID_CACHE) >= 8:
            _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
        layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        fs = max(10, min(w, h) // 45)
        font = _font(fs)
        for v in range(100, 1000, 100):
            x = round(v * (w - 1) / 999)
            y = round(v * (h - 1) / 999)
            d.line([(x, 0), (x, h)], fill=(255, 0, 255, 46), width=1)
            d.line([(0, y), (w, y)], fill=(255, 0, 255, 46), width=1)
            for (tx, ty) in ((x + 2, 1), (1, y + 1)):
                d.rectangle([tx - 1, ty - 1, tx + 3 * fs * 0.62, ty + fs + 1], fill=(0, 0, 0, 120))
                d.text((tx, ty), str(v), fill=(255, 255, 255, 220), font=font)
        _GRID_CACHE[(w, h)] = layer
    return Image.alpha_composite(im, layer).convert('RGB')


# ---- pixels ------------------------------------------------------------------------------------------------
def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def _screen_key(small):
    q = (small[::6, ::6] * 7).astype(np.uint8)   # coarse: robust to small HUD/timer changes
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def _refusal(last):
    """Error text if the previous reply was refused, else ''."""
    if last is None:
        return ''
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r'refus|invalid|error', s, re.I) else ''
    ok = d.get('ok', True)
    err = d.get('error') or d.get('reason') or ''
    if ok is False or err:
        return str(err or 'refused')[:160]
    return ''


# deterministic probes for a screen that ignores the model's inputs (menus, focus, game-over)
UNSTICK = [
    'click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760', 'tap ArrowDown; tap Enter',
    'click 500 380', 'hold ArrowRight 600; tap ArrowUp', 'click 500 880', 'click 320 500',
]


from concurrent.futures import ThreadPoolExecutor

COACH_STALE_S = 75.0   # coach replies older than this (game time since the request started) are dropped


class BackgroundCoach:
    """One outstanding planner request across games (after lightningv08); the second server slot stays for the actor."""

    def __init__(self, client):
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None

    def available(self):
        return self.current is None or self.current.done()

    def start(self, request):
        self.current = self.pool.submit(self.client.generate, *request)
        return self.current


BACKGROUND_COACH = BackgroundCoach(FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME, COACH_URL, COACH_MODEL_NAME))
BACKGROUND_LAB = _BackgroundLab()


# ---- v2 additions: game-area crop, program commit window, correct effect attribution -------------------
COMMIT_MAX_S = 1.5       # the timed part of a program (taps, clicks, waits, timed holds) runs to its end, up to this
CROP = True              # send the model only the game area when the page around it is a flat colour
CROP_TOL = 20            # colour distance (max over RGB, 0-255) still counted as the page colour
CROP_MIN_CUT = 0.15      # crop only when that removes at least this share of the frame
CROP_MIN_SIDE = 0.2      # ... and the game area is at least this share of each frame side
CROP_MARGIN = 0.03       # margin kept around the game area, share of each frame side
UPSCALE_TO = 448         # a game area smaller than this (long side) is enlarged by an integer factor (<= 3)


def content_box(frame):
    """Bounding box (frame px) of everything that differs from a flat page colour around the frame, or None
    when the frame's border is not one flat colour (the game reaches the edge of the page)."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                           a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    mask = np.abs(a - bg).max(2) > CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)     # blank screen: an empty box
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)


TURN_SETTLE_S = 0.8       # turns mode: after the coach's move has played, wait this long, then for a still
TURN_SETTLE_MAX_S = 3.0   # screen (3 grid points) or this much longer, before asking the coach again
TURN_QUIET_S = 3.0        # motion later than this after a move, with no input, means the game is live
TURN_LIVE_EPS = 0.008     # ... when the screen changes by more than this (mean |diff|, 0..1)

JOURNAL_N = 8             # coach replies kept as the coach's memory of this game
JOURNAL_FIELD_MAX = 400    # characters kept per field of a remembered reply
JOURNAL_MAX_CHARS = 4000   # the remembered replies shown per coach request (oldest dropped first)
JOURNAL_NOTE_MAX = 450     # characters per SCREEN / LEARNED / PLAN line in the actor's notes

DIFF_EPS = 24            # CHANGES image: a pixel changed when a channel moved by more than this (0-255)
DIFF_MIN_SHARE = 0.0005  # ... and the image is left out when fewer than this share of pixels changed


def _same_loop_op(a, b, pos_tol=15):
    """Return True when two parsed non-wait ops execute the same intent within small pointer jitter."""
    if a.get('op') != b.get('op'):
        return False
    for k in ('b', 'key', 'keys', 'buttons', 'text', 'n', 'dy', 'ms'):
        if a.get(k) != b.get(k):
            return False
    for pt in ('xy', 'xy2'):
        pa, pb = a.get(pt), b.get(pt)
        if (pa is None) != (pb is None):
            return False
        if pa is not None and (abs(pa[0] - pb[0]) > pos_tol or abs(pa[1] - pb[1]) > pos_tol):
            return False
    return True


def _is_turn_mouse_op(o):
    """Return True when a parsed op performs a real mouse turn action (ignoring zero-displacement drags)."""
    op = o.get('op')
    if op in ('click', 'clicks'):
        return True
    if op == 'drag':
        x1, y1 = o['xy']
        x2, y2 = o['xy2']
        return _math.hypot(x2 - x1, y2 - y1) >= 5.0
    return op == 'hold' and bool(o.get('buttons'))


def _cmds_looping(entries, pos_tol=15):
    """Return True when all recent entries repeat the same non-wait action (allowing small pointer jitter)."""
    if len({e['cmd'] for e in entries}) == 1:
        return True
    parsed = [[o for o in (e.get('ops') or parse_program(e['cmd'])) if o.get('op') != 'wait'] for e in entries]
    ref = parsed[0]
    if not ref:
        return False
    return all(len(ops) == len(ref) and all(_same_loop_op(a, b, pos_tol) for a, b in zip(ref, ops)) for ops in parsed[1:])


def _flash_strict_enabled():
    return os.environ.get('GGA_FLASH_STRICT', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def _pointer_aids_enabled():
    return os.environ.get('GGA_POINTER_AIDS', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def _change_bbox_enabled():
    return os.environ.get('GGA_CHANGE_BBOX', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def _draw_pointer_aids(im, pointer_999=None, last_drag_999=None):
    """Draw subtle cyan + pointer crosshair and yellow last-drag arrow on a copy (<0.5 ms, 0 extra tokens)."""
    if pointer_999 is None and last_drag_999 is None:
        return im
    w, h = im.size
    out = im.copy()
    d = ImageDraw.Draw(out)
    to_px = lambda x9, y9: (int(round(x9 * (w - 1) / 999)), int(round(y9 * (h - 1) / 999)))
    if last_drag_999 is not None:
        (x1, y1), (x2, y2) = last_drag_999
        p1, p2 = to_px(x1, y1), to_px(x2, y2)
        d.line([p1, p2], fill=(255, 225, 45), width=2)
        r0 = max(3, min(w, h) // 160)
        d.ellipse([p2[0] - r0, p2[1] - r0, p2[0] + r0, p2[1] + r0], outline=(255, 225, 45), width=2)
    if pointer_999 is not None:
        px, py = to_px(pointer_999[0], pointer_999[1])
        r = max(7, min(w, h) // 75)
        d.line([(px - r, py), (px + r, py)], fill=(0, 245, 255), width=2)
        d.line([(px, py - r), (px, py + r)], fill=(0, 245, 255), width=2)
        d.ellipse([px - r // 2, py - r // 2, px + r // 2, py + r // 2], outline=(0, 245, 255), width=1)
    return out


def _compute_change_bbox_999(prev_small, cur_small):
    """Return 'x A-B y C-D' when frame diff is localized (0.2%-38% area), else ''."""
    if prev_small is None or cur_small is None or prev_small.shape != cur_small.shape:
        return ''
    diff = np.abs(cur_small - prev_small)
    if diff.ndim == 3:
        diff = diff.max(axis=2)
    mask = diff > 0.08
    share = float(mask.mean())
    if share < 0.002 or share > 0.38:
        return ''
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return ''
    h, w = mask.shape[:2]
    x0 = int(round(xs.min() * 999 / max(1, w - 1)))
    x1 = int(round(xs.max() * 999 / max(1, w - 1)))
    y0 = int(round(ys.min() * 999 / max(1, h - 1)))
    y1 = int(round(ys.max() * 999 / max(1, h - 1)))
    return f'x {x0}-{x1} y {y0}-{y1}'


class QwenAgent:
    def __init__(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self.game_epoch = 0
        self.table, self._tools_id = ToolTable([]), None
        self._new_game()

    # -- per-game state --------------------------------------------------------------------------------
    def reset_game(self):
        self.last_elapsed = float('inf')
        self.desc = None
        self._new_game()

    def _new_game(self):
        self.game_epoch = getattr(self, 'game_epoch', 0) + 1
        if COACH_STATS.get('calls') or COACH_STATS.get('errors'):
            print('coach thinking so far:', COACH_STATS)
        self.steps = 0
        self.notes = ''
        self.big_before = None
        self.convo = CoachConvo()
        self.journal = []
        self.turn_hold, self.turn_ops, self.turn_until, self.turn_t = False, None, None, 0.0
        self.coach_menu_ops = None
        self.coach_menu_t = None
        self.coach_menu_tries = 0
        self.coach_act = ''
        self.coach_act_ops = None
        self.coach_act_fresh = False
        self.turn_live, self.turn_live_prev, self.turn_moves, self.turn_still = 0.0, 0.0, 0, 0
        self.turn_live_streak = 0
        self.notes_asked_t = -1.0
        self.last_scene_delta = 1.0
        self.last_prog_s = 0.0
        self.plan_t = None
        self.pending_plan = None
        self.coach_reply_can_act = False
        self.scene_pre_small = None
        self.log = deque(maxlen=8)          # {'t', 'cmd', 'change', 'active', 'key', 'ops', 'commit'}
        self.frames = deque(maxlen=48)      # (elapsed, jpeg bytes)
        self._view_cache = {}               # (elapsed, side, fbox) -> rendered PIL Image with cached JPEG data URL
        self.prev_small = None
        self.frozen = 0
        self.scores = deque(maxlen=6)
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.last_tool = None
        self.noop = {}                      # screen_key -> set of commands that changed nothing there
        self.unstick_i = 0
        self.last_action = 'none'
        self.thought_s = 0.0
        self.mode = ''
        self.run_entry = None               # log entry whose program ran during the last interval
        self.next_entry = None              # sent last step; it starts at the next observation
        self.commit_until = -1.0
        self.lat_est = 0.4                  # game seconds from a model step to its program's start
        self.win_active = 0.0               # largest change since the last model step
        self.union, self.full = None, False
        self.box = self.fbox = None         # crop box in screen px / frame px, None = whole frame
        self.view_box = None
        self.ctl = None                     # the coach's running controller (Controller) or None
        self.ctl_cur = self.ctl_prev = None # controller views of this and the previous observation
        self.ctl_note = ''                  # why the last controller was rejected or dropped (told to the coach)
        self.ctl_events = []                # start / stop / reject events (diagnostic logs)
        self.ctl_track = CtlTracker()       # objects of the game area: the player (s.me()), static pixels
        self.looks = _Looks()               # appearance-based named object tracker (GGA_LOOKS=1)
        self.ctl_track.looks = self.looks
        self.look_req = None
        self.ctl_vnow = None                # controller view of this observation (the tracker's)
        self.ctl_samples = deque(maxlen=3)  # recent views for compile-time controller dry-run
        self.lab_rec = deque(maxlen=_LAB_REC_MAX)
        self.lab_views = deque(maxlen=_LAB_VIEWS_MAX)
        self.lab_future = None
        self.lab_epoch = 0
        self.lab_look_snap = None
        self.lab_last_score_t = 0.0
        self.lab_best_score_val = None
        self.lab_ctl_set_t = -999.0
        self.forecast = _ForecastTracker()
        self.flight = None
        self.flight_checked = False
        self.flight_cmd = None
        self.flying = False
        self.walk = None
        self.walk_checked = False
        self.walk_key = None
        self.walk_live = False
        self.walk_timeout = 0.0
        self.walk_cells = deque(maxlen=13)
        self.last_program = ()
        self.last_frame_idx = None
        self.pointer_999 = None
        self.last_drag_999 = None
        self.last_change_bbox = ''
        self.flash_probe = None

    # -- public interface ------------------------------------------------------------------------------
    def step(self, obs, tools):
        t0 = time.time()
        pad = T('ACT_SECONDS')
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        self.thought_s = time.time() - t0
        time.sleep(max(0.0, pad - self.thought_s))
        return action

    # -- core --------------------------------------------------------------------------------------------
    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        info = getattr(obs, 'info', None) or {}
        desc = str(info.get('description', ''))
        receipt = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (receipt.get('dropped') or []))
        if restarted or el < self.last_elapsed - 0.5 or (self.desc is not None and desc != self.desc):
            self._new_game()
        self.desc = desc
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])

        # screen change in the interval that just ended
        small = _small(frame)
        pre_small = self.prev_small
        self.last_change_bbox = _compute_change_bbox_999(pre_small, small) if _change_bbox_enabled() else ''
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        inv_delta = delta if self.prev_small is None else float(np.abs((1.0 - small) - self.prev_small).mean())
        scene_delta = min(delta, inv_delta)
        self.last_scene_delta = scene_delta
        motion = 0.0
        recent = list(getattr(obs, 'frames', None) or [])
        if len(recent) >= 2:
            a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])
            if a and b:
                motion = float(np.abs(_small(Image.open(io.BytesIO(b))) - _small(Image.open(io.BytesIO(a)))).mean())
        active = max(delta, motion) if self.prev_small is not None else 1.0
        # A reply takes effect at the grid point of the NEXT observation, so the change seen now belongs to the
        # program that was running before this point, not to the one sent last step (that one starts now).
        if self.run_entry is not None and self.prev_small is not None:
            e = self.run_entry
            e['change'] = max(e['change'] or 0.0, delta)
            e['active'] = max(e['active'], active)
        ran = self.run_entry
        if self.next_entry is not None:
            self._finish(self.run_entry)
            self.run_entry, self.next_entry = self.next_entry, None
            self.lat_est = _clamp(0.7 * self.lat_est + 0.3 * (el - self.run_entry['t']), 0.2, 1.5)
            self.commit_until = el + self.run_entry['commit']
        self.win_active = max(self.win_active, active)
        self.turn_still = self.turn_still + 1 if active < FROZEN_EPS else 0
        self.prev_small = small
        skey = _screen_key(small)

        refused = _refusal(receipt)
        if _forecast_enabled():
            self.forecast.observe_receipt(receipt, turn_hold=self.turn_hold)
        if refused and self.last_tool == 'sequence':
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False      # harness keeps refusing programs: degrade to single tools
        elif self.last_tool == 'sequence':
            self.seq_refusals = 0

        self._update_crop(frame, W, H)
        if scene_delta > BIG_CHANGE and pre_small is not None and self.ctl is not None and self.ctl.on:
            self.scene_pre_small = pre_small
        if scene_delta > BIG_CHANGE:
            self.coach_reply_can_act = False
            self.coach_act = ''
            self.coach_act_ops = None
            self.coach_act_fresh = False
            self.coach_menu_t = None
            self.coach_menu_tries = 0
            if _looks_enabled():
                self.looks.on_scene_change()
            if _lab_enabled():
                self.lab_epoch += 1
                self.lab_rec.clear()
                self.lab_views.clear()
            if self.frames and self.steps > 2:
                self.big_before = (self.frames[-1][0], self.frames[-1][1], el)   # the screen just before a scene change
        self.frames.append((el, obs.image))
        try:
            held = ran['cmd'] if ran is not None and el - ran['t'] < 2.0 else None
            self.ctl_vnow = ctl_view(frame, self.fbox)
            self.ctl_samples.append((el, self.ctl_vnow))
            self.ctl_track.update(self.ctl_vnow, el, held, scene_change=scene_delta > BIG_CHANGE)
            if _looks_enabled():
                self.looks.update(_look_view(frame, self.fbox), el)
            if _lab_enabled():
                if self.ctl_vnow is not None:
                    self.lab_rec.append((el, self.ctl_vnow.astype(np.uint8).copy(), str(held or '')))
                if _looks_enabled() and self.looks.view is not None:
                    self.lab_views.append((el, self.looks.view.copy()))
        except Exception as e:
            print('ctl tracker error:', repr(e)[:160])
            self.ctl_vnow = None
        self.steps += 1

        self.flight_cmd = None
        if _flight_enabled() and not self.flight_checked:
            bindings = _flight_controls(info)
            if bindings is not None:
                self.flight = _FlightMemory(bindings)
                _tlog(f't={el:.1f}s FLIGHT_CAND side={int(bindings[0])} move={bindings[2]} bomb={bindings[3]}')
            self.flight_checked = True
        if _flight_enabled() and self.flight is not None:
            if scene_delta > BIG_CHANGE or refused:
                self.flight.reset_tracking()
            try:
                f_cmd = self.flight.decide(frame, obs)
            except Exception as e:
                print('flight error:', repr(e)[:120])
                f_cmd = None
            if not f_cmd and self.flight.n <= 5:
                f_cmd = 'hold ' + self.flight.fire
            if not refused and self.turn_still < 6 and f_cmd:
                self.flight_cmd = f_cmd
            f_live = bool(self.flight_cmd)
            if f_live != self.flying:
                self.flying = f_live
                _tlog(f't={el:.1f}s FLIGHT {"on" if f_live else "off"} ship={self.flight.stats.get("ship")}')

        self.walk_key = None
        cur_frame_idx = getattr(obs, 'frame', None)
        cur_program = getattr(obs, 'program', None) or ()
        if _wf_enabled() and not self.walk_checked:
            self.walk_checked = True
            if _wf_navigable(info):
                self.walk = _Wayfinder()
                _tlog(f't={el:.1f}s WF_CAND')
        if _wf_enabled() and self.walk is not None:
            if scene_delta > BIG_CHANGE:
                self.walk_live = False
                self.walk_cells.clear()
                self.walk_timeout = 0.0
            wf_dir = None if refused else _wf_played_direction(self.last_program, self.last_frame_idx, cur_frame_idx)
            try:
                wf_cmd = self.walk.step(frame, el, wf_dir or (0, 0))
            except Exception as e:
                print('wayfinder error:', repr(e)[:120])
                wf_cmd = None
            if self.walk.confidence >= 2 and self.walk.where:
                self.walk_cells.append(self.walk.cell)
                if len(self.walk_cells) == self.walk_cells.maxlen and len(set(self.walk_cells)) < 4:
                    self.walk_timeout = el + 6.0
                    self.walk_cells.clear()
                    _tlog(f't={el:.1f}s WF_LOOP')
            if refused or self.walk.bumps > self.walk.moves + 7:
                self.walk_timeout = el + 5.0
            if self.walk.confidence < 2 and self.walk.probes > 6:
                wf_cmd = None
            if el >= self.walk_timeout:
                self.walk_key = wf_cmd
            wf_live = bool(self.walk_key and self.walk.confidence >= 2)
            if wf_live != self.walk_live:
                self.walk_live = wf_live
                _tlog(f't={el:.1f}s WF {"on" if wf_live else "off"} pitch={self.walk.pitch}')
        self.last_program = cur_program
        self.last_frame_idx = cur_frame_idx

        if not MANAGER.ready():   # model server still loading or restarting: cheap probes, no model
            self.mode = 'no-model'
            ops = parse_program(UNSTICK[self.unstick_i % len(UNSTICK)])
            self.unstick_i += 1
            return self._send(ops, W, H, el, None), 1.0

        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= (CTL_PLAN_EVERY_S if self.ctl is not None and self.ctl.on
                                               else T('PLAN_EVERY_S'))
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (scene_delta > BIG_CHANGE and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if self.pending_plan is not None:
            fut, fut_epoch = self.pending_plan
            if fut.done():
                try:
                    advice = fut.result()
                except Exception as e:
                    print('coach error:', repr(e)[:200])
                    advice = ''
                self.pending_plan = None
                if fut_epoch == self.game_epoch and advice and self.plan_t is not None and el - self.plan_t <= COACH_STALE_S:
                    self._read_advice(advice, self.plan_t, allow_actions=self.coach_reply_can_act, asked_t=self.plan_t)
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            # turns: ask again once the coach's move has played and the screen has settled
            need_plan = (self.turn_ops is None and self.turn_until is not None and el >= self.turn_until
                         and (self.turn_still >= 3 or el >= self.turn_until + TURN_SETTLE_MAX_S))
        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available() and MANAGER.coach_ready():
            self.coach_reply_can_act = True
            self.pending_plan = (BACKGROUND_COACH.start(self._plan_request(info, el, refused)), self.game_epoch)
            self.plan_t = el

        if self.lab_future is not None and self.lab_future.done():
            fut = self.lab_future
            self.lab_future = None
            snap_for_install = self.lab_look_snap
            self.lab_look_snap = None
            BACKGROUND_LAB.last_done_t = el
            try:
                res = fut.result()
            except Exception as e:
                print('lab error:', repr(e)[:200])
                res = None
            if (res is not None and res.ok and res.epoch == self.lab_epoch
                    and (el - res.started_t) <= _LAB_STALE_S
                    and not self.turn_hold and not coach_reads_menu(self.notes)):
                if _looks_enabled() and res.boxes and snap_for_install is not None:
                    for name, box in list(res.boxes.items())[:8]:
                        try:
                            self.looks.learn(name, snap_for_install, box)
                        except Exception as e:
                            print('lab look error:', repr(e)[:120])
                self.ctl = Controller(res.fn, res.src, el)
                self.ctl_cur = self.ctl_prev = None
                self.lab_ctl_set_t = el
                self.ctl_note = ''
                self.ctl_events.append(f'lab start {el:.1f}s turns={res.turns}:\n{res.src}')
                _tlog(f't={el:.1f}s LAB_INSTALL len={len(res.src)} turns={res.turns}')
            elif res is None:
                _tlog(f't={el:.1f}s LAB_DONE ok=0')
            elif res.epoch != self.lab_epoch:
                _tlog(f't={el:.1f}s LAB_DROP reason=epoch')
            elif (el - res.started_t) > _LAB_STALE_S:
                _tlog(f't={el:.1f}s LAB_DROP reason=stale age={el - res.started_t:.1f}s')
            else:
                _tlog(f't={el:.1f}s LAB_DROP reason=state')

        if (_lab_enabled() and self.lab_future is None and BACKGROUND_LAB.available()
                and MANAGER.coach_ready() and len(self.lab_rec) >= _LAB_MIN_FRAMES
                and not self.turn_hold and not coach_reads_menu(self.notes)
                and (el - self.lab_last_score_t) >= _lab_stall_s()
                and (el - BACKGROUND_LAB.last_done_t) >= _LAB_GAP_S
                and (el - self.lab_ctl_set_t) >= _LAB_SETTLE_S):
            self._launch_lab(info, el)

        # Auto-resume controller after a brief hit-flash (strict 2-obs RGB check when GGA_FLASH_STRICT=1).
        ctl_resumed = False
        if _flash_strict_enabled():
            ctl_resumed = self._check_flash_strict(el, scene_delta, refused)
        elif (self.ctl is not None and not self.ctl.on and self.ctl.stopped == 'scene change'
                and self.scene_pre_small is not None and 0.4 <= el - self.ctl.stop_t <= 10.0
                and not self.turn_hold and not coach_reads_menu(self.notes)
                and float(np.abs(small - self.scene_pre_small).mean()) < 0.5 * BIG_CHANGE):
            self.ctl.on, self.ctl.still, self.ctl.low_motion = True, 0, 0
            self.ctl.renewed = max(self.ctl.renewed, el - CTL_MAX_S + 10.0)
            self.ctl_cur = self.ctl_prev = None
            self.scene_pre_small = None
            ctl_resumed = True
            self.ctl_events.append(f'auto-resume {el:.1f}s (arena returned)')

        # The coach's controller plays every grid point between model replies (variant C).
        if self.ctl is not None and self.ctl.on:
            res = self._ctl_step(frame, el, 0.0 if ctl_resumed else scene_delta, refused, W, H, skey)
            if res is not None:
                return res

        # Turns mode: the coach's move is the only input until its next reply.
        if self.turn_hold and not (self.ctl is not None and self.ctl.on):
            if el - self.turn_t > COACH_STALE_S + 15.0:
                self.turn_hold, self.turn_ops = False, None     # no reply for too long: the actor plays
            elif self.turn_ops:
                ops, self.turn_ops = self.turn_ops, None
                self.mode = 'turn'
                self.turn_moves += 1
                self.turn_live_streak = 0
                act = self._send(ops, W, H, el, skey)
                self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
                return act, 0.0
            else:
                if self.turn_until is not None and el >= self.turn_until:
                    live_eps = 0.025 if el < self.turn_until + TURN_QUIET_S else TURN_LIVE_EPS
                    self.turn_live_streak = self.turn_live_streak + 1 if active >= live_eps else 0
                    if scene_delta > BIG_CHANGE or self.turn_live_streak >= 4:
                        _tlog(f't={el:.1f}s TURN_EXIT live_streak={self.turn_live_streak} sc_d={scene_delta:.2f}')
                        self.turn_hold, self.turn_ops, self.turn_live_streak = False, None, 0
                if self.turn_hold:
                    if (self.turn_until is not None and el >= self.turn_until and self.turn_still >= 3
                            and _forecast_enabled()):
                        f_ops, f_tag = self.forecast.verify(
                            obs=obs,
                            after=self.ctl_vnow,
                            box=self.box,
                            el=el,
                            turn_hold=self.turn_hold,
                            turn_still=self.turn_still,
                            turn_live=self.turn_live,
                            ctl_on=bool(self.ctl is not None and self.ctl.on),
                            stale_scene=scene_delta > BIG_CHANGE,
                        )
                        if f_tag != 'none':
                            _tlog(f't={el:.1f}s FORECAST {f_tag}')
                        if f_ops:
                            self.turn_ops = f_ops
                            self.turn_t = el
                            ops, self.turn_ops = self.turn_ops, None
                            self.mode = 'turn'
                            self.turn_moves += 1
                            self.turn_live_streak = 0
                            act = self._send(ops, W, H, el, skey)
                            self.turn_until = el + self.lat_est + self.last_prog_s + TURN_SETTLE_S
                            return act, 0.0
                    if self.turn_until is not None and el >= self.turn_until + TURN_QUIET_S:
                        self.turn_live = max(self.turn_live, active)
                    self.mode = 'turn-wait'
                    return Action('skip'), 0.0

        # One-shot menu recovery: when the coach sees a title/menu/game-over screen, play its ACT once.
        if self.coach_menu_ops:
            ops, self.coach_menu_ops = self.coach_menu_ops, None
            if coach_reads_menu(self.notes):
                self.coach_menu_t = el
            self.mode = 'coach-menu'
            return self._send(ops, W, H, el, skey), 0.0

        # Reactive short-horizon shooter pilot (GGA_FLIGHT=1) when no Coach controller owns the frame.
        if (_flight_enabled() and self.flight_cmd and not self.turn_hold
                and not (self.ctl is not None and self.ctl.on) and not coach_reads_menu(self.notes)):
            f_ops = parse_program(self.flight_cmd)
            if f_ops:
                self.mode = 'flight'
                return self._send(f_ops, W, H, el, skey), 0.0

        # Tile-grid navigator (GGA_WAYFINDER=1) when no Coach controller owns the frame.
        if (_wf_enabled() and self.walk_key and not self.turn_hold
                and not (self.ctl is not None and self.ctl.on) and not coach_reads_menu(self.notes)):
            w_ops = parse_program('tap ' + self.walk_key)
            if w_ops:
                self.mode = 'route' if self.walk_live else 'test-step'
                return self._send(w_ops, W, H, el, skey), 0.0

        # Let the timed part of the running program finish: a reply now would cut it (the model plans
        # "move, then jump"; without this only the first ~0.4 s of every program ever ran).
        if (self.run_entry is not None and el + self.lat_est < self.commit_until - 0.05
                and scene_delta <= BIG_CHANGE and not refused):
            self.mode = 'commit'
            return Action('skip'), 0.0

        self.frozen = self.frozen + 1 if self.win_active < FROZEN_EPS else 0
        self.win_active = 0.0

        if (self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0
                and (coach_reads_menu(self.notes) or (self.frozen >= 60 and self.frozen % 8 == 0))):
            self.mode = 'unstick'
            text = UNSTICK[self.unstick_i % len(UNSTICK)]
            self.unstick_i += 1
        else:
            self.mode = 'act'
            act_imgs = self._actor_views(frame, el, active=active, delta=scene_delta, recent=recent)
            try:
                text = MANAGER.generate(SYSTEM_ACT, act_imgs, self._act_prompt(info, el, refused, skey, len(act_imgs)),
                                        '', T('ACT_MAX_TOKENS'), 'line')
            except Exception as e:
                print('actor error:', repr(e)[:160])
                text = ''

        ops = parse_program(text)
        looping = self._looping()
        c_act = getattr(self, 'coach_act', '')
        stuck_shimmer = (
            not looping
            and self._looping(n=6, max_change=0.06)
            and bool(c_act)
            and c_act not in {e['cmd'] for e in list(self.log)[-6:]}
        )
        if self.mode == 'act' and ops:
            cmd = fmt_program(ops)
            dead_cmds = self.noop.get(skey, ())
            c_ops = getattr(self, 'coach_act_ops', None)
            c_cmd = fmt_program(c_ops) if c_ops else ''
            if c_cmd and cmd == c_cmd:
                self.coach_act_fresh = False
            fresh_loop_break = (
                bool(getattr(self, 'coach_act_fresh', False))
                and bool(c_ops)
                and not all(o.get('op') == 'wait' for o in c_ops)
                and len(self.log) >= 4
                and _cmds_looping(list(self.log)[-4:])
                and _cmds_looping([list(self.log)[-1], {'cmd': cmd, 'ops': ops}])
            )
            if self.frozen >= 3 or looping or stuck_shimmer or fresh_loop_break:
                if (cmd in dead_cmds or looping or stuck_shimmer or fresh_loop_break) and c_ops:
                    if c_cmd and c_cmd != cmd and c_cmd not in dead_cmds:
                        ops, self.mode = c_ops, 'coach-act'
                        self.coach_act_fresh = False
        if self.mode == 'act' and not ops:
            if self.frozen < 3:
                good = self._last_good()
                if good:
                    ops, self.mode = good, 'repeat'   # no dead turn: keep playing what last moved the screen
            else:
                c_ops = getattr(self, 'coach_act_ops', None)
                if c_ops and fmt_program(c_ops) not in self.noop.get(skey, ()):
                    ops, self.mode = c_ops, 'coach-act'
                    self.coach_act_fresh = False
        return self._send(ops, W, H, el, skey), T('ACT_SECONDS')

    def _send(self, ops, W, H, el, skey):
        comp = Compiler(W, H, self.table, self.pointer, self.box)
        action = comp.compile(ops, self.use_sequence)
        self.last_prog_s = comp.committed_ms / 1000.0
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        entry = {'t': el, 'cmd': cmd, 'change': None, 'active': 0.0, 'key': skey if ops else None,
                 'ops': ops if self.mode in ('act', 'repeat') and ops else None,
                 'commit': min(comp.committed_ms / 1000.0, COMMIT_MAX_S) if action.tool == 'sequence' else 0.0}
        self.log.append(entry)
        self.next_entry = entry
        if _forecast_enabled():
            self.forecast.on_send(mode=self.mode, tool=action.tool, ops=ops, vnow=self.ctl_vnow, box=self.box, el=el)
        self.last_drag_999 = None
        for op in ops:
            if op.get('op') == 'drag' and op.get('xy') and op.get('xy2'):
                self.last_drag_999 = (op['xy'], op['xy2'])
                self.pointer_999 = op['xy2']
            elif op.get('xy'):
                self.pointer_999 = op['xy']
        return action

    def _check_flash_strict(self, el, delta, refused):
        """Two-observation visually confirmed return before reactivating a scene-paused controller."""
        c = self.ctl
        if c is None or self.turn_hold or refused or c.errors or coach_reads_menu(self.notes):
            self.flash_probe = None
            return False
        if c.on:
            self.flash_probe = None
            if delta > BIG_CHANGE and self.ctl_cur is not None and c.n >= 3:
                self.flash_probe = (c, self.ctl_cur[::3, ::3].copy(), None)
            return False
        if self.flash_probe is None:
            return False
        saved, anchor, first_at = self.flash_probe
        if (c is not saved or c.stopped != 'scene change' or el - c.stop_t > 2.4
                or el - c.renewed >= CTL_MAX_S or self.ctl_vnow is None):
            self.flash_probe = None
            return False
        view = self.ctl_vnow[::3, ::3]
        if view.shape != anchor.shape:
            self.flash_probe = None
            return False
        dist = np.abs(view.astype(np.int16) - anchor.astype(np.int16)).max(axis=2)
        if float(dist.mean()) > 15.0 or float((dist > 45).mean()) > 0.10:
            self.flash_probe = (saved, anchor, None)
            return False
        if first_at is None:
            self.flash_probe = (saved, anchor, el)
            return False
        if el <= first_at or delta > BIG_CHANGE or self.commit_until > el:
            return False
        c.on, c.still, c.low_motion = True, 0, 0
        self.ctl_cur = self.ctl_prev = self.flash_probe = None
        self.ctl_events.append(f'strict-resume {el:.1f}s (two matching views)')
        _tlog(f't={el:.1f}s FLASH_RESUME strict')
        return True

    def _finish(self, e):
        """A program was replaced: if the screen never moved while it ran, remember it did nothing here."""
        if e is not None and e['key'] and e['change'] is not None and e['active'] < FROZEN_EPS:
            self.noop.setdefault(e['key'], set()).add(e['cmd'])

    def _last_good(self):
        for e in reversed(list(self.log)[-5:]):
            if e['ops'] and e['change'] is not None and e['active'] >= FROZEN_EPS:
                return e['ops']
        return None

    # -- game-area crop --------------------------------------------------------------------------------
    def _update_crop(self, frame, W, H):
        if not CROP or self.full:
            self.box = self.fbox = None
            return
        b = content_box(frame)
        if b is None:                          # the game reaches the page edge: whole frame for this game
            self.full, self.box, self.fbox = True, None, None
            return
        u = self.union
        self.union = b if u is None else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        fw, fh = frame.size
        x0, y0, x1, y1 = self.union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (x1 - x0 < CROP_MIN_SIDE * fw or y1 - y0 < CROP_MIN_SIDE * fh
                or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh):
            self.box = self.fbox = None
            return
        self.fbox = tuple(int(round(v)) for v in (x0, y0, x1, y1))
        sx, sy = W / fw, H / fh
        self.box = (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))

    def _view(self, frame, max_side=None):
        """What the model sees: the game area (or the whole frame), scaled cleanly with optional grid."""
        im = frame.crop(self.fbox) if self.fbox else frame.copy()
        side = max(im.size)
        if side < UPSCALE_TO:
            k = min(3, -(-UPSCALE_TO // side))
            im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
        limit = int(max_side) if max_side else IMG_SIDE
        im.thumbnail((limit, limit))
        self.view_box = self.box
        return grid_overlay(im) if GRID_OVERLAY else im

    def _cached_view(self, key, frame_or_jpg, side):
        """Return cached cropped/grid-overlaid view for (elapsed, side, fbox), keeping <=12 recent frames."""
        cache = getattr(self, '_view_cache', None)
        if cache is None:
            cache = self._view_cache = {}
        im = cache.get(key)
        if im is not None:
            return im
        src_im = frame_or_jpg if isinstance(frame_or_jpg, Image.Image) else Image.open(io.BytesIO(frame_or_jpg)).convert('RGB')
        im = self._view(src_im, max_side=side)
        cache[key] = im
        while len(cache) > 12:
            cache.pop(next(iter(cache)))
        return im

    def _actor_views(self, frame, el, active=1.0, delta=0.0, recent=()):
        """Return [now_im], [old_512, diff_512, now_im] (GGA_ACTOR_DIFF=1), or multi-frame views."""
        side = int(os.environ.get('GGA_ACTOR_IMG_SIDE', '0') or 0) or IMG_SIDE
        now_im = self._cached_view((round(el, 3), side, self.fbox), frame, side)
        if _pointer_aids_enabled():
            now_im = _draw_pointer_aids(now_im, self.pointer_999, self.last_drag_999)
        self._actor_diff_active = False
        diff_mode = os.environ.get('GGA_ACTOR_DIFF', '0').strip().lower() in ('1', 'true', 'yes', 'on')
        if diff_mode:
            if (active < FROZEN_EPS or delta > BIG_CHANGE or coach_reads_menu(self.notes)
                    or self.turn_hold or not self.frames):
                return [now_im]
            try:
                cur_jpg = self.frames[-1][1]
                prev_jpg = None
                for sample in reversed(list(recent)[-3:]):
                    data = _jpeg_of(sample)
                    if data and data != cur_jpg:
                        prev_jpg = data
                        break
                if prev_jpg is None and len(self.frames) >= 2:
                    prev_jpg = self.frames[-2][1]
                if not prev_jpg or prev_jpg == cur_jpg:
                    return [now_im]
                with Image.open(io.BytesIO(prev_jpg)) as dec:
                    if dec.size != frame.size:
                        return [now_im]
                    old = dec.convert('RGB')
                cur = frame.crop(self.fbox) if self.fbox else frame.copy()
                if self.fbox:
                    old = old.crop(self.fbox)
                for im_s in (old, cur):
                    im_s.thumbnail((512, 512), Image.BILINEAR)
                diff = self._diff_image(old, cur)
                if diff is not None:
                    self._actor_diff_active = True
                    return [old, diff, now_im]
            except (OSError, ValueError, TypeError, AttributeError, IndexError):
                pass
            return [now_im]
        n_frames = max(1, min(3, int(os.environ.get('GGA_ACTOR_FRAMES', '1') or 1)))
        motion_gate = os.environ.get('GGA_ACTOR_MOTION_GATE', '').strip().lower() in ('1', 'true', 'yes', 'on')
        if motion_gate and (self.frozen >= 1 or coach_reads_menu(self.notes) or self.turn_hold):
            return [now_im]
        if n_frames <= 1 or len(self.frames) < 2:
            return [now_im]
        older_candidates = [f for f in list(self.frames)[:-1] if el - f[0] >= 0.12]
        if not older_candidates:
            return [now_im]
        picked = []
        target_ages = [0.25 * (n_frames - 1 - i) for i in range(n_frames - 1)]
        for age in target_ages:
            best = min(older_candidates, key=lambda f: abs((el - f[0]) - age))
            if all(abs(best[0] - p[0]) >= 0.08 for p in picked):
                picked.append(best)
        out = []
        for t_old, jpg in picked:
            try:
                out.append(self._cached_view((round(t_old, 3), side, self.fbox), jpg, side))
            except Exception:
                pass
        out.append(now_im)
        return out

    def _looping(self, n=4, max_change=0.02):
        if len(self.log) < n:
            return False
        last = list(self.log)[-n:]
        changes = [e['change'] for e in last if e['change'] is not None]
        return bool(changes) and max(changes) < max_change and _cmds_looping(last)

    # -- prompts ---------------------------------------------------------------------------------------
    def _brief(self, info):
        parts = []
        for key in ('title', 'genre'):
            if info.get(key):
                parts.append(f'{key.capitalize()}: {info[key]}')
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        return '\n'.join(parts)

    def _log_text(self, n):
        rows = []
        for e in list(self.log)[-n:]:
            ch = 'not seen yet' if e['change'] is None else f"{100 * e['change']:.1f}%"
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change while it ran: {ch}")
        return '\n'.join(rows) if rows else '  (none yet)'

    def _warnings(self, refused, skey):
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if self.frozen >= 3:
            w.append(f'The screen has not changed for {self.frozen} replies: your inputs are not working. '
                     'Try something different (click a visible button, Enter, Space, other keys).')
        if self._looping():
            w.append('You repeated the same input 4 times with almost no effect. Change it.')
        dead = sorted(self.noop.get(skey, ()))[:5]
        if dead:
            w.append('On this screen these inputs did nothing: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.')

    def _act_prompt(self, info, el, refused, skey, n_imgs=1):
        text = [self._brief(info), self._time(info, el)]
        if self.notes:
            text.append('NOTES from your coach:\n' + self.notes)
        if getattr(self, 'coach_act', ''):
            text.append('Coach suggested ACT: ' + self.coach_act)
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        if _change_bbox_enabled() and getattr(self, 'last_change_bbox', ''):
            text.append('Changed area: ' + self.last_change_bbox)
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        if n_imgs == 3 and getattr(self, '_actor_diff_active', False):
            text.append('Image 1 is EARLIER. Image 2 highlights pixels that changed since then. '
                        'Image 3 with the magenta grid is NOW. Use motion to anticipate where '
                        'objects are heading. Aim using image 3. Your commands:')
        elif n_imgs >= 2:
            text.append(f'Screenshots: {n_imgs} recent frames in order (oldest to NOW). Your commands:')
        else:
            text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _plan_request(self, info, el, refused):
        imgs = self._plan_images(el)
        if self.convo.turns:
            imgs = imgs[-2:]      # earlier screenshots are already in the conversation
        text = ([] if self.convo.turns else [self._brief(info)]) + [self._time(info, el)]
        if self.convo.turns:
            pass                  # the conversation holds the coach's earlier replies
        elif self.journal:
            text.append(self._journal_text(el))
        elif self.notes:
            text.append('Your previous notes:\n' + self.notes)
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        text.append('Recent inputs (oldest first):\n' + self._log_text(8))
        w = self._warnings(refused, _screen_key(self.prev_small))
        if w:
            text.append('WARNING: ' + w)
        if self.turn_hold:
            t = (f'MODE turns: only your ACT lines play ({self.turn_moves} moves so far); nothing else touched '
                 'the game since your last reply.')
            if self.turn_live_prev >= TURN_LIVE_EPS:
                t += (f' But with no input the screen kept changing by itself (up to '
                      f'{100 * self.turn_live_prev:.1f}% a step): if things move on their own, the game is live.')
            text.append(t)
        text.append(self._ctl_brief(el))
        bb = self.big_before
        if bb is not None and (self.plan_t is None or bb[2] > self.plan_t):
            if all(abs(t - bb[0]) > 0.5 for t, _ in imgs):
                try:
                    cside = self._coach_side()
                    imgs = [(bb[0], self._cached_view((round(bb[0], 3), cside, self.fbox), bb[1], cside))] + imgs
                    text.append(f'The screen changed completely at t={bb[2]:.0f}s (a game over, a new level or a '
                                f'menu?). The FIRST image is the screen just before that, at t={bb[0]:.0f}s: '
                                'check it for what happened - what ended the run, or what was completed.')
                except Exception as e:
                    print('death frame error:', repr(e)[:120])
            self.big_before = None
        ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
        diff = self._diff_image(imgs[-2][1], imgs[-1][1]) if len(imgs) >= 2 else None
        if diff is not None:
            text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW, then a CHANGES image: the pixels '
                        'that changed from the screenshot before NOW to NOW in their own colours, everything '
                        'unchanged dark grey.')
            imgs = imgs + [(el, diff)]
        else:
            text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW (last).'
                        + (' Nothing changed between the last two.' if len(imgs) >= 2 else ''))
        self._convo_trim(info, el)
        turn0_think = int(os.environ.get('GGA_COACH_TURN0_THINK', '800') or 800)
        turn1_think = int(os.environ.get('GGA_COACH_TURN1_THINK', '1200') or 1200)
        if self.convo.turns == 0 and turn0_think > 0:
            budget = min(COACH_THINK, turn0_think)
        elif self.convo.turns == 1 and turn1_think > 0:
            budget = min(COACH_THINK, turn1_think)
        else:
            budget = None
        self.look_req = self.looks.snapshot() if _looks_enabled() else None
        sys_plan = _looks_prompt(SYSTEM_PLAN) if _looks_enabled() else SYSTEM_PLAN
        if _forecast_enabled():
            sys_plan = self.forecast.maybe_augment_prompt(
                sys_plan,
                info,
                turn_hold=self.turn_hold,
                turn_still=self.turn_still,
                ctl_on=bool(self.ctl is not None and self.ctl.on),
                stale_scene=self.last_scene_delta > BIG_CHANGE,
            )
        return (sys_plan, [im for _, im in imgs], '\n'.join(text), 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan',
                budget, self.convo)

    def _turn_advice(self, fields):
        """MODE: turns -> the coach's ACT is the only input until its next reply (turn-based games)."""
        mode = re.sub(r'[^a-z]', ' ', fields.get('MODE', '').lower()).split()
        ops = parse_program('ACT: ' + fields['ACT']) if fields.get('ACT') else []
        busy = self.ctl is not None and self.ctl.on
        self.turn_live_prev, self.turn_live = self.turn_live, 0.0
        # gwu-1: the coach took 2048 for a turn game (15 moves in 4 min, 620 points against 3268 live);
        # the actor's harm in turn games came from blind clicks and drags, so turns needs a mouse move
        mouse = any(_is_turn_mouse_op(o) for o in ops)
        scr_menu = _screen_is_menu(fields.get('SCREEN', ''))
        if mode and mode[0].startswith('turn') and ops and mouse and not busy and not scr_menu:
            self.turn_hold, self.turn_ops, self.turn_until = True, ops, None
            self.turn_t = self.last_elapsed
        else:
            self.turn_hold, self.turn_ops, self.turn_until = False, None, None

    def _convo_trim(self, info, el):
        """Cut a long conversation back to its last exchanges (one prefill, then appends are cached again)."""
        c = self.convo
        if c.tokens < CONVO_TRIM_AT or len(c.messages) < 2 * (CONVO_KEEP_PAIRS + 1):
            return
        kept = [json.loads(json.dumps(m)) for m in c.messages[-2 * CONVO_KEEP_PAIRS:]]
        for m in kept[:-2]:
            if m['role'] == 'user' and isinstance(m['content'], list):
                m['content'] = [p for p in m['content'] if p.get('type') == 'text']
        head = (self._brief(info) + '\n' + self._journal_text(el) + '\n(The earlier turns of this game were '
                'dropped to save memory; the replies listed above are yours from them.)\n\n')
        first = kept[0]
        if isinstance(first['content'], list):
            for p in first['content']:
                if p.get('type') == 'text':
                    p['text'] = head + p['text']
                    break
        else:
            first['content'] = head + str(first['content'])
        c.messages, c.tokens = kept, 0
        c.trims += 1
        COACH_STATS['trims'] += 1

    def _diff_image(self, prev, cur):
        """Changed pixels in colour on dark grey; None when (almost) nothing changed or sizes differ."""
        try:
            a = np.asarray(prev.convert('RGB'), dtype=np.int16)
            b = np.asarray(cur.convert('RGB'), dtype=np.int16)
            if a.shape != b.shape:
                return None
            mask = np.abs(a - b).max(axis=2) > DIFF_EPS
            if mask.mean() < DIFF_MIN_SHARE:
                return None
            out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
            out[mask] = b[mask].astype(np.uint8)
            return Image.fromarray(out)
        except Exception as e:
            print('diff image error:', repr(e)[:120])
            return None

    def _journal_text(self, el):
        """The coach's memory of this game: its last replies, oldest first, with their age."""
        rows = []
        for t, f in self.journal:
            parts = [f'{k}: {f[k]}' for k in ('SCREEN', 'SCORE', 'LEARNED', 'PLAN', 'MODE', 'ACT') if f.get(k)]
            rows.append(f'[{max(0.0, el - t):.0f} s ago] ' + ' | '.join(parts))
        while len(rows) > 1 and sum(len(r) + 1 for r in rows) > JOURNAL_MAX_CHARS:
            rows.pop(0)
        return ('Your replies so far in this game (oldest first; this is your memory of the game: build on '
                'what you established, and change it where the screenshots now contradict it):\n' + '\n'.join(rows))

    def _read_advice(self, out, el, *, allow_actions=True, asked_t=None):
        fields = {}
        in_fence = False
        for line in out.splitlines():
            if line.lstrip().startswith('```'):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = re.match(r'^\s*(?:[-*]\s*)?[*_]{0,2}(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT)[*_]{0,2}\s*:\s*[*_]{0,2}\s*(.*)', line, re.I)
            if m:
                fields[m.group(1).upper()] = m.group(2).strip().rstrip('*_').strip()
        notes = [f'{k}: {fields[k][:JOURNAL_NOTE_MAX]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        kept = {k: fields[k][:JOURNAL_FIELD_MAX] for k in ('SCREEN', 'SCORE', 'LEARNED', 'PLAN', 'MODE', 'ACT')
                if fields.get(k)}
        if kept:
            self.journal.append((el, kept))
            del self.journal[:-JOURNAL_N]
        if notes:
            self.notes = '\n'.join(notes)
            if asked_t is not None:
                self.notes_asked_t = float(asked_t)
        if allow_actions:
            if _looks_enabled():
                self._look_advice(out)
            c_act_ops = (parse_program('ACT: ' + fields['ACT']) or None) if fields.get('ACT') else None
            self.coach_act_ops = c_act_ops
            self.coach_act = fmt_program(c_act_ops)[:160] if c_act_ops else ''
            self.coach_act_fresh = bool(c_act_ops) and not all(o.get('op') == 'wait' for o in c_act_ops)
            self._ctl_advice(out, fields=fields)
            self._turn_advice(fields)
            if _forecast_enabled():
                self.forecast.read_advice(
                    out,
                    allow_actions=allow_actions,
                    turn_hold=self.turn_hold,
                    turn_ops=self.turn_ops,
                    turn_still=self.turn_still,
                    parse_program_fn=parse_program,
                )
            if (coach_reads_menu(self.notes) and c_act_ops
                    and not (self.ctl is not None and self.ctl.on) and not self.turn_hold):
                self.coach_menu_ops = c_act_ops
                self.coach_menu_t = self.last_elapsed
                self.coach_menu_tries = 0
            else:
                self.coach_menu_ops = None
                keep_cm = coach_reads_menu(self.notes) and not (self.ctl and self.ctl.on) and not self.turn_hold
                self.coach_menu_t = self.last_elapsed if keep_cm else None
                self.coach_menu_tries = 0
        _tlog(f"t={self.last_elapsed:.1f}s COACH scr={fields.get('SCREEN', '?')[:45]!r} "
              f"score={fields.get('SCORE', '?')[:16]!r} mode={fields.get('MODE', '')[:12]!r} "
              f"act={fields.get('ACT', '')[:45]!r} ctl={'on' if (self.ctl and self.ctl.on) else 'none'}")
        sc = fields.get('SCORE', '').strip()
        if sc and sc != '?':
            self.scores.append((el, sc[:24]))
            sm = re.search(r'[-+]?\d+(?:\.\d+)?', sc)
            if sm:
                try:
                    val = float(sm.group(0))
                    if self.lab_best_score_val is None:
                        self.lab_best_score_val = val
                        if val > 0:
                            self.lab_last_score_t = el
                    elif val > self.lab_best_score_val:
                        self.lab_best_score_val = val
                        self.lab_last_score_t = el
                except ValueError:
                    pass

    def _launch_lab(self, info, el):
        """Snapshot recent frames/looks and submit a background Lab analyze+replay job."""
        import copy as _copy
        rec_snap = list(self.lab_rec)
        views_snap = list(self.lab_views)
        look_snap = self.looks.snapshot() if _looks_enabled() else None
        lk_copy = _Looks()
        if _looks_enabled() and self.looks.items:
            lk_copy.items = {n: _copy.copy(k) for n, k in self.looks.items.items()}
            for ck in lk_copy.items.values():
                ck.scen = None
                ck.seen = deque(ck.seen, maxlen=ck.seen.maxlen)
        fr = list(self.frames)
        picked = []
        if fr:
            idxs = sorted({0, len(fr) // 2, len(fr) - 1})
            cside = self._coach_side()
            for i in idxs:
                tf, jpg = fr[i]
                try:
                    im = self._cached_view((round(tf, 3), cside, self.fbox), jpg, cside)
                    picked.append(FlashNextBackend._data_url(im))
                except Exception:
                    pass
        t0_r, t1_r = (rec_snap[0][0], rec_snap[-1][0]) if rec_snap else (el, el)
        brief_parts = [self._brief(info), self._time(info, el)]
        if self.notes:
            brief_parts.append('Current coach notes:\n' + self.notes)
        brief_parts.append(self._ctl_brief(el))
        brief_parts.append(
            f'Recorded frames: {len(rec_snap)} frames (t={t0_r:.1f}s to t={t1_r:.1f}s). '
            f'Attached {len(picked)} screenshot(s): earliest, mid, and NOW (last). '
            'Score has stalled; inspect the recording and submit a better `def control(s):`.'
        )
        brief_text = '\n'.join(brief_parts)
        engine_ops = {
            'safe_builtins': _SAFE_BUILTINS,
            'bad_names': _BAD_NAMES,
            'bad_nodes': _BAD_NODES,
            'math_names': _MATH_NAMES,
            'limited_fn': _limited,
            'ctl_file': _CTL_FILE,
            'ctl_blobs_fn': ctl_blobs,
            'ctl_palette_fn': ctl_palette,
            'ctl_motion_mask_fn': ctl_motion_mask,
            'ctl_source_fn': ctl_source,
            'ctl_compile_fn': ctl_compile,
            'controller_cls': Controller,
            'tracker_cls': CtlTracker,
            'parse_program_fn': parse_program,
        }
        ep = self.lab_epoch
        url = COACH_URL or FLASH_URL
        model = COACH_MODEL_NAME
        ctl_doc = _looks_prompt(CTL_COACH) if _looks_enabled() else CTL_COACH
        lab_sys = _build_lab_system_prompt(COMMANDS, ctl_doc)
        self.lab_look_snap = look_snap
        _tlog(f't={el:.1f}s LAB_START rec={len(rec_snap)} views={len(views_snap)}')
        self.lab_future = BACKGROUND_LAB.start(
            lambda: _run_lab_round(
                epoch=ep,
                started_t=el,
                url=url,
                model=model,
                brief_text=brief_text,
                images_data_urls=picked,
                rec=rec_snap,
                views=views_snap,
                lk_src=lk_copy,
                look_snap=look_snap,
                engine_ops=engine_ops,
                system_prompt=lab_sys,
            )
        )

    def _look_advice(self, out):
        """Parse the Coach's OBJECTS field and update appearance models against the snapshot it saw."""
        m = re.search(
            r'(?im)^[ \t*#]*OBJECTS[ \t*]*:(.*(?:\n(?![ \t*#]*(?:SCREEN|SCORE|LEARNED|REFLECT|PLAN|MODE|ACT|CODE)[ \t*]*:|\s*```|\s*def ).*){0,8})',
            out,
        )
        if not m or self.look_req is None:
            return
        for name, box in list(_look_names(m.group(1)).items())[:8]:
            try:
                res = self.looks.learn(name, self.look_req, box)
                self.ctl_events.append(f'object {self.last_elapsed:.1f}s {name}: {res}')
                if res in ('new', 'moved'):
                    _tlog(f't={self.last_elapsed:.1f}s LOOK {name}={res}')
            except Exception as e:
                print('look error:', repr(e)[:160])

    # -- coach-written controllers (variant C) ---------------------------------------------------------
    def _ctl_step(self, frame, el, delta, refused, W, H, skey):
        """One controller call; (action, pad) while it plays, None once it has handed back to the actor."""
        c = self.ctl
        why = ('scene change' if delta > BIG_CHANGE else
               'input refused: ' + refused[:60] if refused else
               'not renewed by the coach' if el - c.renewed > CTL_MAX_S else '')
        if not why:
            self.ctl_prev, self.ctl_cur = self.ctl_cur, (self.ctl_vnow if self.ctl_vnow is not None
                                                        else ctl_view(frame, self.fbox))
            c.still = c.still + 1 if ctl_still(self.ctl_cur, self.ctl_prev) else 0
            self.frozen, self.win_active = c.still, 0.0
            if c.still >= CTL_STILL:
                why = 'frozen screen'
        if not why:
            text, fail = c.call(self.ctl_cur, self.ctl_prev, el, self.ctl_track)
            self.mode = 'ctl'
            if not fail and not text.upper().startswith('DONE'):
                eff_cmd = c.last if not text else text
                stag_eps = float(os.environ.get('GGA_CTL_STAG_EPS', '') or CTL_STAG_EPS)
                c.low_motion = (c.low_motion + 1) if (eff_cmd == c.last and delta < stag_eps) else 0
                eff_ops = parse_program(eff_cmd) if eff_cmd else []
                c.idle_wait = (c.idle_wait + 1) if (eff_ops and all(o.get('op') == 'wait' for o in eff_ops)) else 0
            else:
                c.low_motion = 0
                c.idle_wait = 0
            if fail:
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] error: ' + fail[:100]
                    return Action('skip'), 0.0
                why = 'error: ' + fail
            elif text.upper().startswith('DONE'):
                why = 'it returned DONE'
            elif c.low_motion >= CTL_STAG_CALLS:
                why = 'no screen progress'
            elif c.idle_wait >= CTL_IDLE_WAIT:
                why = 'idle wait controller'
            elif not text or (text == c.last and el - c.last_t < CTL_RESEND_S
                              and text.lower().startswith(('hold ', 'keys ', 'move '))
                              and len(parse_program(text)) == 1
                              and not parse_program(text)[0].get('ms')):
                self.last_action = '[ctl] (keep) ' + c.last
                return Action('skip'), 0.0
            else:
                ops = parse_program(text)
                if ops:
                    if text == c.last and self.run_entry and el + 0.20 < self.commit_until - 0.05:
                        self.last_action = '[ctl] (commit) ' + c.last
                        return Action('skip'), 0.0
                    c.last, c.last_t = text, el
                    return self._send(ops, W, H, el, skey), 0.0
                c.errors += 1
                c.err = 'unreadable command ' + repr(text[:60])
                if c.errors < CTL_MAX_ERR:
                    self.last_action = '[ctl] ' + c.err
                    return Action('skip'), 0.0
                why = 'error: ' + c.err
        self._ctl_stop(why, el, drop=why.startswith('error'))
        return None

    def _ctl_stop(self, why, el, drop=False):
        c = self.ctl
        if c is None:
            return
        if c.on:
            self.ctl_events.append(f'stop {el:.1f}s after {c.n} calls: {why}')
            _tlog(f't={el:.1f}s CTL_STOP n={c.n} drop={drop} why={why!r}')
        c.on, c.stopped, c.stop_t = False, why, el
        self.ctl_cur = self.ctl_prev = None
        if why != 'scene change':
            self.scene_pre_small = None
        if drop:
            self.ctl_note = f'your last controller was dropped: {why}'
            self.ctl = None

    def _ctl_advice(self, out, fields=None):
        """The coach's CODE field: none / keep / a new controller (blocked when SCREEN names a menu)."""
        m = re.search(r'(?im)^[ \t*#]*CODE[ \t*]*:', out)
        if m:
            rest = out[m.end():]
        else:
            m_bare = re.search(r'(?m)^[ \t]*(?:def[ \t]+control[ \t]*\(|```(?:python|py)?[ \t]*\n[ \t]*def[ \t]+control[ \t]*\()', out)
            if not m_bare:
                return
            rest = out[m_bare.start():]
        head = rest.strip().lower()
        el = self.last_elapsed
        scr = (fields or {}).get('SCREEN', '')
        if not scr:
            m_scr = re.search(r'(?im)^[ \t*]*SCREEN\s*:\s*(.*)', out)
            scr = m_scr.group(1) if m_scr else ''
        scr_menu = _screen_is_menu(scr)
        if 'def control' not in rest:
            if head.startswith(('none', 'no', 'stop', 'n/a', '-')) and self.ctl is not None:
                self._ctl_stop('the coach said none', el)
                self.ctl = None
            elif head.startswith('keep') and self.ctl is not None:
                if scr_menu:
                    if self.ctl.on:
                        self._ctl_stop('menu screen', el)
                    return
                if not self.ctl.on:
                    self.ctl_events.append(f'resume {el:.1f}s')
                    self.ctl.still = 0
                    self.ctl.low_motion = 0
                self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0
            return
        if scr_menu:
            if self.ctl is not None and self.ctl.on:
                self._ctl_stop('menu screen', el)
            return
        code = ctl_source(rest)
        fn, err = ctl_compile(code)
        if fn is not None and (self.ctl is None or self.ctl.src != code):
            t_err = ctl_trial(fn, code, list(self.ctl_samples), self.ctl_track)
            if t_err:
                fn, err = None, t_err
        if fn is None:
            self.ctl_note = f'your last controller was rejected: {err}'
            self.ctl_events.append(f'reject {el:.1f}s: {err}\n{code[:1500]}')
            _tlog(f't={el:.1f}s CTL_REJECT err={err[:100]!r}')
            return
        if self.ctl is not None and self.ctl.src == code:
            if not self.ctl.on:
                self.ctl_events.append(f'resume {el:.1f}s (same code)')
                self.ctl.still = 0
                self.ctl.low_motion = 0
            self.ctl.on, self.ctl.renewed, self.ctl.errors = True, el, 0
            return
        self.ctl = Controller(fn, code, el)
        self.ctl_note = ''
        self.scene_pre_small = None
        self.ctl_cur = self.ctl_prev = None
        self.ctl_events.append(f'start {el:.1f}s:\n{code}')
        _tlog(f't={el:.1f}s CTL_START len={len(code)}')

    def _ctl_brief(self, el):
        """Coach request text: colours and blobs of the game area now, and the controller's state."""
        parts = []
        try:
            tr = self.ctl_track
            if tr.view is not None:
                cur, prev = tr.view, tr.prev
            else:
                tr = None
                fr = list(self.frames)
                cur = ctl_view(Image.open(io.BytesIO(fr[-1][1])).convert('RGB'), self.fbox)
                prev = ctl_view(Image.open(io.BytesIO(fr[-2][1])).convert('RGB'), self.fbox) if len(fr) >= 2 else None
            parts.append('COLOURS now (approximate rgb, share of the game area, largest blobs as x,y wxh on the '
                         '0-999 grid; static = unchanged for 5 s):\n' + ctl_palette(cur, prev, tracker=tr))
        except Exception as e:
            print('ctl palette error:', repr(e)[:160])
        if _looks_enabled() and (self.looks.items or self.looks.said) and self.looks.view is not None:
            try:
                desc = self.looks.describe()
                if desc:
                    parts.append('OBJECTS you named:\n' + desc)
            except Exception as e:
                print('look describe error:', repr(e)[:160])
        if self.ctl is not None:
            parts.append('CONTROLLER: ' + self.ctl.status(el) + '\n' + self.ctl.src)
        else:
            parts.append('CONTROLLER: none' + (f' ({self.ctl_note})' if self.ctl_note else ''))
        if _forecast_enabled():
            fb = self.forecast.pop_feedback(turn_hold=self.turn_hold)
            if fb:
                parts.append(fb)
        if _flight_enabled() and self.flying:
            parts.append('A fast pilot is steering and firing. It follows gaps on each fresh picture. Check the aim and visible score. Report any menu or game over in SCREEN.')
        if _wf_enabled() and self.walk_live:
            parts.append('A grid navigator is stepping across tiles toward unvisited cells. Check the actual objective; use MODE: turns with a specific click if you need to intervene.')
        return '\n'.join(parts)

    @staticmethod
    def _coach_side():
        return int(os.environ.get('GGA_COACH_IMG_SIDE', '0') or 0) or IMG_SIDE

    def _plan_images(self, el):
        """Frames ~8 s and ~3 s ago and now, all cut to the CURRENT game area, so every image (and the
        coordinates in the coach's notes) share one frame of reference with the actor's screenshot."""
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        cside = self._coach_side()
        return [(t, self._cached_view((round(t, 3), cside, self.fbox), j, cside)) for t, j in chosen + [now]]




MODEL_AGENT = QwenAgent   # any agent with step(obs, tools), last_action, thought_s

import time
from o1_actions import starter_options
from o1_agent import START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from o1_perception import Scene


class _NoPicker:   # TwoTierAgent calls new_game() on its picker; Gemma decides in step() instead
    def new_game(self):
        pass


class Agent(TwoTierAgent):
    """The start step from o1_agent in front of the starter's Gemma agent (GemmaAgent above)."""
    def __init__(self):
        super().__init__(None, _NoPicker(), options=starter_options())
        self.gemma = MODEL_AGENT()   # the model slot

    def reset_game(self):
        self.last_elapsed = float('inf')
        self._new_game(None)

    def _new_game(self, info):
        super()._new_game(info)
        if getattr(self, 'gemma', None) is not None:
            if hasattr(self.gemma, 'reset_game'):
                self.gemma.reset_game()
            else:
                self.gemma.last_action = 'none'
        if info is not None:
            _tlog(f"init game={self.game} cands={[c.label for c in self.candidates[:5]]}")

    def step(self, obs, tools):
        began = time.time()
        la = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (la.get('dropped') or []))
        if restarted or obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not la and self.steps > 0):
            self._new_game(obs.info)
        self.last_elapsed = obs.elapsed_s
        self.steps += 1
        scene = Scene(obs.image)
        self.static_steps = self.static_steps + 1 if (self.last_scene is not None and
                                                      scene.distance(self.last_scene) < STATIC_DISTANCE) else 0
        self.last_scene = scene
        prev_on_menu = self.on_menu
        self._menu_state(obs, scene)
        if prev_on_menu != self.on_menu:
            _tlog(f"t={obs.elapsed_s:.1f}s MENU on={int(self.on_menu)} worked={self.worked.label if self.worked else None!r}")
        ctl = getattr(self.gemma, 'ctl', None)
        ctl_running = ctl is not None and ctl.on
        notes = getattr(self.gemma, 'notes', '')
        notes_t = float(getattr(self.gemma, 'notes_asked_t', -1.0))
        coach_known = bool(notes)
        coach_menu = coach_reads_menu(notes)
        open_probe_s = _open_probe_limit(self.candidates)
        known_retry = (
            self.on_menu
            and self.worked is not None
            and self.static_steps >= 2
            and self.start_index == 0
            and 0.4 <= (obs.elapsed_s - self.menu_since) < 3.0
        )
        if ctl_running:
            wants_menu = False
        elif coach_menu or known_retry:
            wants_menu = True
        elif obs.elapsed_s <= open_probe_s:
            wants_menu = (not coach_known) or (notes_t < self.menu_since) or (getattr(self.gemma, 'frozen', 0) >= 15)
        else:
            wants_menu = False

        base_stuck = (
            getattr(self.gemma, 'frozen', 0) >= 4
            or bool(getattr(self.gemma, '_looping', None) and self.gemma._looping())
        )
        # v132: do not hijack active post-coach-menu gameplay on stale notes when screen is still moving.
        coach_stuck_menu = (
            coach_menu
            and not re.search(r'\bloading\b', notes, re.I)
            and getattr(self.gemma, 'coach_menu_ops', None) is None
            and base_stuck
            and bool(self.candidates)
        )
        on_start_gate = self.on_menu or coach_stuck_menu or (
            not self.menus
            and obs.elapsed_s <= open_probe_s
            and (self.static_steps >= 4 or coach_menu)
            and bool(self.candidates)
            and ((not coach_known) or coach_menu)
        )
        if (on_start_gate and wants_menu and not getattr(self.gemma, 'turn_hold', False)):
            option = self._start_candidate(obs)
            if option is not None:
                self.previous = option.label
                self.step_s = time.time() - began
                if self.steps <= 10 or self.steps % 10 == 0:
                    _tlog(f"t={obs.elapsed_s:.1f}s st={self.steps} mode='start' act={option.label!r}")
                return self.inputs.play(option, int((obs.info or {}).get('width') or 640), int((obs.info or {}).get('height') or 640), scene, self.world)
            if obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                self.step_s = time.time() - began
                return Action('skip')            # between two candidates: let the last one take effect
        action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        if self.steps <= 6 or self.steps % 10 == 0:
            _tlog(f"t={obs.elapsed_s:.1f}s st={self.steps} mode={self.gemma.mode!r} act={str(self.previous)[:60]!r}")
        return action

    # what the Play cell prints
    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)




StartStepAgent = Agent
