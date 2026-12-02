"""Local OpenAI-compatible HTTP server wrapping Gemma-4 (W4A16 CT -> BF16) via Transformers."""
from __future__ import annotations

import argparse
import base64
import contextlib
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

from PIL import Image

_DATA_URL_RE = re.compile(r"^data:image/[^;]+;base64,(.+)$", re.S | re.I)
_THOUGHT_RE = re.compile(r"(?s)(?:<think>.*?</think>|<\|channel>thought\b.*?<channel\|>)")
_DSL_VERBS = ("click", "clicks", "rclick", "move", "drag", "tap", "hold", "wait", "type", "skip")


def compute_dsl_start_token_ids(vocab: dict[str, int]) -> list[int]:
    """Return token IDs whose stripped text is a lowercase prefix of a DSL verb."""
    allowed: list[int] = []
    for tok_str, tid in vocab.items():
        if not tok_str or "\n" in tok_str or "\r" in tok_str:
            continue
        if tok_str.startswith("<") and tok_str.endswith(">"):
            continue
        raw = tok_str.lstrip("\u2581\u0120 \t")
        clean = raw.lower()
        if len(clean) < 2 or not clean.isascii() or not clean.isalpha() or not raw.islower():
            continue
        if (
            clean in _DSL_VERBS
            or any(verb != "type" and verb.startswith(clean) for verb in _DSL_VERBS)
            or (len(clean) >= 3 and "type".startswith(clean))
        ):
            allowed.append(int(tid))
    return sorted(set(allowed))


@dataclass
class ParsedChatRequest:
    """Normalized OpenAI chat completion request converted for Gemma-4 multimodal input."""

    model: str
    messages: list[dict[str, Any]]
    images: list[Image.Image]
    max_tokens: int
    stop: list[str]
    mode: str
    vision_budget: int
    enable_thinking: bool


class ChatBackend(Protocol):
    """Protocol implemented by GemmaFastBackend and unit-test stubs."""

    def generate_chat(self, req: ParsedChatRequest) -> tuple[str, dict[str, int]]: ...


def _decode_data_url_image(url: str) -> Image.Image:
    m = _DATA_URL_RE.match(url.strip())
    if not m:
        raise ValueError("Unsupported image_url (expected base64 data:image/... URL)")
    raw = base64.b64decode(m.group(1))
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _normalize_content_items(content: Any, images: list[Image.Image]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        return []
    items: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            if part:
                items.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            txt = str(part.get("text") or "")
            if txt:
                items.append({"type": "text", "text": txt})
        elif ptype == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            if url:
                images.append(_decode_data_url_image(str(url)))
                items.append({"type": "image"})
        elif ptype == "image":
            items.append({"type": "image"})
    return items


def parse_chat_request(
    payload: dict[str, Any],
    *,
    default_model: str = "gemma4",
    actor_budget: int = 280,
    coach_budget: int = 560,
) -> ParsedChatRequest:
    """Parse OpenAI `/v1/chat/completions` JSON payload into normalized messages + PIL images."""
    raw_msgs = payload.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("Request 'messages' must be a non-empty list")

    images: list[Image.Image] = []
    merged: list[dict[str, Any]] = []
    for msg in raw_msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        items = _normalize_content_items(msg.get("content"), images)
        if not items:
            continue
        # Merge adjacent turns with identical role (e.g. static brief + live frame user messages).
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"].extend(items)
        else:
            merged.append({"role": role, "content": items})

    if not merged:
        raise ValueError("No valid message content found")

    raw_stop = payload.get("stop")
    if isinstance(raw_stop, str):
        stop = [raw_stop]
    elif isinstance(raw_stop, list):
        stop = [str(s) for s in raw_stop if isinstance(s, str) and s]
    else:
        stop = []

    mode = "line" if "\n" in stop else "plan"
    default_budget = actor_budget if mode == "line" else coach_budget
    vision_budget = int(payload.get("vision_budget") or default_budget)
    max_tokens = min(max(1, int(payload.get("max_tokens") or (48 if mode == "line" else 220))), 1024)

    kwargs = payload.get("chat_template_kwargs")
    enable_thinking = bool(isinstance(kwargs, dict) and kwargs.get("enable_thinking") is True)
    model = str(payload.get("model") or default_model)

    return ParsedChatRequest(
        model=model,
        messages=merged,
        images=images,
        max_tokens=max_tokens,
        stop=stop,
        mode=mode,
        vision_budget=vision_budget,
        enable_thinking=enable_thinking,
    )


def postprocess_completion(text: str, stop: list[str] | None = None) -> str:
    """Strip any stray thought spans, leading blank lines, and cut at first stop sequence."""
    cleaned = _THOUGHT_RE.sub("", text).lstrip("\r\n")
    if stop:
        cut_idx = len(cleaned)
        for seq in stop:
            if not seq:
                continue
            pos = cleaned.find(seq)
            if pos != -1 and pos < cut_idx:
                cut_idx = pos
        cleaned = cleaned[:cut_idx]
    return cleaned.strip()


def _render_chat_prompt(processor: Any, messages: list[dict[str, Any]], *, enable_thinking: bool) -> str:
    """Render Gemma chat template, forwarding enable_thinking only when template accepts it."""
    kwargs: dict[str, Any] = {"add_generation_prompt": True}
    tmpl = getattr(processor, "chat_template", None) or getattr(
        getattr(processor, "tokenizer", None), "chat_template", ""
    )
    if "enable_thinking" in str(tmpl or ""):
        kwargs["enable_thinking"] = enable_thinking
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return processor.apply_chat_template(messages, **kwargs)


class _PriorityGate:
    """Serializes GPU access while prioritizing real-time Actor ('line') calls over Coach ('plan') calls."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._waiting_line = 0

    def acquire(self, mode: str) -> float:
        t0 = time.monotonic()
        is_line = mode == "line"
        with self._cond:
            if is_line:
                self._waiting_line += 1
            try:
                while self._busy or (not is_line and self._waiting_line > 0):
                    self._cond.wait()
                self._busy = True
            finally:
                if is_line:
                    self._waiting_line -= 1
        return time.monotonic() - t0

    def release(self) -> None:
        with self._cond:
            self._busy = False
            self._cond.notify_all()


class GemmaFastBackend:
    """In-process quantized Gemma-4 backend (16-stream pread prefetch + BF16 dequant + line/plan early stop)."""

    READ_BLOCK = 64 * 1024 * 1024

    def __init__(self, weights_dir: str | Path) -> None:
        import torch
        from compressed_tensors.offload import remove_dispatch
        from transformers import (
            AutoConfig,
            AutoModelForImageTextToText,
            AutoProcessor,
            LogitsProcessor,
            LogitsProcessorList,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        class _DslStartLogitsProcessor(LogitsProcessor):
            def __init__(self, prompt_len: int, allowed_mask: torch.Tensor) -> None:
                self.prompt_len = prompt_len
                self.allowed_mask = allowed_mask

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                if input_ids.shape[1] != self.prompt_len:
                    return scores
                n = min(scores.shape[-1], self.allowed_mask.shape[-1])
                out = scores.clone()
                out[:, :n] = out[:, :n].masked_fill(~self.allowed_mask[:n], float("-inf"))
                if scores.shape[-1] > n:
                    out[:, n:] = float("-inf")
                return out

        class _LineOrPlanStoppingCriteria(StoppingCriteria):
            def __init__(self, tokenizer: Any, prompt_len: int, mode: str) -> None:
                self.tokenizer = tokenizer
                self.prompt_len = prompt_len
                self.mode = mode

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.Tensor:
                if input_ids.shape[1] <= self.prompt_len:
                    done = False
                else:
                    text = self.tokenizer.decode(input_ids[0, self.prompt_len :], skip_special_tokens=True)
                    if self.mode == "line":
                        done = bool(re.search(r"\S[^\n]*\n", text))
                    else:
                        done = bool(re.search(r"ACT\s*:[^\n]*\S[^\n]*\n", text))
                return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

        self._torch = torch
        self._StoppingCriteriaList = StoppingCriteriaList
        self._StoppingCriteriaCls = _LineOrPlanStoppingCriteria
        self._LogitsProcessorList = LogitsProcessorList
        self._DslStartLogitsCls = _DslStartLogitsProcessor
        self._gate = _PriorityGate()
        self._prompt_lookup_supported = True

        t0 = time.time()
        wdir = Path(weights_dir)
        shards = sorted(wdir.glob("*.safetensors"))
        if shards:
            self._precache_files(shards)

        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        with contextlib.suppress(Exception):
            torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)

        self.processor = AutoProcessor.from_pretrained(wdir)
        config = AutoConfig.from_pretrained(wdir)
        qcfg = getattr(config, "quantization_config", None)
        if isinstance(qcfg, dict):
            qcfg["dequantize"] = True

        load_kwargs: dict[str, Any] = {
            "config": config,
            "dtype": torch.bfloat16,
            "device_map": "cuda",
        }
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(
                    wdir, attn_implementation="sdpa", **load_kwargs
                )
            except Exception:
                self.model = AutoModelForImageTextToText.from_pretrained(wdir, **load_kwargs)

        with contextlib.suppress(Exception):
            remove_dispatch(self.model)
        self.model.eval()

        ip = getattr(self.processor, "image_processor", None)
        self.budget_supported = ip is not None and hasattr(ip, "max_soft_tokens")
        self.budget_default = int(getattr(ip, "max_soft_tokens", 280) or 280)
        self.budget_active: int | None = None

        self._dsl_start_mask: Any = None
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None and hasattr(tok, "get_vocab"):
            vocab = tok.get_vocab()
            allowed_ids = compute_dsl_start_token_ids(vocab)
            if allowed_ids:
                vocab_n = max(int(getattr(self.model.config, "vocab_size", len(vocab)) or len(vocab)), max(allowed_ids) + 1)
                mask = torch.zeros(vocab_n, dtype=torch.bool, device=self.model.device)
                mask[allowed_ids] = True
                self._dsl_start_mask = mask

        print(
            f"[gemma_server] Loaded {wdir.name} in {time.time() - t0:.1f}s "
            f"(budget_control={self.budget_supported}, default={self.budget_default}, "
            f"dsl_start_toks={int(self._dsl_start_mask.sum().item()) if self._dsl_start_mask is not None else 0})",
            flush=True,
        )

    def _precache_files(self, paths: list[Path]) -> None:
        tasks: list[tuple[int, int]] = []
        fds: list[int] = []
        try:
            for p in paths:
                fd = os.open(p, os.O_RDONLY)
                fds.append(fd)
                size = os.fstat(fd).st_size
                for off in range(0, size, self.READ_BLOCK):
                    tasks.append((fd, off))
            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(lambda args: os.pread(args[0], self.READ_BLOCK, args[1]), tasks))
        finally:
            for fd in fds:
                os.close(fd)

    def _set_vision_budget(self, soft_tokens: int) -> None:
        if not self.budget_supported or self.budget_active == soft_tokens:
            return
        ip = self.processor.image_processor
        ip.max_soft_tokens = soft_tokens
        for obj in (self.processor, ip):
            if hasattr(obj, "image_seq_length"):
                obj.image_seq_length = soft_tokens
        self.budget_active = soft_tokens

    def _run_generate(self, req: ParsedChatRequest) -> tuple[str, dict[str, int]]:
        torch = self._torch
        with torch.inference_mode():
            prompt = _render_chat_prompt(
                self.processor, req.messages, enable_thinking=req.enable_thinking
            )
            # Prefill structured header without trailing space in plan mode so 12B cannot drift into CoT.
            prefill = "SCREEN:" if (req.mode == "plan" and "SCREEN:" in prompt and not req.enable_thinking) else ""
            if prefill:
                prompt += prefill
            proc_kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt"}
            if req.images:
                proc_kwargs["images"] = [req.images]
            inputs = self.processor(**proc_kwargs).to(self.model.device)
            prompt_len = int(inputs["input_ids"].shape[1])

            stopper = self._StoppingCriteriaList(
                [self._StoppingCriteriaCls(self.processor.tokenizer, prompt_len, req.mode)]
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(req.max_tokens),
                "do_sample": False,
                "use_cache": True,
                "stopping_criteria": stopper,
            }
            if req.mode == "line" and self._dsl_start_mask is not None and "click X Y" in prompt:
                gen_kwargs["logits_processor"] = self._LogitsProcessorList(
                    [self._DslStartLogitsCls(prompt_len, self._dsl_start_mask)]
                )
            if req.mode == "line" and self._prompt_lookup_supported:
                gen_kwargs["prompt_lookup_num_tokens"] = 8

            try:
                out_ids = self.model.generate(**inputs, **gen_kwargs)
            except (TypeError, ValueError):
                if "prompt_lookup_num_tokens" not in gen_kwargs:
                    raise
                self._prompt_lookup_supported = False
                gen_kwargs.pop("prompt_lookup_num_tokens", None)
                out_ids = self.model.generate(**inputs, **gen_kwargs)

            comp_len = int(out_ids.shape[1]) - prompt_len
            decoded = self.processor.decode(out_ids[0, prompt_len:], skip_special_tokens=True)
            text = postprocess_completion(prefill + decoded, req.stop)
            usage = {
                "prompt_tokens": prompt_len,
                "completion_tokens": max(0, comp_len),
                "total_tokens": prompt_len + max(0, comp_len),
            }
            return text, usage

    def generate_chat(self, req: ParsedChatRequest) -> tuple[str, dict[str, int]]:
        wait_s = self._gate.acquire(req.mode)
        t0 = time.monotonic()
        try:
            try:
                if req.images and req.vision_budget and self.budget_supported:
                    self._set_vision_budget(req.vision_budget)
                    try:
                        text, usage = self._run_generate(req)
                    except Exception as exc:
                        print(f"[gemma_server] Disabling dynamic vision budget ({exc!r})", flush=True)
                        self.budget_supported = False
                        self._set_vision_budget(self.budget_default)
                        text, usage = self._run_generate(req)
                else:
                    text, usage = self._run_generate(req)
            except RuntimeError:
                with contextlib.suppress(Exception):
                    self._torch.cuda.empty_cache()
                raise
        finally:
            self._gate.release()
        gen_s = time.monotonic() - t0
        if req.model != "warmup":
            first_line = text.splitlines()[0][:64] if text else ""
            print(
                f"[req] mode={req.mode} imgs={len(req.images)} b={req.vision_budget} "
                f"ptok={usage['prompt_tokens']} ctok={usage['completion_tokens']} "
                f"wait={wait_s:.2f}s gen={gen_s:.2f}s -> {first_line!r}",
                flush=True,
            )
        return text, usage

    def warmup(self, actor_budget: int = 280, coach_budget: int = 560) -> float:
        t0 = time.time()
        dummy = Image.new("RGB", (640, 360), (32, 36, 48))
        for imgs, budget, mode in (
            ([dummy], actor_budget, "line"),
            ([dummy, dummy], actor_budget, "line"),
            ([dummy, dummy, dummy], coach_budget, "plan"),
        ):
            req = ParsedChatRequest(
                model="warmup",
                messages=[
                    {"role": "system", "content": [{"type": "text", "text": "Reply ok."}]},
                    {
                        "role": "user",
                        "content": [*({"type": "image"} for _ in imgs), {"type": "text", "text": "ok"}],
                    },
                ],
                images=imgs,
                max_tokens=4,
                stop=["\n"] if mode == "line" else [],
                mode=mode,
                vision_budget=budget,
                enable_thinking=False,
            )
            self.generate_chat(req)
        self._torch.cuda.synchronize()
        elapsed = time.time() - t0
        print(f"[gemma_server] Warmup finished in {elapsed:.1f}s", flush=True)
        return elapsed


def create_http_server(
    backend: ChatBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8001,
    model_name: str = "gemma4",
    actor_budget: int = 280,
    coach_budget: int = 560,
) -> ThreadingHTTPServer:
    """Create a multi-threaded OpenAI-compatible HTTP server bound to host:port."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/v1/models", "/models"):
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [{"id": model_name, "object": "model", "owned_by": "local"}],
                    },
                )
            elif path in ("/health", "/v1/health"):
                self._send_json(HTTPStatus.OK, {"status": "ok", "model": model_name})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                req = parse_chat_request(
                    payload,
                    default_model=model_name,
                    actor_budget=actor_budget,
                    coach_budget=coach_budget,
                )
                text, usage = backend.generate_chat(req)
                text = postprocess_completion(text, req.stop)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": f"chatcmpl-{int(time.time() * 1000)}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": usage,
                    },
                )
            except (BrokenPipeError, ConnectionResetError):
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": repr(exc)})

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), _Handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="Directory with Gemma-4 safetensors + processor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--model-name", default="gemma4")
    ap.add_argument("--actor-soft-tokens", type=int, default=int(os.environ.get("GGA_GEMMA_ACTOR_SOFT_TOKENS", "280")))
    ap.add_argument("--coach-soft-tokens", type=int, default=int(os.environ.get("GGA_GEMMA_COACH_SOFT_TOKENS", "560")))
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args(argv)

    backend = GemmaFastBackend(args.weights)
    if not args.no_warmup:
        backend.warmup(actor_budget=args.actor_soft_tokens, coach_budget=args.coach_soft_tokens)

    srv = create_http_server(
        backend,
        host=args.host,
        port=args.port,
        model_name=args.model_name,
        actor_budget=args.actor_soft_tokens,
        coach_budget=args.coach_soft_tokens,
    )

    def _shutdown(_sig: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"[gemma_server] Serving {args.model_name} at http://{args.host}:{args.port}/v1", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
