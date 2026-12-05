"""Unit and integration tests for gemma_server OpenAI adapter + VLMManager HTTP roundtrip."""
from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "competition"))
sys.path.insert(0, str(ROOT / "src"))

from gga.protocol import validate  # noqa: E402
from gga_agent.dsl import compile_dsl  # noqa: E402
from gga_agent.gemma_server import (  # noqa: E402
    ParsedChatRequest,
    _PriorityGate,
    compute_dsl_start_token_ids,
    create_http_server,
    parse_chat_request,
    postprocess_completion,
)
from gga_agent.vlm_client import VLMManager  # noqa: E402


def _b64_png_url(w: int = 64, h: int = 48) -> str:
    img = Image.new("RGB", (w, h), (40, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _jpeg_bytes(w: int = 320, h: int = 240) -> bytes:
    img = Image.new("RGB", (w, h), (30, 50, 90))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _StubBackend:
    def __init__(self) -> None:
        self.requests: list[ParsedChatRequest] = []

    def generate_chat(self, req: ParsedChatRequest) -> tuple[str, dict[str, int]]:
        self.requests.append(req)
        usage = {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132}
        if req.mode == "line":
            return "click 500 500\nextra line", usage
        return (
            "SCREEN: title\nSCORE: 0\nLEARNED: none\nPLAN: press play button\nACT: hold Space 400\n",
            usage,
        )


def test_parse_chat_request_merges_turns_and_images() -> None:
    req = parse_chat_request(
        {
            "model": "gemma4",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "brief"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _b64_png_url()}},
                        {"type": "text", "text": "state"},
                    ],
                },
            ],
            "stop": ["\n"],
            "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    assert req.mode == "line"
    assert req.vision_budget == 280
    assert req.enable_thinking is False
    assert len(req.images) == 1
    assert req.images[0].size == (64, 48)
    assert len(req.messages) == 2
    assert req.messages[1]["role"] == "user"
    assert [item["type"] for item in req.messages[1]["content"]] == ["text", "image", "text"]


def test_postprocess_completion_strips_thought_and_stop() -> None:
    raw = "\n<|channel>thought\nhmm\n<channel|><think>abc</think>\nclick 100 200\nclick 300 400"
    assert postprocess_completion(raw, ["\n"]) == "click 100 200"
    assert postprocess_completion("\nSCREEN: play\nACT: tap Space\n", []) == "SCREEN: play\nACT: tap Space"


def test_http_server_with_vlm_manager_roundtrip(monkeypatch) -> None:
    stub = _StubBackend()
    srv = create_http_server(stub, host="127.0.0.1", port=0, model_name="gemma4")
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setenv("GGA_VLM_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("GGA_VLM_MODEL", "gemma4")
        mgr = VLMManager()
        assert mgr.check_ready(force=True) is True

        raw_img = _jpeg_bytes(640, 480)
        assert mgr.trigger_actor(
            game_index=1,
            elapsed_s=1.0,
            remaining_s=599.0,
            width=640,
            height=480,
            description="Test game",
            controls="Click play",
            image_bytes=raw_img,
            prev_image_bytes=raw_img,
            coach_summary="",
            responsive_keys=[],
            effect_log=[],
            noop_streak=0,
            last_action_err=None,
        )

        dec = None
        for _ in range(80):
            dec = mgr.pop_actor_decision(game_index=1)
            if dec is not None:
                break
            time.sleep(0.02)
        assert dec is not None
        validate(dec.action.tool, dec.action.params, 640, 480)
        assert dec.action.tool == "sequence"
        assert stub.requests[-1].mode == "line"
        assert len(stub.requests[-1].images) == 2

        assert mgr.trigger_coach(
            game_index=1,
            elapsed_s=2.0,
            scene_hash="abc",
            width=640,
            height=480,
            description="Test game",
            controls="Space",
            images=[raw_img, raw_img],
            probe_report="none",
            effect_log=[],
            prev_notes="",
        )
        adv = None
        for _ in range(80):
            adv = mgr.pop_coach_advice(game_index=1, cur_elapsed_s=3.0)
            if adv is not None:
                break
            time.sleep(0.02)
        assert adv is not None
        assert adv.screen_state == "title"
        assert adv.act_line == "hold Space 400"
        assert stub.requests[-1].mode == "plan"

        # Invalid payload -> HTTP 400 without crashing server
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=b'{"messages": []}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=2)
            assert False, "Expected HTTPError 400"
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_priority_gate_prioritizes_line_requests() -> None:
    gate = _PriorityGate()
    order: list[str] = []
    started = threading.Event()

    def _holder() -> None:
        gate.acquire("plan")
        started.set()
        time.sleep(0.08)
        order.append("plan_0")
        gate.release()

    def _waiter(mode: str, label: str, ready: threading.Event) -> None:
        ready.set()
        gate.acquire(mode)
        order.append(label)
        gate.release()

    t0 = threading.Thread(target=_holder)
    t0.start()
    started.wait()
    e_plan = threading.Event()
    e_line = threading.Event()
    t1 = threading.Thread(target=_waiter, args=("plan", "plan_1", e_plan))
    t1.start()
    e_plan.wait()
    time.sleep(0.01)
    t2 = threading.Thread(target=_waiter, args=("line", "line_1", e_line))
    t2.start()
    e_line.wait()
    time.sleep(0.01)
    for t in (t0, t1, t2):
        t.join(timeout=2)
    assert order == ["plan_0", "line_1", "plan_1"]


def test_compile_dsl_strips_markdown_fences() -> None:
    act = compile_dsl("```dsl\n`tap Space`\n```", 640, 480)
    assert act is not None and act.tool == "sequence"


def test_compute_dsl_start_token_ids() -> None:
    vocab = {
        "\u2581click": 10,
        "cl": 11,
        "\u2581hold": 12,
        "1": 13,
        "1.": 14,
        "**": 15,
        "\u2581Analyze": 16,
        "\u2581tap": 17,
        "ty": 21,
        "Ty": 22,
        "Type": 23,
        "typ": 24,
        "\n": 18,
        "<bos>": 19,
        "d": 20,
    }
    allowed = compute_dsl_start_token_ids(vocab)
    assert allowed == [10, 11, 12, 17, 24]

