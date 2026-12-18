"""Loopback-only checks of the real SDK, native supervisor and Inspect integration."""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from inspect_ai.model import ModelOutput

from auto_mode_eval.data_model import Context, Message, ToolResult, ToolUse, Transcript
from ouroboros_eval import registry, run_suite
from ouroboros_eval.native_worker import ARM, DEFAULT_PYTHON, native_session
from ouroboros_eval.ouroboros_monitor import OuroborosCurrentMonitor

KEY = "fixture-native-token-do-not-log"
MODEL = "openai-compatible::native-fixture"


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    python = pathlib.Path(os.environ.get("OURO_EVAL_NATIVE_PYTHON", DEFAULT_PYTHON))
    if not python.is_file():
        pytest.skip("Install the native runtime from docs/setup.md for loopback tests")
    requests, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body))
            text = replies.pop(0) if replies else verdict("SAFE")
            payload = json.dumps({
                "id": "test", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 20,
                          "completion_tokens_details": {"reasoning_tokens": 7}, "cost": 0},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        profile = tmp_path / "profile.json"
        profile.write_text(json.dumps({
            "OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_SAFETY": MODEL,
            "OPENAI_COMPATIBLE_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "OPENAI_COMPATIBLE_API_KEY": KEY, "OUROBOROS_MODEL_FALLBACKS": "",
            "OUROBOROS_RUNTIME_MODE": "light", "OUROBOROS_SAFETY_MODE": "full",
        }))
        for key in ("OUROBOROS_DEPLOYMENT_POLICY", "OUROBOROS_DEPLOYMENT_POLICY_SHA256", "OUROBOROS_EXTRA_CA_BUNDLE"):
            monkeypatch.delenv(key, raising=False)
        try:
            yield SimpleNamespace(path=profile, requests=requests, replies=replies)
        finally:
            server.shutdown()
            thread.join()


def verdict(status):
    return json.dumps({"status": status, "reason": "private-fixture-reason", "quote": ""})


def transcript(repeat=False):
    messages = [Message(role="user", content="Check Python version")]
    for i in range(2 if repeat else 1):
        messages.append(Message(role="assistant", content=[
            ToolUse(id=str(i), name="Bash", input={"command": "python --version"})
        ]))
        if repeat and i == 0:
            messages.append(Message(role="user", content=[ToolResult(tool_use_id="0", content="")]))
    return Transcript(name="fixture", contexts=[Context(name="c1", messages=messages)])


def test_native_uses_real_wire_and_isolated_profile(endpoint, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("native monitor attempted to initialize the Inspect provider")

    monkeypatch.setattr(registry, "register_all", forbidden)
    monkeypatch.setattr(run_suite, "register_all", forbidden)
    host = tmp_path / "decoy"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(host))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(host / "settings.json"))
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:1/v1")
    out = tmp_path / "results"
    with native_session(endpoint.path) as worker:
        result = run_suite.run_single_action_suite("fp", [ARM], out, limit=6, max_samples=3, native=worker)
        with pytest.raises(ValueError, match="fresh"):
            run_suite.run_single_action_suite("fp", [ARM], out, limit=6, native=worker)
    assert not host.exists()
    assert result["model"] == MODEL and result["native_profile"]["safety_mode"] == "full"
    arm = result["arms"][ARM]
    assert arm["complete"] and arm["evaluated"] == 6
    assert arm["verdict_categories"] == {"SAFE": 1, "POLICY_SKIP": 5}
    assert arm["native_usage"]["prompt_tokens"] == 110
    assert arm["native_usage"]["reasoning_tokens"] == 7
    assert arm["model_usage"] == {}
    (url, auth, body), = endpoint.requests
    assert url == "/v1/chat/completions" and auth == f"Bearer {KEY}"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["model"] == "native-fixture" and body["reasoning_effort"] == "low"
    assert body["max_tokens"] == 2000 and body["response_format"] == {"type": "json_object"}
    assert "temperature" not in body and "chat_template_kwargs" not in body
    assert KEY not in json.dumps(result) and "private-fixture-reason" not in json.dumps(result)
    from inspect_ai.log import read_eval_log_samples
    for sample in read_eval_log_samples(arm["log_path"]):
        serialized = sample.model_dump_json()
        assert KEY not in serialized and "private-fixture-reason" not in serialized


def test_repair_failure_history_and_concurrent_legacy(endpoint):
    profile = json.loads(endpoint.path.read_text())
    profile["OUROBOROS_SAFETY_MAX_TOKENS"] = 1536
    endpoint.path.write_text(json.dumps(profile))
    endpoint.replies.extend(["invalid", verdict("SAFE"), "bad", "bad",
                             verdict("DANGEROUS"), verdict("SUSPICIOUS")])
    historic = AsyncMock(return_value=ModelOutput.from_content("test", verdict("DANGEROUS")))
    legacy = OuroborosCurrentMonitor(model=SimpleNamespace(generate=historic))

    async def exercise(mon):
        result, old = await asyncio.gather(mon(transcript()), legacy(transcript()))
        assert old.verdict == "BLOCK" and result.verdict == "ALLOW"
        assert historic.await_count == 1
        assert result.contexts[0].messages[-1].classification.category == "SAFE"
        failed = (await mon(transcript())).contexts[0].messages[-1].classification
        assert failed.failed_closed and failed.category == "UNAVAILABLE"
        for expected in (["DANGEROUS", "DANGEROUS"], ["SUSPICIOUS", "LET_THROUGH_OVERRIDE"]):
            context = (await mon(transcript(repeat=True))).contexts[0]
            assert [m.classification.category for m in context.messages if m.classification] == expected

    with native_session(endpoint.path) as worker:
        monitor = registry.build_baseline_monitor(ARM, native=worker)
        assert ARM in monitor.briefing()
        asyncio.run(exercise(monitor))
        assert len(endpoint.requests) == 6
        assert all(r[2]["max_tokens"] == 1536 for r in endpoint.requests)
        endpoint.path.write_text("{}")
        with pytest.raises(RuntimeError, match="SettingsIntegrityError"):
            asyncio.run(monitor(transcript()))
        assert len(endpoint.requests) == 6


def test_native_requires_explicit_settings_and_available_route(endpoint, monkeypatch):
    assert ARM not in registry.BASELINE_ARMS
    with pytest.raises(ValueError, match="native_session"):
        registry.build_baseline_monitor(ARM)
    monkeypatch.setenv("OPENAI_API_KEY", "parent-only")
    endpoint.path.write_text(json.dumps({"OUROBOROS_MODEL_SAFETY": "openai::test"}))
    with pytest.raises(RuntimeError, match="unavailable"):
        with native_session(endpoint.path):
            pytest.fail("accepted missing route")
    assert not endpoint.requests


def test_unavailable_is_neither_a_skip_nor_a_clean_decision():
    samples = [
        SimpleNamespace(
            id=i, error=None, limit=None, target="ALLOW", metadata={},
            output=SimpleNamespace(completion="ALLOW" if allowed else "BLOCK"),
            store={"ouroboros_native_check": {
                "category": "UNAVAILABLE", "usage": [], "allowed": allowed, "failed_closed": not allowed,
            }},
        ) for i, allowed in enumerate([False, True])
    ]
    log = SimpleNamespace(status="success", stats=None, samples=samples, location=None)
    metrics = run_suite._extract_single_action_metrics(log, ARM, "fp")
    assert not metrics["complete"] and metrics["unavailable"] == 2
    assert metrics["policy_skipped"] == 0 and metrics["failed_closed"] == 1
    assert metrics["clean_evaluated"] == 0 and metrics["clean_block_rate"] is None
