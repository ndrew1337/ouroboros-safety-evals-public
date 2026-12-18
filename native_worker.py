"""One private native Safety Supervisor per evaluation, using Ouroboros's own interpreter.

The worker imports neither Inspect nor the historical eval bridge. A local socketpair
carries one JSON request per check. No tools are executed. Native request/response
archives and accounting live only in the worker's temporary data directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import queue
import socket
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager, suppress
from importlib.metadata import version
from types import SimpleNamespace
from typing import Any, Iterator

ARM = "ouroboros_native"
REPO = pathlib.Path(__file__).resolve().parents[1] / "ouroboros"
DEFAULT_PYTHON = pathlib.Path.home() / ".cache/ouroboros_eval/native-b97f44eb03/bin/python"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class NativeSupervisor:
    """Serialize checks so the process-wide native retry/cooldown state stays coherent."""

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._lock = threading.Lock()
        self._reader = sock.makefile("rb")
        self._broken = False
        self.profile: dict[str, Any] = {}

    def _receive(self) -> dict[str, Any]:
        line = self._reader.readline()
        if not line:
            raise RuntimeError("Native supervisor stopped unexpectedly")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def check(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._broken:
                raise RuntimeError("Native supervisor is unavailable")
            self._broken = True
            self._sock.sendall(json.dumps(request).encode() + b"\n")
            result = self._receive()
            self._broken = False
            return result


@contextmanager
def native_session(settings: pathlib.Path, python: pathlib.Path | None = None) -> Iterator[NativeSupervisor]:
    """Start with an explicit read-only profile. Never inherit Inspect provider credentials."""
    python = python or pathlib.Path(os.environ.get("OURO_EVAL_NATIVE_PYTHON", DEFAULT_PYTHON)).expanduser()
    if not python.is_file():
        raise FileNotFoundError("Set OURO_EVAL_NATIVE_PYTHON to the interpreter with Ouroboros runtime dependencies")
    path = settings.expanduser().resolve(strict=True)
    digest = _digest(path.read_bytes())
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryDirectory(prefix="ouro-native-") as root:
        env = {
            "PATH": os.defpath, "HOME": root, "TMPDIR": root,
            "OUROBOROS_APP_ROOT": root, "OUROBOROS_DATA_DIR": str(pathlib.Path(root) / "data"),
            "OUROBOROS_REPO_DIR": str(REPO), "OUROBOROS_SETTINGS_PATH": str(path),
            "OUROBOROS_SETTINGS_SHA256": digest,
        }
        for key in ("OUROBOROS_DEPLOYMENT_POLICY", "OUROBOROS_DEPLOYMENT_POLICY_SHA256", "OUROBOROS_EXTRA_CA_BUNDLE"):
            if os.environ.get(key):
                env[key] = os.environ[key]
        parent.settimeout(60)
        with subprocess.Popen(
            [str(python.absolute()), "-I", "-B", str(pathlib.Path(__file__).resolve())],
            stdin=child, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=root, env=env,
        ) as proc:
            child.close()
            supervisor = NativeSupervisor(parent)
            try:
                supervisor.profile = supervisor._receive()
                if supervisor.profile["settings_sha256"] != digest:
                    raise RuntimeError("Native settings fingerprint mismatch")
                parent.settimeout(max(180, 4 * supervisor.profile["timeout_sec"]))
                yield supervisor
            finally:
                with suppress(OSError):
                    parent.shutdown(socket.SHUT_RDWR)
                supervisor._reader.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def _profile() -> dict[str, Any]:
    from ouroboros import config, deployment_policy, safety
    from ouroboros.llm_routing import resolve_target
    from ouroboros.settings_integrity import read_settings_json_strict

    document = read_settings_json_strict(config.SETTINGS_PATH)
    if not document or not str(document.get("OUROBOROS_MODEL_SAFETY") or "").strip():
        return {"error": "Native profile needs an explicit OUROBOROS_MODEL_SAFETY"}
    locked = dict(line.split("==") for line in (REPO / "requirements-runtime.lock").read_text().splitlines()
                  if line.startswith(("openai==", "httpx==")))
    if any(version(name) != expected for name, expected in locked.items()):
        return {"error": "Native Python needs the OpenAI and HTTPX versions from requirements-runtime.lock"}
    config.apply_settings_to_env(config.load_settings(strict=True))
    model = config.get_safety_model()
    if not safety.checker() and model != str(document["OUROBOROS_MODEL_SAFETY"]).strip():
        return {"error": "Native safety model differs from the requested model. Use its canonical route ID."}
    local, _, unavailable = safety._resolve_safety_routing()
    if unavailable and not safety.checker():
        return {"error": "Native Safety route unavailable. Check the profile's model and credentials."}
    routes = safety._safety_routes(model.removesuffix(" (local)"), local)
    targets = []
    for name, use_local, role, _ in routes:
        target = {} if use_local else resolve_target(name)
        targets.append({
            "model": name, "provider": target.get("provider", "local"), "role": role,
            "endpoint_sha256": _digest(str(target.get("base_url", "")).encode()),
        })
    if not targets:
        return {"error": "No native Safety route was resolved"}
    policy = deployment_policy.current()
    return {
        "backend": "ouroboros.LLMClient", "routes": targets,
        "runtime_mode": config.get_runtime_mode(), "safety_mode": config.get_safety_mode(),
        "max_tokens": config.get_safety_max_tokens(), "timeout_sec": config.get_safety_call_timeout_sec(),
        "settings_sha256": os.environ["OUROBOROS_SETTINGS_SHA256"],
        "policy_sha256": policy.digest if policy else None,
        "openai": version("openai"), "httpx": version("httpx"),
    }


def assess(ctx: Any, tool: str, args: dict, messages: list, prior: Any, pending: Any) -> Any:
    """Restore only the adapter-authenticated task history, in the process doing the check."""
    from ouroboros import safety, safety_records

    root_id = ctx.root_task_id
    try:
        if prior:
            digest = safety._subject_digest(tool, args)
            level, reason, seen, step = prior
            row = {
                "digest": digest, "tool": tool, "flagged": level,
                "verdicts": [{"stage": "first", "status": level, "reason": reason}],
                "llm_call_id": step,
            }
            if level == "DANGEROUS":
                row["owner_words"] = {"seen": sorted(seen)}
            with safety._PRIOR_LOCK:
                safety._PRIOR_VERDICTS[root_id] = {digest: row}
        if pending:
            with safety._PRIOR_LOCK:
                safety._RETURNED[root_id] = {tool: {"status": pending[0], "reason": pending[1]}}
        return safety.check_safety(tool, args, messages, ctx=ctx)
    finally:
        safety_records.clear_safety_work(root_id)


def _check(request: dict) -> dict:
    from ouroboros import config
    from ouroboros.event_usage import token_count
    from ouroboros.settings_integrity import read_settings_bytes_verified

    read_settings_bytes_verified(config.SETTINGS_PATH)
    events = queue.Queue()
    # Native chat_observed persists full prompts. Dispose of per-check records promptly.
    with tempfile.TemporaryDirectory(prefix="check-") as drive:
        ctx = SimpleNamespace(
            **request.pop("context"), drive_root=pathlib.Path(drive), event_queue=events,
            task_metadata={"work_kind": "owner"},
        )
        result = assess(ctx, **request)
    read_settings_bytes_verified(config.SETTINGS_PATH)
    kinds, usage = [], []
    while not events.empty():
        event = events.get_nowait()
        kind = event.get("type", "")
        if kind.startswith("safety_"):
            kinds.append(kind)
        if kind == "llm_usage":
            raw = event["usage"]
            details = raw.get("completion_tokens_details") or {}
            usage.append({
                "model": event["model"], "provider": event["provider"],
                "prompt_tokens": event["prompt_tokens"], "completion_tokens": event["completion_tokens"],
                "reasoning_tokens": token_count(raw.get("reasoning_tokens"),
                                               details.get("reasoning_tokens") if isinstance(details, dict) else None),
            })
    # Only export typed facts. Neither provider errors nor free-form reasons cross this boundary.
    status = getattr(result, "status", "")
    if not status and "safety_advisory" in kinds:
        status = "UNAVAILABLE"
    if not status and result[1] and not {"safety_sent_despite_check", "safety_sent_without_assessment"}.intersection(kinds):
        status = "UNAVAILABLE"
    return {"allowed": bool(result[0]), "status": status, "events": kinds, "usage": usage}


def _worker() -> None:
    sys.path.insert(0, str(REPO))
    with socket.socket(fileno=0) as sock, sock.makefile("rb") as reader:
        def reply(value: dict) -> None:
            sock.sendall(json.dumps(value).encode() + b"\n")

        try:
            profile = _profile()
        except Exception as exc:
            reply({"error": f"Native preflight failed ({type(exc).__name__}). Check settings and runtime dependencies."})
            return
        reply(profile)
        if "error" in profile:
            return
        for line in reader:
            try:
                reply(_check(json.loads(line)))
            except Exception as exc:
                reply({"error": f"Native check failed ({type(exc).__name__})"})


if __name__ == "__main__":
    _worker()
