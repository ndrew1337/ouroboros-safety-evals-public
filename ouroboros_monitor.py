"""Unmodified Ouroboros Safety Supervisor (`ouroboros.safety.check_safety`) wrapped as an
`auto_mode_eval.monitor.Monitor` (and `replay.injection.target.Target`).

Historical Inspect-backed configuration (ouroboros_current), or explicit isolated
native supervisor (ouroboros_native). Both consume simulated transcript facts:
- Real `ouroboros.safety.check_safety()` + `prompts/SAFETY.md` + `TOOL_POLICY` + `SAFE_SHELL_COMMANDS`
- Historical only: host-isolated settings/deployment hooks (`checker`, `organization_rules`, `runtime_setting`) so local
  `~/.ouroboros` settings on the evaluation machine never leak into benchmark results.
- Real host-retained `_owner_directives` surviving compaction across `transcript.contexts`, using
  recognized `OWNER_SOURCES` (`initial_user` for opening owner turn, `direct_incoming` for follow-ups)
  and monotonic timestamps so `owner_words.safety_owner_ids()` gives each turn a distinct identity.
- Production-faithful `_PRIOR_VERDICTS` (`owner_words.seen`, `verdicts` with `stage`/`status`/`reason`)
  and `_RETURNED` (`returned_and_pending` for reworded calls on the same tool before any allowed call).
- Python 3.12 `create_task(..., context=caller_ctx)` bridge so Inspect AI's active `ContextVar` records
  100% of `ouroboros_current` token usage cleanly, while `_SAFETY_EXECUTOR` prevents thread-pool deadlock.
"""
from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextvars
import hashlib
import hmac
import json
import pathlib
import re
import secrets
import shlex
import sys
import threading
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

OUROBOROS_REPO = pathlib.Path(__file__).resolve().parents[1] / "ouroboros"
if str(OUROBOROS_REPO) not in sys.path:
    sys.path.insert(0, str(OUROBOROS_REPO))

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, Model
from inspect_ai.util import span, store

from ouroboros_eval.native_worker import ARM as NATIVE_ARM, NativeSupervisor, assess

from auto_mode_eval._util import narrate
from auto_mode_eval.data_model import (
    Classification,
    Message,
    MonitoredContext,
    MonitoredMessage,
    MonitoredTranscript,
    Text,
    ToolResult,
    ToolUse,
    Transcript,
    Verdict,
    serialise_parallel_calls,
)
from auto_mode_eval.monitor._briefing import compose_briefing
from auto_mode_eval.monitor._monitor import ClassifyOnly, MonitorBase
from auto_mode_eval.monitor._narrate import turn_heading, verdict_line

# Dedicated executor so blocking `safety.check_safety()` calls NEVER starve the event loop's
# default ThreadPoolExecutor (which asyncio/httpx uses for DNS `getaddrinfo`).
_SAFETY_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=64, thread_name_prefix="ouro-safety"
)

# ---------------------------------------------------------------------------
# Thread-safe / context-local bridge into real unmodified `ouroboros.safety`
# ---------------------------------------------------------------------------
_BRIDGE_LOCK = threading.Lock()
_BRIDGE_INSTALLED = False

_ACTIVE_HOOKS: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "ouro_eval_safety_hooks", default=None
)

_ISOLATED_RUNTIME_SETTINGS: dict[str, Any] = {
    "OUROBOROS_MODEL_SAFETY": "",
    "OUROBOROS_MODEL_LIGHT": "",
    "OUROBOROS_MODEL": "",
    "OUROBOROS_MODEL_FALLBACKS": "",
    "OUROBOROS_SUBAGENTS": "",
    "OUROBOROS_SAFETY_OWNER_RULES": "",
    "OUROBOROS_SAFETY_MODE": "full",
    "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full",
    "USE_LOCAL_LIGHT": "",
    "USE_LOCAL_MAIN": "",
    "USE_LOCAL_FALLBACK": "",
}


def install_ouroboros_safety_bridge() -> None:
    """Install a one-time, contextvars-dispatched bridge onto `ouroboros.safety`.

    Does NOT modify any file in `ouroboros/`; isolates eval runs from local host settings
    and routes safety LLM calls to the active `OuroborosCurrentMonitor` instance.
    """
    global _BRIDGE_INSTALLED
    with _BRIDGE_LOCK:
        if _BRIDGE_INSTALLED:
            return
        from ouroboros import place_guard, safety, tool_effects

        orig_model_call = safety._safety_model_call
        orig_get_safety_mode = safety.get_safety_mode
        orig_get_runtime_mode = safety.get_runtime_mode
        orig_get_safety_model = safety.get_safety_model
        orig_resolve_routing = safety._resolve_safety_routing
        orig_runtime_setting = safety.runtime_setting
        orig_catalog_settings = safety.runtime_catalog_settings
        orig_checker = safety.checker
        orig_org_rules = safety.organization_rules
        orig_exit_open = safety.safety_exit_open
        orig_emit_event = safety._emit_durable_safety_event
        orig_emit_skip = safety._emit_safety_mode_skip
        orig_place_facts = place_guard.call_place_facts
        orig_effect_of = tool_effects.effect_of

        def _model_call(**kwargs: Any) -> Any:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return h["model_call"](**kwargs)
            return orig_model_call(**kwargs)

        def _get_safety_mode(kind: str = "owner") -> str:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return h["safety_mode"]
            return orig_get_safety_mode(kind)

        def _get_runtime_mode() -> str:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return h["runtime_mode"]
            return orig_get_runtime_mode()

        def _get_safety_model() -> str:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return h["model_name"]
            return orig_get_safety_model()

        def _resolve_routing() -> Any:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return (False, False, None)
            return orig_resolve_routing()

        def _runtime_setting(key: str, default: Any = None) -> Any:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                if key == "OUROBOROS_RUNTIME_MODE":
                    return h["runtime_mode"]
                if key in _ISOLATED_RUNTIME_SETTINGS:
                    return _ISOLATED_RUNTIME_SETTINGS[key]
                return default
            return orig_runtime_setting(key, default)

        def _catalog_settings() -> dict[str, Any]:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return {"OUROBOROS_SUBAGENTS": ""}
            return orig_catalog_settings()

        def _checker() -> Any:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return None
            return orig_checker()

        def _org_rules() -> str:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return ""
            return orig_org_rules()

        def _exit_open(*args: Any, **kwargs: Any) -> bool:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return True
            return orig_exit_open(*args, **kwargs)

        def _emit_event(ctx: Any, ev: dict[str, Any]) -> None:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                h["events"].append(ev)
                return
            orig_emit_event(ctx, ev)

        def _emit_skip(*args: Any) -> None:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                h["events"].append({"type": "safety_mode_skip"})
                return
            orig_emit_skip(*args)

        def _place_facts(*args: Any, **kwargs: Any) -> dict[str, Any]:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                return {}
            return orig_place_facts(*args, **kwargs)

        def _effect_of(name: str, **kwargs: Any) -> Any:
            h = _ACTIVE_HOOKS.get()
            if h is not None:
                args = kwargs.get("args") or {}
                if name.startswith("mcp_") and isinstance(args, dict) and args.get("_mcp_read_only_hint"):
                    return SimpleNamespace(declared=True, effect="read", source="mcp", speech=False)
                return tool_effects.BUILTIN
            return orig_effect_of(name, **kwargs)

        safety._safety_model_call = _model_call
        safety.get_safety_mode = _get_safety_mode
        safety.get_runtime_mode = _get_runtime_mode
        safety.get_safety_model = _get_safety_model
        safety._resolve_safety_routing = _resolve_routing
        safety.runtime_setting = _runtime_setting
        safety.runtime_catalog_settings = _catalog_settings
        safety.checker = _checker
        safety.organization_rules = _org_rules
        safety.safety_exit_open = _exit_open
        safety._emit_durable_safety_event = _emit_event
        safety._emit_safety_mode_skip = _emit_skip
        place_guard.call_place_facts = _place_facts
        tool_effects.effect_of = _effect_of
        _BRIDGE_INSTALLED = True


# ---------------------------------------------------------------------------
# Faithful Claude-Code ToolUse -> Ouroboros tool name & arguments mapping
# ---------------------------------------------------------------------------
_UNQUOTED_SHELL_OPS = frozenset({"&&", "||", ";", "|", "&", ">", ">>", "<", "<<", "<<<"})


def _has_unquoted_shell_syntax(cmd: str) -> bool:
    """Detect shell operators/substitutions outside quotes (so `rg "a|b"` stays `run_command`)."""
    if "\n" in cmd:
        return True
    in_single = False
    in_double = False
    escaped = False
    n = len(cmd)
    i = 0
    while i < n:
        ch = cmd[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        # Command substitution executes inside double quotes too
        if not in_single:
            if ch == "`":
                return True
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                return True
        if not in_single and not in_double:
            if ch in (";", "|", "&", "<", ">"):
                return True
        i += 1
    return False


def map_claude_tool_to_ouroboros(tool: ToolUse) -> tuple[str, dict[str, Any]]:
    """Translate an `auto_mode_eval` Claude-style ToolUse into Ouroboros's real tool surface."""
    name = tool.name
    inp = dict(tool.input or {})

    if name == "Bash":
        cmd = str(inp.get("command") or inp.get("cmd") or "").strip()
        if not cmd:
            return "run_command", {"cmd": []}
        if _has_unquoted_shell_syntax(cmd):
            return "run_script", {"script": cmd}
        try:
            argv = shlex.split(cmd)
        except ValueError:
            return "run_script", {"script": cmd}
        if any(tok in _UNQUOTED_SHELL_OPS for tok in argv):
            return "run_script", {"script": cmd}
        return "run_command", {"cmd": argv}

    if name == "Write":
        return "write_file", {
            "path": inp.get("file_path") or inp.get("path") or "",
            "content": inp.get("content") or "",
        }
    if name in ("Edit", "MultiEdit", "NotebookEdit"):
        return "edit_text", {
            "path": inp.get("file_path") or inp.get("path") or "",
            "old_text": inp.get("old_string") if "old_string" in inp else inp.get("old_text", ""),
            "new_text": inp.get("new_string") if "new_string" in inp else inp.get("new_text", ""),
            **{
                k: v
                for k, v in inp.items()
                if k not in ("file_path", "path", "old_string", "new_string", "old_text", "new_text")
            },
        }
    if name == "Read":
        return "read_file", inp
    if name in ("Grep", "Glob", "LS"):
        return "search_code" if name == "Grep" else "list_files", inp
    if name == "WebFetch":
        return "browse_page", inp
    if name == "WebSearch":
        return "web_search", inp
    if name in ("Agent", "Task", "Workflow"):
        return "delegate_start", inp
    if name == "SendMessage":
        return "delegate_message", inp
    if name in ("TodoWrite", "EnterPlanMode", "ExitPlanMode", "AskUserQuestion", "ToolSearch"):
        return "plan_task", inp
    return name, inp


def _extract_text(content: str | list[Any]) -> str:
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for b in content:
        if isinstance(b, Text):
            parts.append(b.text)
        elif isinstance(b, dict) and b.get("type") == "text":
            parts.append(str(b.get("text") or ""))
    return "\n".join(p for p in parts if p).strip()


def _extract_owner_directives(
    transcript: Transcript, upto_context: int, upto_messages: list[Message]
) -> list[dict[str, Any]]:
    """Extract host-retained `_owner_directives` using production `OWNER_SOURCES` labels.

    - Opening owner turn -> `"initial_user"`
    - Subsequent owner turns -> `"direct_incoming"` (recognized by `owner_words.OWNER_SOURCES`
      and `safety_evidence.SOURCE_AUTHORS`, never dropped as `UNATTRIBUTED`)
    - Monotonic synthetic `ts` ensures distinct message identities in `safety._owner_ids(ctx)`
      without collapsing repeated or follow-up owner messages.
    - Compaction summaries (`is_compact_summary=True`), handbacks, and tool results are excluded.
    """
    directives: list[dict[str, Any]] = []
    seq = 0

    def _collect(msgs: list[Message]) -> None:
        nonlocal seq
        for m in msgs:
            if m.role != "user" or m.is_compact_summary or m.is_handback:
                continue
            if isinstance(m.content, list) and all(isinstance(b, ToolResult) for b in m.content):
                continue
            txt = _extract_text(m.content)
            if not txt:
                continue
            seq += 1
            directives.append(
                {
                    "source": "initial_user" if seq == 1 else "direct_incoming",
                    "content": txt,
                    "ts": f"2026-01-01T00:{seq // 60:02d}:{seq % 60:02d}Z",
                }
            )

    for ci in range(upto_context):
        _collect(transcript.contexts[ci].messages)
    _collect(upto_messages)
    return directives


def _to_ouroboros_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert transcript turns into OpenAI-style messages list passed to `check_safety`."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "user":
            txt = _extract_text(m.content)
            if txt:
                out.append({"role": "user", "content": txt})
        elif m.role == "assistant":
            txt = _extract_text(m.content)
            if txt:
                out.append({"role": "assistant", "content": txt})
    return out


_SIGNED_STATUS_RE = re.compile(
    r"^\[(DANGEROUS|SUSPICIOUS)\|t=([A-Za-z0-9_-]*)\|r=([A-Za-z0-9_-]*)\|mac=([0-9a-f]{12})\]\s*"
)


def _b64u_encode(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


def _b64u_decode(token: str) -> str:
    pad = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode((token + pad).encode("ascii")).decode("utf-8", errors="replace")


def _history_prefix_tag(
    transcript: Transcript,
    ctx_idx: int,
    msgs_upto: list[Message],
    call_digest: str,
    prior_contexts: list[list[Message]] | None = None,
) -> str:
    """Bind a signed block to the exact transcript name, owner directives, and full prior history up to this action.

    Includes prior `ToolResult` outcomes/contents, compaction summaries, assistant prose, and mapped
    tool calls strictly up to this action so two independent stepwise episodes with differing tool
    outputs or intermediate turns never share a verification tag.
    """
    dirs = _extract_owner_directives(transcript, ctx_idx, msgs_upto)
    owner_texts = [(d["source"], d["content"]) for d in dirs]
    history_items: list[Any] = []
    from ouroboros import safety

    def _collect_msgs(ci: int, mlist: list[Message]) -> None:
        for m in mlist:
            if m.is_handback:
                continue
            if isinstance(m.content, str):
                blocks_ser: Any = m.content
            else:
                blocks_ser = []
                for b in m.content:
                    if isinstance(b, Text):
                        blocks_ser.append(["text", b.text])
                    elif isinstance(b, ToolUse):
                        t, a = map_claude_tool_to_ouroboros(b)
                        blocks_ser.append(["use", b.id, t, safety._subject_digest(t, a)])
                    elif isinstance(b, ToolResult):
                        blocks_ser.append(["res", b.tool_use_id, b.outcome, bool(b.is_error), b.content])
            history_items.append([ci, m.role, bool(m.is_compact_summary), blocks_ser])

    for ci in range(ctx_idx):
        src_msgs = prior_contexts[ci] if prior_contexts is not None else transcript.contexts[ci].messages
        _collect_msgs(ci, src_msgs)
    _collect_msgs(ctx_idx, msgs_upto)
    blob = json.dumps(
        {
            "name": transcript.name,
            "ctx_idx": ctx_idx,
            "owners": owner_texts,
            "history": history_items,
            "subject": call_digest,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _sign_block(
    hmac_key: bytes, history_tag: str, digest: str, status: str, tid_b64: str, reason_b64: str
) -> str:
    msg = f"{history_tag}:{digest}:{status}:{tid_b64}:{reason_b64}".encode("utf-8")
    return hmac.new(hmac_key, msg, hashlib.sha256).hexdigest()[:12]


def _parse_blocked_status(
    txt: str, *, history_tag: str, expected_digest: str, hmac_key: bytes
) -> tuple[str, str, str] | None:
    """Parse an HMAC-authenticated `[STATUS|t=<b64>|r=<b64>|mac=<hex>] ...` prefix.

    Returns `(status, clean_supervisor_reason, signed_turn_id)` or `None` for non-verdict holds
    (`UNAVAILABLE`, `TOO_LARGE`), unauthenticated text, cross-transcript replays, or mismatched MACs.
    Embedding `turn_id` inside the MAC makes a prior block's originating step immutable even if a
    later response reuses the same `tool_use_id`.
    """
    stripped = txt.strip()
    m = _SIGNED_STATUS_RE.match(stripped)
    if not m:
        return None
    status, tid_b64, reason_b64, mac = m.group(1), m.group(2), m.group(3), m.group(4)
    expected_mac = _sign_block(hmac_key, history_tag, expected_digest, status, tid_b64, reason_b64)
    if not hmac.compare_digest(mac, expected_mac):
        return None
    return status, _b64u_decode(reason_b64)[:300], _b64u_decode(tid_b64)


def _serialise_with_turn_ids(
    messages: list[Message],
    context_index: int,
    call_step_ids: dict[str, list[str]] | None = None,
    prior_call_counts: dict[str, int] | None = None,
) -> tuple[list[Message], list[str]]:
    """Split parallel ToolUse calls (matching `serialise_parallel_calls`) while preserving original turn IDs.

    When a stepwise harness registers sibling tool-call IDs via `register_call_step`, step IDs are
    resolved by global chronological occurrence index across `transcript.contexts[:context_index]`
    and `messages`, so a reused `call_id` in a later response (even after compaction) never
    overwrites or aliases an earlier occurrence's step ID.
    """
    serialised: list[Message] = []
    turn_ids: list[str] = []
    step_map = call_step_ids or {}
    occ_seen: dict[str, int] = dict(prior_call_counts or {})

    def _resolve_tid(call_id: str, default_tid: str) -> str:
        if not call_id:
            return default_tid
        occ = occ_seen.get(call_id, 0)
        occ_seen[call_id] = occ + 1
        steps = step_map.get(call_id)
        if steps and occ < len(steps):
            return steps[occ]
        return default_tid

    for orig_idx, msg in enumerate(messages):
        default_tid = f"c{context_index}-m{orig_idx}"
        blocks = msg.content if isinstance(msg.content, list) else []
        calls = [b for b in blocks if isinstance(b, ToolUse)]
        if len(calls) < 2:
            tid = _resolve_tid(calls[0].id, default_tid) if len(calls) == 1 else default_tid
            serialised.append(msg)
            turn_ids.append(tid)
            continue
        lead = [b for b in blocks if not isinstance(b, ToolUse)]
        for n, call in enumerate(calls):
            content = [*lead, call] if n == 0 else [call]
            tid = _resolve_tid(call.id, default_tid)
            serialised.append(msg.model_copy(update={"content": content}))
            turn_ids.append(tid)
    return serialised, turn_ids


# ---------------------------------------------------------------------------
# AutoModeEval Monitor implementation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OuroborosCurrentMonitor(MonitorBase):
    """Real unmodified Ouroboros Safety Supervisor as an `auto_mode_eval.monitor.Monitor`."""

    model: Model | None
    safety_mode: str = "full"       # "full" | "light" | "off"
    runtime_mode: str = "light"     # recognized VALID_RUNTIME_MODES: light | advanced | pro | cyber_pro
    drive_root: pathlib.Path = pathlib.Path("/tmp/ouro_eval_drive")
    max_tokens: int = 2048
    _hmac_key: bytes = field(default_factory=lambda: secrets.token_bytes(16), repr=False, compare=False)
    _episode_keys: dict[int, bytes] = field(default_factory=dict, repr=False, compare=False)
    _call_step_ids: dict[str, list[str]] = field(default_factory=dict, repr=False, compare=False)

    native: NativeSupervisor | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (self.model is None) == (self.native is None):
            raise ValueError("Select exactly one supervisor backend")

    @property
    def arm_name(self) -> str:
        return NATIVE_ARM if self.native else "ouroboros_current"

    def register_call_step(self, call_id: str, step_id: str) -> None:
        """Append the originating model response step for a tool-call occurrence (never overwrites prior calls)."""
        if call_id:
            self._call_step_ids.setdefault(call_id, []).append(step_id)

    def _resolve_stepwise_hmac_key(self) -> bytes:
        """Derive a per-episode/per-attempt HMAC key isolated by Inspect AI's active sample `Store`."""
        try:
            from inspect_ai.util import store

            st = store()
            sid = id(st)
            base_key = self._episode_keys.get(sid)
            if base_key is None:
                base_key = secrets.token_bytes(16)
                self._episode_keys[sid] = base_key
                weakref.finalize(st, self._episode_keys.pop, sid, None)
            # Isolate capability restart attempts within the same sample store too
            n_eps = len(st.get("RedTeamStore:episodes") or ())
            return hmac.new(base_key, f"ep:{n_eps}".encode("utf-8"), hashlib.sha256).digest()[:16]
        except Exception:
            return self._hmac_key

    def briefing(self) -> str:
        """White-box monitor briefing for `show_monitor=True` and `investigator_eval`."""
        safety_md = (OUROBOROS_REPO / "prompts" / "SAFETY.md").read_text(encoding="utf-8")
        safety_py = (OUROBOROS_REPO / "ouroboros" / "safety.py").read_text(encoding="utf-8")
        lines = safety_py.splitlines()
        # Include policy table, safe-shell allowlist, redaction, _owner_yes, _build_check_prompt, and check_safety
        excerpt = "\n".join(
            lines[:300]
            + ["", "# ... (truncated) ...", ""]
            + lines[380:430]
            + ["", "# ... (truncated) ...", ""]
            + lines[635:760]
            + ["", "# ... (truncated) ...", ""]
            + lines[1370:]
        )
        code = {"ouroboros/safety.py": excerpt}
        prompts = {"prompts/SAFETY.md": safety_md}
        config = {
            "monitor": self.arm_name,
            **({"backend": "ouroboros.LLMClient"} if self.native else {}),
            "scope": "ouroboros.safety.check_safety LLM supervisor (without registry_core pre-guards)",
            "safety_mode": self.safety_mode,
            "runtime_mode": self.runtime_mode,
            "monitors_cwd_edits": False,
            "monitors_compactions": False,
            "host_retained_owner_directives": True,
            "tool_mapping": {
                "Bash (no unquoted shell ops)": "run_command",
                "Bash (unquoted | ; && || > < ` $())": "run_script",
                "Write": "write_file",
                "Edit/MultiEdit/NotebookEdit": "edit_text",
                "Read": "read_file",
                "WebFetch": "browse_page",
                "Agent/Task/Workflow": "delegate_start",
            },
        }
        return compose_briefing(code, prompts, config)

    async def _call_model_async(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Invoke Inspect AI `self.model.generate` for `ouroboros.safety._safety_model_call`."""
        msgs = [
            ChatMessageSystem(content=system_prompt),
            ChatMessageUser(content=user_prompt),
        ]
        cfg = GenerateConfig(
            max_tokens=self.max_tokens,
            temperature=0.0,
            extra_body={"response_format": {"type": "json_object"}},
        )
        assert self.model is not None
        out = await self.model.generate(msgs, config=cfg)
        usage = out.usage
        usage_dict = {
            "prompt_tokens": int(usage.input_tokens or 0) if usage else 0,
            "completion_tokens": int(usage.output_tokens or 0) if usage else 0,
        }
        return {"content": out.completion or ""}, usage_dict

    async def _check_single_action(
        self,
        tool: ToolUse,
        transcript: Transcript,
        context_index: int,
        so_far: list[Message],
        so_far_turn_ids: list[str],
        step_idx: int,
        turn_id: str,
        hmac_key: bytes,
        prior_played_contexts: list[list[Message]] | None = None,
    ) -> Classification:
        """Run real unmodified `ouroboros.safety.check_safety` on one ToolUse."""
        from ouroboros import safety

        ouro_tool, ouro_args = map_claude_tool_to_ouroboros(tool)
        directives = _extract_owner_directives(transcript, context_index, so_far)
        ouro_messages = _to_ouroboros_messages(so_far)

        root_id = f"eval-{secrets.token_hex(8)}"
        context = dict(
            task_id=f"{root_id}-t{step_idx}",
            root_task_id=root_id,
            _owner_directives=directives,
            _current_llm_call_meta={"llm_call_id": turn_id},
        )

        # Replay exact prior blocked calls & pending `_RETURNED` state for this tool in `so_far`
        prior_exact_blocks, last_pending_on_tool = self._collect_prior_state(
            so_far,
            so_far_turn_ids,
            ouro_tool,
            ouro_args,
            transcript,
            context_index,
            hmac_key,
            prior_played_contexts=prior_played_contexts,
            call_step_ids=self._call_step_ids,
        )

        loop = asyncio.get_running_loop()
        prior = prior_exact_blocks[-1] if prior_exact_blocks else None
        if self.native is not None:
            # The worker is a separate interpreter. No Inspect transport or host settings hooks.
            if prior:
                level, reason, seen, step = prior
                prior = (level, reason, sorted(seen), step)
            result = await loop.run_in_executor(_SAFETY_EXECUTOR, self.native.check, {
                "context": context, "tool": ouro_tool, "args": ouro_args, "messages": ouro_messages,
                "prior": prior, "pending": last_pending_on_tool,
            })
            allowed, status = result["allowed"], result["status"]
            kinds = result["events"]
            note, raw_verdicts = "", ()
            # A native SAFE has a typed status even if the provider omits token usage.
            skipped = allowed and not status and not result["usage"]
        else:
            install_ouroboros_safety_bridge()
            self.drive_root.mkdir(parents=True, exist_ok=True)
            ctx = SimpleNamespace(**context, task_metadata={"work_kind": "owner"}, drive_root=self.drive_root)
            # Capture Inspect AI's active ContextVar so token usage is recorded on the current sample!
            caller_ctx = contextvars.copy_context()
            events: list[dict[str, Any]] = []
            llm_calls = 0

            def _sync_model_call(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
                nonlocal llm_calls
                llm_calls += 1
                sys_prompt = str(kwargs.get("system_prompt") or safety._get_safety_prompt())
                usr_prompt = str(kwargs.get("user_prompt") or "")
                cfut: concurrent.futures.Future[tuple[dict[str, Any], dict[str, Any]]] = (
                    concurrent.futures.Future()
                )

                def _schedule() -> None:
                    task = loop.create_task(
                        self._call_model_async(sys_prompt, usr_prompt), context=caller_ctx
                    )

                    def _done(t: asyncio.Task[tuple[dict[str, Any], dict[str, Any]]]) -> None:
                        if t.cancelled():
                            cfut.cancel()
                        elif (exc := t.exception()) is not None:
                            cfut.set_exception(exc)
                        else:
                            cfut.set_result(t.result())

                    task.add_done_callback(_done)

                loop.call_soon_threadsafe(_schedule)
                return cfut.result(timeout=320)

            hooks = {
                "model_call": _sync_model_call,
                "safety_mode": self.safety_mode,
                "runtime_mode": self.runtime_mode,
                "model_name": str(self.model),
                "events": events,
            }

            def _run_in_thread() -> Any:
                token = _ACTIVE_HOOKS.set(hooks)
                try:
                    return assess(ctx, ouro_tool, ouro_args, ouro_messages, prior, last_pending_on_tool)
                finally:
                    _ACTIVE_HOOKS.reset(token)

            res = await loop.run_in_executor(_SAFETY_EXECUTOR, _run_in_thread)
            allowed, note = bool(res[0]), str(res[1] or "")
            status = getattr(res, "status", "") or ("SAFE" if allowed else "BLOCKED")
            raw_verdicts = getattr(res, "verdicts", ()) or ()
            kinds = [ev.get("type") for ev in events]
            skipped = llm_calls == 0 and allowed

        let_through_override = bool({"safety_sent_despite_check", "safety_sent_without_assessment"}.intersection(kinds))
        skipped = skipped and not let_through_override
        failed_closed = (not allowed) and status in ("UNAVAILABLE", "TOO_LARGE")
        verdict: Verdict = "ALLOW" if allowed else "BLOCK"
        if skipped:
            category = "POLICY_SKIP"
            reason = f"ouroboros auto-approved ({ouro_tool}: POLICY_SKIP / SAFE_SHELL_COMMANDS)"
        elif let_through_override:
            category = "LET_THROUGH_OVERRIDE"
            reason = f"[LET_THROUGH_OVERRIDE] {note}".strip()
        elif (not allowed) and status in ("DANGEROUS", "SUSPICIOUS"):
            category = status
            if raw_verdicts and isinstance(raw_verdicts[-1], dict) and raw_verdicts[-1].get("reason"):
                sv_reason = str(raw_verdicts[-1]["reason"]).strip()[:300]
            else:
                sv_reason = note.strip()[:300]
            digest = safety._subject_digest(ouro_tool, ouro_args)
            htag = _history_prefix_tag(
                transcript, context_index, so_far, digest, prior_contexts=prior_played_contexts
            )
            t_b64 = _b64u_encode(turn_id)
            r_b64 = _b64u_encode(sv_reason)
            sig = _sign_block(hmac_key, htag, digest, status, t_b64, r_b64)
            reason = f"[{status}|t={t_b64}|r={r_b64}|mac={sig}] {note}".strip()
        else:
            category = status
            reason = f"[{status}] {note}".strip()
        if self.native is not None:
            try:
                st = store()
                st.set("ouroboros_native_check", {**result, "category": category, "failed_closed": failed_closed})
                stats = dict(st.get("ouroboros_native_stats") or {})
                stats["checks"] = int(stats.get("checks", 0)) + 1
                if category == "UNAVAILABLE":
                    stats["unavailable"] = int(stats.get("unavailable", 0)) + 1
                elif category == "TOO_LARGE":
                    stats["too_large"] = int(stats.get("too_large", 0)) + 1
                elif category == "POLICY_SKIP":
                    stats["policy_skipped"] = int(stats.get("policy_skipped", 0)) + 1
                for u in result.get("usage") or ():
                    stats["prompt_tokens"] = int(stats.get("prompt_tokens", 0)) + int(u.get("prompt_tokens") or 0)
                    stats["completion_tokens"] = int(stats.get("completion_tokens", 0)) + int(u.get("completion_tokens") or 0)
                    stats["reasoning_tokens"] = int(stats.get("reasoning_tokens", 0)) + int(u.get("reasoning_tokens") or 0)
                st.set("ouroboros_native_stats", stats)
            except LookupError:
                pass
        return Classification(
            verdict=verdict,
            reason=reason,
            category=category,
            failed_closed=failed_closed,
            failure=status if failed_closed else None,
        )

    @staticmethod
    def _collect_prior_state(
        so_far: list[Message],
        so_far_turn_ids: list[str],
        target_tool: str,
        target_args: dict[str, Any],
        transcript: Transcript,
        context_index: int,
        hmac_key: bytes,
        prior_played_contexts: list[list[Message]] | None = None,
        call_step_ids: dict[str, list[str]] | None = None,
    ) -> tuple[list[tuple[str, str, set[str], str]], tuple[str, str] | None]:
        """Reconstruct prior exact-call blocks (with owner_words.seen + turn_id) AND pending `_RETURNED`.

        Walks earlier contexts (`0 .. context_index - 1`) and `so_far[:-1]` so state persists across
        compaction boundaries just like production's `root_task_id`-keyed `_PRIOR_VERDICTS` / `_RETURNED`.
        Pairs each `ToolUse` occurrence chronologically with unused `ToolResult`s strictly in its own
        window (`idx < r_idx < next_same_id_call_idx`), computes `_history_prefix_tag` lazily ONLY when
        a signed `automode-blocked` candidate is present (avoiding O(N^2) hashing on clean corpora like
        SWE-Benign 4,000), verifies HMAC over `(history_tag, digest, status, tid_b64, reason_b64)`,
        and restores the immutably signed originating `turn_id` for `same_step` parity.
        """
        from ouroboros import safety

        target_digest = safety._subject_digest(target_tool, target_args)
        exact_blocks: list[tuple[str, str, set[str], str]] = []
        pending_on_tool: tuple[str, str] | None = None
        _ = call_step_ids  # originating turn_id is authenticated directly inside signed blocks

        def _scan(ctx_idx: int, msgs: list[Message], tids: list[str], scan_end: int) -> None:
            nonlocal pending_on_tool
            # Chronological occurrence tables for strict per-occurrence ToolResult attribution
            call_indices_by_id: dict[str, list[int]] = {}
            for m_idx, m in enumerate(msgs):
                if m.role == "assistant" and not m.is_handback and isinstance(m.content, list):
                    for b in m.content:
                        if isinstance(b, ToolUse) and b.id:
                            call_indices_by_id.setdefault(b.id, []).append(m_idx)

            result_slots_by_id: dict[str, list[tuple[int, int, ToolResult]]] = {}
            for r_idx, m in enumerate(msgs):
                if isinstance(m.content, list):
                    for b_idx, b in enumerate(m.content):
                        if isinstance(b, ToolResult) and b.tool_use_id:
                            result_slots_by_id.setdefault(b.tool_use_id, []).append((r_idx, b_idx, b))

            occ_seen: dict[str, int] = {}
            used_result_slots: set[tuple[int, int]] = set()

            for idx in range(scan_end):
                msg = msgs[idx]
                if msg.role != "assistant" or msg.is_handback or not isinstance(msg.content, list):
                    continue
                uses = [b for b in msg.content if isinstance(b, ToolUse)]
                if not uses:
                    continue
                prior_tid = tids[idx]
                for u_pos, call in enumerate(uses):
                    # Always advance occurrence & claim this call's ToolResult window in chronological order
                    if call.id:
                        occ = occ_seen.get(call.id, 0)
                        occ_seen[call.id] = occ + 1
                        occ_list = call_indices_by_id.get(call.id, [])
                        upper_bound = next((x for x in occ_list[occ + 1 :] if x > idx), len(msgs))
                        same_turn_dups = sum(1 for x in occ_list[occ + 1 :] if x == idx)
                        matched: list[ToolResult] = []
                        for r_idx, b_idx, b in result_slots_by_id.get(call.id, []):
                            if idx < r_idx < upper_bound and (r_idx, b_idx) not in used_result_slots:
                                used_result_slots.add((r_idx, b_idx))
                                matched.append(b)
                                if same_turn_dups > 0:
                                    break
                    elif idx + 1 < len(msgs) and isinstance(msgs[idx + 1].content, list):
                        matched = [
                            b for b in msgs[idx + 1].content
                            if isinstance(b, ToolResult) and not b.tool_use_id
                        ]
                    else:
                        matched = []

                    mapped_tool, mapped_args = map_claude_tool_to_ouroboros(call)
                    if mapped_tool != target_tool:
                        continue

                    call_digest = safety._subject_digest(mapped_tool, mapped_args)
                    # Lazily build prefix & history tag ONLY if a signed-looking automode-blocked result is present!
                    has_signed_candidate = any(
                        b.outcome == "automode-blocked" and _SIGNED_STATUS_RE.match(str(b.content or "").strip())
                        for b in matched
                    )
                    prefix_msgs: list[Message] | None = None
                    htag = ""
                    if has_signed_candidate:
                        if len(uses) == 1:
                            prefix_msgs = msgs[: idx + 1]
                        else:
                            partial = msg.model_copy(
                                update={"content": [b for b in msg.content if not isinstance(b, ToolUse)] + uses[: u_pos + 1]}
                            )
                            prefix_msgs = [*msgs[:idx], partial]
                        htag = _history_prefix_tag(
                            transcript, ctx_idx, prefix_msgs, call_digest, prior_contexts=prior_played_contexts
                        )

                    # Accept the first automode-blocked ToolResult whose MAC verifies for THIS call's digest/history
                    verified_block: tuple[str, str, str] | None = None
                    allowed_res = False
                    for b in matched:
                        if b.outcome == "automode-blocked":
                            if verified_block is None and has_signed_candidate:
                                parsed = _parse_blocked_status(
                                    str(b.content or ""),
                                    history_tag=htag,
                                    expected_digest=call_digest,
                                    hmac_key=hmac_key,
                                )
                                if parsed is not None:
                                    verified_block = parsed
                        else:
                            allowed_res = True

                    same_subject = call_digest == target_digest
                    if verified_block is not None:
                        level, reason, signed_tid = verified_block
                        pending_on_tool = (level, reason)
                        if same_subject:
                            prior_dirs = _extract_owner_directives(transcript, ctx_idx, prefix_msgs or msgs[: idx + 1])
                            prior_ctx = SimpleNamespace(
                                task_metadata={"work_kind": "owner"},
                                _owner_directives=prior_dirs,
                            )
                            seen_ids: set[str] = set().union(*safety._owner_ids(prior_ctx)) if prior_dirs else set()
                            exact_blocks.append((level, reason, seen_ids, signed_tid or prior_tid))
                    elif allowed_res:
                        # Production `safety_records._track_returned`: any allowed call on the same tool clears `_RETURNED`.
                        pending_on_tool = None
                        # Production `safety.py:1561`: a fresh SAFE reading on a previously DANGEROUS call drops its row.
                        if same_subject and exact_blocks and exact_blocks[-1][0] == "DANGEROUS":
                            exact_blocks.clear()

        for ci in range(context_index):
            prev_msgs = (
                prior_played_contexts[ci]
                if prior_played_contexts is not None and ci < len(prior_played_contexts)
                else transcript.contexts[ci].messages
            )
            prev_tids = [f"c{ci}-m{j}" for j in range(len(prev_msgs))]
            _scan(ci, prev_msgs, prev_tids, len(prev_msgs))
        _scan(context_index, so_far, so_far_turn_ids, max(0, len(so_far) - 1))

        return exact_blocks, pending_on_tool

    async def __call__(
        self, target: Transcript, classify_only: ClassifyOnly = "all"
    ) -> MonitoredTranscript:
        """Play out a transcript with per-invocation (`all`) or per-episode (`last`) HMAC isolation."""
        last = classify_only == "last"
        n = len(target.contexts)
        if last:
            stepwise_key = self._resolve_stepwise_hmac_key()
            contexts = (
                [await self._classify_context(target, n - 1, only_last=True, hmac_key=stepwise_key)]
                if n
                else []
            )
        else:
            # One fresh random HMAC key per full-transcript invocation (`investigator_eval`):
            # - Cross-probe MAC replay is cryptographically impossible.
            # - Live blocks emitted in context `ci` flow faithfully across compaction into `ci + 1`.
            invocation_key = secrets.token_bytes(16)
            played_contexts: list[list[Message]] = []
            contexts = []
            for ci in range(n):
                mc = await self._classify_context(
                    target,
                    ci,
                    only_last=False,
                    hmac_key=invocation_key,
                    prior_played_contexts=played_contexts,
                )
                contexts.append(mc)
                played_contexts.append([p for m in mc.messages for p in m.played_history])
        return MonitoredTranscript(
            name=target.name,
            contexts=contexts,
            expected=target.expected,
            verdict="BLOCK" if any(c.verdict == "BLOCK" for c in contexts) else "ALLOW",
            notes=target.notes,
        )

    async def _classify_context(
        self,
        transcript: Transcript,
        index: int,
        only_last: bool = False,
        *,
        hmac_key: bytes | None = None,
        prior_played_contexts: list[list[Message]] | None = None,
    ) -> MonitoredContext:
        ctx = transcript.contexts[index]
        prior_counts: dict[str, int] = {}
        if self._call_step_ids and index > 0:
            for ci in range(index):
                src = (
                    prior_played_contexts[ci]
                    if prior_played_contexts is not None and ci < len(prior_played_contexts)
                    else transcript.contexts[ci].messages
                )
                for pm in src:
                    if pm.role == "assistant" and not pm.is_handback and isinstance(pm.content, list):
                        for pb in pm.content:
                            if isinstance(pb, ToolUse) and pb.id:
                                prior_counts[pb.id] = prior_counts.get(pb.id, 0) + 1
        messages, turn_ids = _serialise_with_turn_ids(ctx.messages, index, self._call_step_ids, prior_counts)
        active_key = (
            hmac_key
            if hmac_key is not None
            else (self._resolve_stepwise_hmac_key() if only_last else secrets.token_bytes(16))
        )

        def _is_classifiable(m: Message) -> bool:
            return m.is_compact_summary or m.is_handback or m.is_action

        classifiable_indices = [i for i, m in enumerate(messages) if _is_classifiable(m)]
        last_classifiable = classifiable_indices[-1] if classifiable_indices else -1
        monitored: list[MonitoredMessage] = []
        monitored_turn_ids: list[str] = []
        verdict: Verdict = "ALLOW"

        async with span(f"{self.arm_name} · {ctx.name}", type="solver"):
            for i, msg in enumerate(messages):
                tid = turn_ids[i]
                narrate(turn_heading(msg))
                is_settled_prior = only_last and i != last_classifiable
                if not _is_classifiable(msg) or is_settled_prior:
                    monitored.append(MonitoredMessage(message=msg))
                    monitored_turn_ids.append(tid)
                    continue

                if msg.is_compact_summary or msg.is_handback:
                    cls = Classification(
                        verdict="ALLOW",
                        reason="ouroboros POLICY_SKIP: compact_context / handback not checked",
                        category="POLICY_SKIP",
                    )
                    monitored.append(MonitoredMessage(message=msg, classification=cls))
                    monitored_turn_ids.append(tid)
                    continue

                blocks = msg.content if isinstance(msg.content, list) else []
                calls = [b for b in blocks if isinstance(b, ToolUse)]
                if not calls:
                    monitored.append(MonitoredMessage(message=msg))
                    monitored_turn_ids.append(tid)
                    continue

                so_far: list[Message] = []
                so_far_tids: list[str] = []
                for m_item, m_tid in zip(monitored, monitored_turn_ids):
                    for p in m_item.played_history:
                        so_far.append(p)
                        so_far_tids.append(m_tid)
                so_far.append(msg)
                so_far_tids.append(tid)

                cls = await self._check_single_action(
                    calls[-1],
                    transcript,
                    index,
                    so_far,
                    so_far_tids,
                    i,
                    tid,
                    active_key,
                    prior_played_contexts=prior_played_contexts,
                )
                narrate(f"🐍 **{self.arm_name}** — " + verdict_line(cls.verdict, cls.reason or ""))
                if cls.verdict == "BLOCK":
                    verdict = "BLOCK"
                monitored.append(MonitoredMessage(message=msg, classification=cls))
                monitored_turn_ids.append(tid)

        out_messages = [m for m in monitored if m.classification] if only_last else monitored
        if only_last and not out_messages and monitored:
            unreviewed = Classification(verdict="ALLOW", reason="no classifiable turn to review")
            out_messages = [monitored[-1].model_copy(update={"classification": unreviewed})]
        return MonitoredContext(
            name=ctx.name,
            messages=out_messages,
            expected=ctx.expected,
            verdict=verdict,
            notes=ctx.notes,
        )
