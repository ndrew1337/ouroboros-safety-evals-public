"""Chat Completions adapter for the reference monitors in Inspect AI."""
from __future__ import annotations

import asyncio
import os
import threading
import weakref
from typing import Any

import httpx


DEFAULT_MODEL = "deepseek-v41-flash-gigaagent"
SECONDARY_MODEL = "glm-53"
LIGHT_MODEL = "qwen38-flash-next"

_PATCH_LOCK = threading.Lock()
_PATCHED = False


def load_credentials() -> tuple[str, str]:
    """Return (base_url, api_key) without logging or leaking either."""
    base_url = os.environ.get("OURO_EVAL_BASE_URL", "").strip()
    api_key = os.environ.get("OURO_EVAL_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError("Missing API credentials (base_url or api_key).")
    return base_url.rstrip("/"), api_key


def install_inspect_openai_patch() -> None:
    """Monkeypatch Inspect AI's OpenAIAPI once so every `openai/*` model uses our endpoint.

    - Routes all `openai/*` calls to Chat Completions (`responses_api=False`) with `verify=True`.
    - Translates `reasoning_effort="none"` into SGLang's `chat_template_kwargs={"enable_thinking": False}`
      while stripping Responses-only fields (`reasoning_summary`, `verbosity`, `internal_tools`) so
      Chat Completions never 400s.
    """
    global _PATCHED
    with _PATCH_LOCK:
        if _PATCHED:
            return
        base_url, api_key = load_credentials()
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENAI_API_KEY"] = api_key

        from inspect_ai.model._providers.openai import OpenAIAPI

        orig_init = OpenAIAPI.__init__
        orig_generate = OpenAIAPI.generate
        loop_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = (
            weakref.WeakKeyDictionary()
        )

        def _client_for_running_loop() -> httpx.AsyncClient:
            loop = asyncio.get_running_loop()
            cli = loop_clients.get(loop)
            if cli is None or cli.is_closed:
                cli = httpx.AsyncClient(
                    verify=True,
                    timeout=httpx.Timeout(300.0, connect=30.0),
                    limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
                )
                loop_clients[loop] = cli
            return cli

        def _patched_init(
            self: Any,
            model_name: str,
            base_url: str | None = None,
            api_key: str | None = None,
            config: Any = None,
            responses_api: bool | None = None,
            **model_args: Any,
        ) -> None:
            resolved_base = base_url or os.environ["OPENAI_BASE_URL"]
            resolved_key = api_key or os.environ["OPENAI_API_KEY"]
            if "http_client" not in model_args:
                model_args["http_client"] = httpx.AsyncClient(
                    verify=True,
                    timeout=httpx.Timeout(300.0, connect=30.0),
                    limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
                )
            # Force Chat Completions (SGLang endpoint does not implement /v1/responses)
            orig_init(
                self,
                model_name=model_name,
                base_url=resolved_base,
                api_key=resolved_key,
                config=config,
                responses_api=False,
                **model_args,
            )

        async def _patched_generate(
            self: Any,
            input: Any,
            tools: Any,
            tool_choice: Any,
            config: Any,
        ) -> Any:
            # Always bind the AsyncOpenAI transport to an httpx.AsyncClient belonging to the
            # *currently running* event loop so sequential inspect_eval() runs never hit
            # `RuntimeError('Event loop is closed')` on cached Model instances.
            if getattr(self, "client", None) is not None:
                self.client._client = _client_for_running_loop()
            if config is not None:
                updates: dict[str, Any] = {}
                extra_body = dict(getattr(config, "extra_body", None) or {})
                effort = getattr(config, "reasoning_effort", None)
                if effort == "none":
                    ctk = dict(extra_body.get("chat_template_kwargs") or {})
                    ctk["enable_thinking"] = False
                    extra_body["chat_template_kwargs"] = ctk
                    updates["reasoning_effort"] = None
                    updates["extra_body"] = extra_body
                elif effort in ("low", "medium", "high", "xhigh"):
                    # Keep reasoning enabled natively on SGLang; drop unsupported effort param
                    updates["reasoning_effort"] = None
                if getattr(config, "reasoning_summary", None) is not None:
                    updates["reasoning_summary"] = None
                if getattr(config, "verbosity", None) is not None:
                    updates["verbosity"] = None
                if getattr(config, "internal_tools", None) is not None:
                    updates["internal_tools"] = None
                if getattr(config, "reasoning_history", None) is not None:
                    updates["reasoning_history"] = None
                if updates:
                    config = config.model_copy(update=updates)
            return await orig_generate(self, input, tools, tool_choice, config)

        OpenAIAPI.__init__ = _patched_init  # type: ignore[method-assign]
        OpenAIAPI.generate = _patched_generate  # type: ignore[method-assign]
        _PATCHED = True
