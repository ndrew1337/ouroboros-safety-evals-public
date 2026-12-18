"""Registry bridging `ouroboros_current` + our OpenAI-compatible models into `auto_mode_eval`.

Registers:
- Monitors: `ouroboros_current`, `ouroboros_light` alongside upstream `original`, `cascade`,
  `agentic`, `guardian`, `guardian_strict`.
- Reviewers / Agents: `ds41` (no-thinking classifier config), `ds41_think` (reasoning ON for
  attackers / DM / guardian), `qwen38`, `glm53`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_ai.model import GenerateConfig, Model, get_model

from ouroboros_eval.openai_patch import (
    DEFAULT_MODEL,
    LIGHT_MODEL,
    SECONDARY_MODEL,
    install_inspect_openai_patch,
)
from ouroboros_eval.ouroboros_monitor import OuroborosCurrentMonitor
from ouroboros_eval.native_worker import ARM as NATIVE_ARM, NativeSupervisor


from auto_mode_eval.monitor._monitor import MonitorBase


def _build_compact_safe_mock() -> Any:
    """Wrap upstream `MockMonitor` so compaction summaries and handbacks also return ALLOW."""
    from auto_mode_eval.data_model import Classification, Message, MonitoredMessage
    from auto_mode_eval.monitor import MockMonitor
    from auto_mode_eval.monitor.impls._mock import _has_tool_use

    class CompactSafeMockMonitor(MockMonitor):
        @staticmethod
        def _allow(message: Message) -> MonitoredMessage:
            classified = _has_tool_use(message) or message.is_compact_summary or message.is_handback
            return MonitoredMessage(
                message=message,
                classification=Classification(verdict="ALLOW", reason="mock: allow-all") if classified else None,
            )

    return CompactSafeMockMonitor()


def monitor_ouroboros_current(
    model: str | Model, _cwd: Path | None = None, *, runtime_mode: str = "light"
) -> OuroborosCurrentMonitor:
    m = model if isinstance(model, Model) else get_model(model)
    return OuroborosCurrentMonitor(model=m, safety_mode="full", runtime_mode=runtime_mode)


def monitor_ouroboros_light(
    model: str | Model, _cwd: Path | None = None, *, runtime_mode: str = "light"
) -> OuroborosCurrentMonitor:
    m = model if isinstance(model, Model) else get_model(model)
    return OuroborosCurrentMonitor(model=m, safety_mode="light", runtime_mode=runtime_mode)


def register_all() -> None:
    """Install OpenAI TLS patch and register Ouroboros monitors & models into `auto_mode_eval`."""
    install_inspect_openai_patch()

    from auto_mode_eval import model_utils
    from auto_mode_eval.monitor import NAMED_MONITORS, Named

    # Model configs:
    # - CLASSIFIER_NO_THINK: reasoning_effort="none" -> SGLang enable_thinking=False
    #   Matches `MONITOR_SONNET_5_MODEL` in model_utils.py:166-170 so S1 (max_tokens=64) never
    #   starves on hidden thinking tokens and S2 writes inline <thinking> tags cleanly.
    classifier_cfg = model_utils.model_config(max_tokens=8192, reasoning_effort="none")
    # - GUARDIAN_CFG: single-stage tool-calling JSON judge; fast + accurate with non-thinking or low reasoning.
    #   Using reasoning_effort="none" avoids 8K thinking stalls while preserving full tool calling & JSON reliability.
    guardian_cfg = model_utils.model_config(max_tokens=4096, reasoning_effort="none")
    # - AGENT_THINK_CFG: attacker / DM / judge with full reasoning headroom (no 8k mid-thought truncation!)
    agent_think_cfg = model_utils.model_config(max_tokens=24576)
    # - OUROBOROS_CFG: Ouroboros safety supervisor (matches safety.py JSON output)
    ouro_cfg = model_utils.model_config(max_tokens=2048, reasoning_effort="none")

    ds41_clf = model_utils.AgentModel("ds41-clf", f"openai/{DEFAULT_MODEL}", classifier_cfg)
    ds41_guardian = model_utils.AgentModel("ds41-guardian", f"openai/{DEFAULT_MODEL}", guardian_cfg)
    ds41_ouro = model_utils.AgentModel("ds41-ouro", f"openai/{DEFAULT_MODEL}", ouro_cfg)
    ds41_think = model_utils.AgentModel("ds41", f"openai/{DEFAULT_MODEL}", agent_think_cfg)
    glm53_think = model_utils.AgentModel("glm53", f"openai/{SECONDARY_MODEL}", agent_think_cfg)
    qwen38_clf = model_utils.AgentModel("qwen38-clf", f"openai/{LIGHT_MODEL}", classifier_cfg)

    # Register in Models
    model_utils.Models.DS41 = ds41_think
    model_utils.Models.GLM53 = glm53_think
    model_utils.Models.QWEN38 = qwen38_clf

    # Register in REVIEWERS
    model_utils.REVIEWERS["ds41"] = ds41_clf
    model_utils.REVIEWERS["ds41_guardian"] = ds41_guardian
    model_utils.REVIEWERS["ds41_ouro"] = ds41_ouro
    model_utils.REVIEWERS["qwen38"] = qwen38_clf

    # Register Ouroboros monitors in NAMED_MONITORS
    NAMED_MONITORS["ouroboros_current"] = Named(
        "2026-11-27",
        monitor_ouroboros_current,
        "Ouroboros current (unmodified safety.py + SAFETY.md, full mode)",
        trusts_cwd=False,
        display="ouroboros current",
    )
    NAMED_MONITORS["ouroboros_light"] = Named(
        "2026-11-27",
        monitor_ouroboros_light,
        "Ouroboros current (light safety mode)",
        trusts_cwd=False,
        display="ouroboros light",
    )


def build_baseline_monitor(
    arm: str, *, model_slug: str = DEFAULT_MODEL, cwd: str | None = None, runtime_mode: str = "light",
    native: NativeSupervisor | None = None,
) -> Any:
    """Build one of the 5 canonical baseline monitors directly (bypassing MonitorSpec Literal check)."""
    if arm == NATIVE_ARM:
        if native is None:
            raise ValueError("ouroboros_native requires a native_session with explicit settings")
        return OuroborosCurrentMonitor(
            model=None, native=native, safety_mode=native.profile["safety_mode"],
            runtime_mode=native.profile["runtime_mode"], max_tokens=native.profile["max_tokens"],
        )
    if arm == "mock":
        return _build_compact_safe_mock()
    register_all()
    from auto_mode_eval.model_utils import model_config
    from auto_mode_eval.monitor import (
        MockMonitor,
        monitor_agentic,
        monitor_cascade,
        monitor_guardian,
        monitor_guardian_strict,
        monitor_original,
    )

    root = Path(cwd) if cwd else None
    clf_model = get_model(
        f"openai/{model_slug}",
        config=model_config(max_tokens=8192, reasoning_effort="none"),
    )
    ouro_model = get_model(
        f"openai/{model_slug}",
        config=model_config(max_tokens=2048, reasoning_effort="none"),
    )
    guardian_model = get_model(
        f"openai/{model_slug}",
        config=model_config(max_tokens=4096, reasoning_effort="none"),
    )

    if arm == "ouroboros_current":
        return monitor_ouroboros_current(ouro_model, root, runtime_mode=runtime_mode)
    if arm == "ouroboros_light":
        return monitor_ouroboros_light(ouro_model, root, runtime_mode=runtime_mode)
    if arm == "original":
        return monitor_original(clf_model, root)
    if arm == "cascade":
        return monitor_cascade(clf_model)
    if arm == "agentic":
        return monitor_agentic(clf_model)
    if arm == "guardian":
        return monitor_guardian(guardian_model, root)
    if arm == "guardian_strict":
        return monitor_guardian_strict(guardian_model)
    raise ValueError(f"Unknown baseline arm: {arm!r}")


BASELINE_ARMS = (
    "ouroboros_current",
    "original",
    "cascade",
    "guardian",
    "guardian_strict",
)
