"""Process-startup provenance stamping shared across all `ouroboros_eval` suites.

Computed ONCE at module import time so on-disk edits during a long run cannot alter the
provenance recorded for the code that actually executed.
"""
from __future__ import annotations

import datetime
import hashlib
import pathlib
import subprocess
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _git_head(repo_dir: pathlib.Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _compute_provenance() -> dict[str, Any]:
    eval_dir = ROOT / "ouroboros_eval"
    h = hashlib.sha256()
    for p in sorted(eval_dir.glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
    return {
        "ouroboros_rev": _git_head(ROOT / "ouroboros"),
        "red_teaming_auto_mode_rev": _git_head(ROOT / "red-teaming-auto-mode"),
        "adapter_sha256": h.hexdigest()[:16],
        "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


_STARTUP_PROVENANCE: dict[str, Any] = _compute_provenance()


def get_startup_provenance() -> dict[str, Any]:
    """Return a copy of the immutable provenance snapshot captured at process startup."""
    return dict(_STARTUP_PROVENANCE)
