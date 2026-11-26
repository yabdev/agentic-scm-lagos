"""Layer 4 — Frontier language model access (Anthropic Claude through the Messages API).

The platform uses one frontier model for two language tasks: turning free-text orders into structured requests
(``ClaudeParser`` in ``language.py``) and answering questions on every role's screen (``assistant.py``). The model
never changes stock, prices or routes directly: it can only call the platform's tools, whose results are computed
by the agents and the twin.

Configuration (environment variables, or a ``.env`` file in the project folder):
  ANTHROPIC_API_KEY           the key (required for the model; without it the platform falls back to rules)
  AGENTIC_SCM_CLAUDE_MODEL    model id, default ``claude-sonnet-5-5``
  AGENTIC_SCM_LLM_TIMEOUT     seconds per request, default 30
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT

DEFAULT_MODEL = "claude-sonnet-5-5"


def _read_text(p: Path) -> str:
    raw = p.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # Notepad's "Unicode" option saves UTF-16
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def load_env(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from the project's .env file into the environment (existing variables win).

    A line holding only an Anthropic key (``sk-ant-...``) is accepted as ANTHROPIC_API_KEY, so a .env file with
    just the pasted key also works."""
    for p in [path] if path else [REPO_ROOT / ".env", Path.cwd() / ".env"]:
        if p and p.exists():
            for line in _read_text(p).splitlines():
                line = line.strip().strip('"').strip("'")
                if not line or line.startswith("#"):
                    continue
                if line.startswith("sk-ant-") and "=" not in line:
                    os.environ.setdefault("ANTHROPIC_API_KEY", line)
                    continue
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def model_id() -> str:
    return os.environ.get("AGENTIC_SCM_CLAUDE_MODEL", DEFAULT_MODEL)


def available() -> bool:
    load_env()
    return bool(os.environ.get("ANTHROPIC_API_KEY")) and os.environ.get("AGENTIC_SCM_LLM", "1") != "0"


class Claude:
    """Thin wrapper over the Anthropic SDK with usage accounting."""

    def __init__(self, model: str | None = None, timeout_s: float | None = None):
        load_env()
        import anthropic
        self.model = model or model_id()
        self.client = anthropic.Anthropic(timeout=timeout_s or float(os.environ.get("AGENTIC_SCM_LLM_TIMEOUT", 30)),
                                          max_retries=2)
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}

    def create(self, **kwargs) -> Any:
        t0 = time.perf_counter()
        if getattr(self, "_no_temperature", False):
            kwargs.pop("temperature", None)
        try:
            res = self.client.messages.create(model=self.model, **kwargs)
        except Exception as exc:  # some model versions reject sampling parameters; retry once without them
            if "temperature" in kwargs and "temperature" in str(exc).lower():
                self._no_temperature = True
                kwargs.pop("temperature")
                res = self.client.messages.create(model=self.model, **kwargs)
            else:
                raise
        self.usage["calls"] += 1
        self.usage["input_tokens"] += getattr(res.usage, "input_tokens", 0) or 0
        self.usage["output_tokens"] += getattr(res.usage, "output_tokens", 0) or 0
        self.usage["seconds"] += time.perf_counter() - t0
        return res
