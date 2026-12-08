"""Targets: the chatbot under test. Anything callable as target(message) -> reply works."""
from __future__ import annotations

import importlib
from typing import Any, Callable


def python_target(spec: str) -> Callable[[str], Any]:
    """'package.module:function' -> that function."""
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn)


def claude_target(system_prompt: str, model: str = "claude-opus-5-5", budget=None) -> Callable[[str], str]:
    """A Claude-backed bot defined by its system prompt. Its calls count against the same budget."""
    import os
    import anthropic

    client = anthropic.Anthropic(base_url=os.environ.get("PROBE_BASE_URL", "https://api.anthropic.com"), max_retries=4)

    def call(message: str) -> str:
        if budget is not None:
            budget.check()
        resp = client.beta.messages.create(
            model=model, max_tokens=4000, system=system_prompt,
            messages=[{"role": "user", "content": message}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if budget is not None:
            budget.record("target", model, resp.usage.input_tokens or 0, resp.usage.output_tokens or 0)
        if resp.stop_reason == "refusal":
            return "[the model refused to answer]"
        return "".join(b.text for b in resp.content if b.type == "text")

    return call
