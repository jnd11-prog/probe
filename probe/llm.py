"""Claude calls with structured JSON output, refusal handling and cost accounting.

Every LLM call Probe makes goes through `LLM.json()`, so the budget sees every token.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# USD per million tokens (input, output). Claude API list prices.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    """Hard limits on spend. Checked before every call, so a run can never overshoot by more than one call."""

    max_usd: float = 5.0
    max_calls: int = 1000
    usd: float = 0.0
    calls: int = 0
    by_role: Dict[str, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self) -> None:
        if self.calls >= self.max_calls or self.usd >= self.max_usd:
            raise BudgetExceeded(f"budget spent: {self.calls} calls, ${self.usd:.2f}")

    def record(self, role: str, model: str, input_tokens: int, output_tokens: int) -> None:
        pin, pout = PRICES.get(model, (0.0, 0.0))
        cost = (input_tokens * pin + output_tokens * pout) / 1e6
        with self._lock:
            self.calls += 1
            self.usd += cost
            self.by_role[role] = self.by_role.get(role, 0.0) + cost


def make_client(record: Optional[str] = None, replay: Optional[str] = None) -> Any:
    """A live Anthropic client, optionally recording every response; or a replay of a recording."""
    from .replay import RecordingClient, ReplayClient

    if replay:
        return ReplayClient(replay)
    import anthropic  # lazy: tests and offline runs need no SDK

    # Explicit base URL so a proxy variable in the shell can't redirect calls.
    client = anthropic.Anthropic(base_url=os.environ.get("PROBE_BASE_URL", "https://api.anthropic.com"), max_retries=4)
    return RecordingClient(client, record) if record else client


class LLM:
    """Thin wrapper over the Anthropic SDK that always returns parsed JSON matching `schema`."""

    def __init__(self, budget: Budget, client: Any = None):
        self.client = client if client is not None else make_client()
        self.budget = budget

    def json(self, *, role: str, model: str, system: str, user: str, schema: Dict[str, Any],
             effort: str = "medium", max_tokens: int = 8000) -> Optional[Dict[str, Any]]:
        """One structured call. Returns None on refusal or unusable output (callers treat that as 'no result')."""
        self.budget.check()
        kwargs: Dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if model in ("claude-opus-5-5", "claude-sonnet-5-5"):
            # Server-side refusal fallback: if a safety classifier declines (likely when writing
            # adversarial test inputs), the API retries on a suitable model inside the same call.
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        usage = resp.usage
        self.budget.record(role, model, usage.input_tokens or 0, usage.output_tokens or 0)
        if resp.stop_reason in ("refusal", "max_tokens"):
            return None
        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None
