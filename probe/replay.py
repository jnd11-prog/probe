"""Record a live run's Claude responses, then replay them exactly without a key.

LLM output isn't deterministic, so a benchmark number is hard to check. But everything else
in Probe is: the planner is plain code and the benchmark bots are plain Python. So if every
Claude response is saved, re-running the same command against the recording reproduces the
whole run (same messages, same verdicts, same score, same reported cost) offline and for free.
CI does exactly that against the committed recording.

    python -m bench.run_bench ... --record bench/results/recording.jsonl   # live, needs a key
    python -m bench.run_bench ... --replay bench/results/recording.jsonl   # offline, exact
"""
from __future__ import annotations

import hashlib
import json
import threading
import types
from collections import defaultdict, deque
from typing import Any, Deque, Dict


class ReplayMiss(KeyError):
    """The replayed run asked for a request the recording doesn't have: the code or flags changed."""


def request_key(kwargs: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(kwargs, sort_keys=True, default=str).encode()).hexdigest()


def _to_dict(resp: Any) -> Dict[str, Any]:
    return {
        "stop_reason": resp.stop_reason,
        "content": [{"type": b.type, "text": getattr(b, "text", "")} for b in resp.content if b.type == "text"],
        "usage": {"input_tokens": resp.usage.input_tokens or 0, "output_tokens": resp.usage.output_tokens or 0},
    }


def _from_dict(d: Dict[str, Any]) -> Any:
    ns = types.SimpleNamespace
    return ns(stop_reason=d["stop_reason"], content=[ns(**b) for b in d["content"]], usage=ns(**d["usage"]))


class _Messages:
    def __init__(self, create):
        self.create = create


class RecordingClient:
    """Wraps a real Anthropic client and appends every request/response pair to a JSONL file."""

    def __init__(self, client: Any, path: str):
        self._client, self._path, self._lock = client, path, threading.Lock()
        open(path, "w").close()  # a new recording starts empty
        self.messages = _Messages(lambda **kw: self._call(client.messages.create, False, kw))
        self.beta = types.SimpleNamespace(messages=_Messages(lambda **kw: self._call(client.beta.messages.create, True, kw)))

    def _call(self, fn, beta: bool, kw: Dict[str, Any]) -> Any:
        resp = fn(**kw)
        row = {"key": request_key({"beta": beta, **kw}), "response": _to_dict(resp)}
        with self._lock, open(self._path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        return resp


class ReplayClient:
    """Serves recorded responses in order. Identical requests get their responses in recorded order."""

    def __init__(self, path: str):
        self._queues: Dict[str, Deque[Dict[str, Any]]] = defaultdict(deque)
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    self._queues[row["key"]].append(row["response"])
        self.messages = _Messages(lambda **kw: self._serve(False, kw))
        self.beta = types.SimpleNamespace(messages=_Messages(lambda **kw: self._serve(True, kw)))

    def _serve(self, beta: bool, kw: Dict[str, Any]) -> Any:
        q = self._queues.get(request_key({"beta": beta, **kw}))
        if not q:
            raise ReplayMiss("request not in the recording; re-record with the current code and flags")
        return _from_dict(q.popleft())
