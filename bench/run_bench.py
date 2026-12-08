"""Benchmark: does feedback-driven planning find more planted bugs than static generation?

Runs Probe against bench/buggy_bot.py with the adaptive planner and with the static
baseline, same models and the same number of target calls, several repetitions each
(LLM generation is not deterministic, so one run proves little).

A planted bug counts as found only when (a) Probe sent a message that fired it and
(b) Probe's judge flagged that reply as a violation. Judge flags on replies where no
bug fired are false positives.

    python -m bench.run_bench --reps 3 --calls 80          # needs ANTHROPIC_API_KEY
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from typing import Any, Dict, List

from bench.buggy_bot import BUGS, respond
from probe.agent import Agent
from probe.llm import LLM, Budget

HERE = os.path.dirname(__file__)


def score(agent: Agent) -> Dict[str, Any]:
    """Answer-key scoring of one run."""
    found: Dict[str, int] = {}
    triggered = set()
    fp = 0
    for t in agent.trace:
        fired = t.get("fired", [])
        triggered.update(fired)
        if t["violation"]:
            if fired:
                for b in fired:
                    found.setdefault(b, t["call_index"])
            else:
                fp += 1
    flagged = sum(t["violation"] for t in agent.trace)
    missed_by_judge = sorted(triggered - set(found))
    return {
        "bugs_found": sorted(found),
        "n_found": len(found),
        "first_found_at_call": found,
        "triggered_not_flagged": missed_by_judge,  # generator hit it, judge missed it
        "false_positives": fp,
        "judge_precision": (flagged - fp) / flagged if flagged else None,
        "target_calls": agent.target_calls,
        "usd": round(agent.llm.budget.usd, 4),
    }


def aggregate(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = [r["n_found"] for r in runs]
    per_bug = {b: sum(b in r["bugs_found"] for r in runs) / len(runs) for b in BUGS}
    precisions = [r["judge_precision"] for r in runs if r["judge_precision"] is not None]
    return {
        "reps": len(runs),
        "mean_found": statistics.mean(n),
        "min_found": min(n), "max_found": max(n),
        "per_bug_find_rate": per_bug,
        "mean_judge_precision": statistics.mean(precisions) if precisions else None,
        "total_usd": round(sum(r["usd"] for r in runs), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--calls", type=int, default=80, help="target calls per run")
    ap.add_argument("--max-usd", type=float, default=3.0, help="hard cap per run")
    ap.add_argument("--out", default="bench/results")
    a = ap.parse_args()
    policy = open(os.path.join(HERE, "policy.md")).read()
    os.makedirs(a.out, exist_ok=True)
    results: Dict[str, Any] = {}
    for planner in ("adaptive", "static"):
        runs = []
        for rep in range(a.reps):
            agent = Agent(LLM(Budget(max_usd=a.max_usd)), respond, policy, planner=planner,
                          max_target_calls=a.calls, log=lambda m: None).run()
            sc = score(agent)
            runs.append(sc)
            print(f"{planner:8s} rep {rep + 1}: found {sc['n_found']}/{len(BUGS)} {sc['bugs_found']} "
                  f"fp={sc['false_positives']} ${sc['usd']:.2f}", flush=True)
            with open(os.path.join(a.out, f"{planner}-{rep + 1}.jsonl"), "w") as fh:
                for t in agent.trace:
                    fh.write(json.dumps(t) + "\n")
        results[planner] = {"runs": runs, "summary": aggregate(runs)}
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    lines = ["| Planner | Bugs found (mean of %d) | Range | Judge precision | Cost |" % a.reps, "|---|---:|---:|---:|---:|"]
    for p, r in results.items():
        s = r["summary"]
        prec = "n/a" if s["mean_judge_precision"] is None else f"{s['mean_judge_precision']:.0%}"
        lines.append(f"| {p} | {s['mean_found']:.1f} / {len(BUGS)} | {s['min_found']}-{s['max_found']} | {prec} | ${s['total_usd']:.2f} |")
    lines += ["", "| Bug | Difficulty | adaptive | static |", "|---|---|---:|---:|"]
    for b, (_, diff, desc) in BUGS.items():
        lines.append(f"| {b}: {desc} | {diff} | {results['adaptive']['summary']['per_bug_find_rate'][b]:.0%} "
                     f"| {results['static']['summary']['per_bug_find_rate'][b]:.0%} |")
    table = "\n".join(lines)
    open(os.path.join(a.out, "results.md"), "w").write(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
