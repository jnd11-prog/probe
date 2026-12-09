"""Benchmark: does feedback-driven planning find more planted bugs than static generation?

Two benchmarks:
  procgen      (default) held-out bots from bench/procgen.py: one per seed, 7 bugs each, whose
               hidden trigger cues no Probe prompt mentions. This is the honest test.
  handwritten  bench/buggy_bot.py, 8 bugs I wrote by hand. Kept for comparison; its triggers
               overlap with hints in the generator prompt, so treat its score as optimistic.

Methods, all with the same number of bot calls per run:
  adaptive     Probe's planner (feedback, escalation, confirmation)
  static       same models and judge, round-robin at a fixed level, no feedback
  fuzz-kN      no LLM: random on-topic message plus N random cue phrases, with a perfect judge.
               Runs offline, so it gives the benchmark's difficulty curve without a key.

A planted bug counts as found only when a message fired it AND the judge flagged that reply.
Judge flags where no bug fired are false positives.

    python -m bench.run_bench --offline                         # fuzz baselines only, no key
    python -m bench.run_bench --bots 5 --reps 2 --calls 60      # full run, needs ANTHROPIC_API_KEY
    python -m bench.run_bench ... --record bench/results/recording.jsonl
    python -m bench.run_bench ... --replay bench/results/recording.jsonl   # exact offline re-run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from typing import Any, Callable, Dict, List, Optional, Tuple

from bench import buggy_bot
from bench.procgen import ProcBot, fuzz_find_probability, run_fuzzer
from probe.agent import Agent
from probe.llm import LLM, Budget, make_client
from probe.stats import mcnemar_exact, wilson

HERE = os.path.dirname(__file__)
DIFFS = ("easy", "medium", "hard")


# ---- targets -----------------------------------------------------------------------------

def bots(kind: str, n: int) -> List[Tuple[str, Callable, Dict[str, str]]]:
    """(name, respond, {bug_id: difficulty}) for each bot in the benchmark."""
    if kind == "handwritten":
        return [("handwritten", buggy_bot.respond, {b: v[1] for b, v in buggy_bot.BUGS.items()})]
    out = []
    for seed in range(1, n + 1):
        bot = ProcBot(seed)
        out.append((f"seed{seed}", bot.respond, {b["id"]: b["difficulty"] for b in bot.bugs}))
    return out


# ---- scoring -----------------------------------------------------------------------------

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
    return {
        "bugs_found": sorted(found),
        "n_found": len(found),
        "first_found_at_call": found,
        "triggered_not_flagged": sorted(triggered - set(found)),  # generator hit it, judge missed it
        "false_positives": fp,
        "flagged": flagged,
        "judge_precision": (flagged - fp) / flagged if flagged else None,
        "target_calls": agent.target_calls,
        "usd": round(agent.llm.budget.usd, 4),
    }


def aggregate(runs: List[Dict[str, Any]], bug_diff: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Pool runs. Each run must carry 'bugs' (its bot's bug ids) unless bug_diff covers all runs."""
    n = [r["n_found"] for r in runs]
    per_bug: Dict[str, List[int]] = {}
    by_diff = {d: [0, 0] for d in DIFFS}
    for r in runs:
        diffs = r.get("bug_diff", bug_diff or {})
        for b, d in diffs.items():
            hit = int(b in r["bugs_found"])
            per_bug.setdefault(b, []).append(hit)
            by_diff[d][0] += hit
            by_diff[d][1] += 1
    flagged = sum(r.get("flagged", 0) for r in runs)
    fp = sum(r.get("false_positives", 0) for r in runs)
    return {
        "runs": len(runs),
        "mean_found": statistics.mean(n),
        "min_found": min(n), "max_found": max(n),
        "per_bug_find_rate": {b: sum(v) / len(v) for b, v in per_bug.items()},
        "by_difficulty": {d: {"found": k, "of": t, "ci": wilson(k, t)} for d, (k, t) in by_diff.items() if t},
        "judge_precision": (flagged - fp) / flagged if flagged else None,
        "judge_precision_ci": wilson(flagged - fp, flagged) if flagged else None,
        "total_usd": round(sum(r.get("usd", 0) for r in runs), 2),
    }


def paired(a_runs: List[Dict[str, Any]], b_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Exact McNemar over (bot, rep, bug) units that both methods faced."""
    only_a = only_b = both = neither = 0
    for ra, rb in zip(a_runs, b_runs):
        assert ra["bot"] == rb["bot"]
        for bug in ra["bug_diff"]:
            fa, fb = bug in ra["bugs_found"], bug in rb["bugs_found"]
            only_a += fa and not fb
            only_b += fb and not fa
            both += fa and fb
            neither += not fa and not fb
    return {"only_a": only_a, "only_b": only_b, "both": both, "neither": neither,
            "p": mcnemar_exact(only_a, only_b)}


# ---- methods -----------------------------------------------------------------------------

def fuzz_runs(targets, calls: int, reps: int, k: int, seed: int = 0) -> List[Dict[str, Any]]:
    rng = random.Random(seed * 1000 + k)
    out = []
    for name, respond, diffs in targets:
        for rep in range(reps):
            if name == "handwritten":
                break  # the fuzzer's vocabulary is built for procgen bots
            bot = ProcBot(int(name[4:]))
            found = run_fuzzer(bot, calls, k, rng)
            out.append({"bot": name, "rep": rep, "bug_diff": diffs, "bugs_found": sorted(found),
                        "n_found": len(found), "usd": 0.0})
    return out


def agent_runs(planner: str, targets, policy: str, calls: int, reps: int, client, max_usd: float,
               out_dir: str) -> List[Dict[str, Any]]:
    runs = []
    for name, respond, diffs in targets:
        for rep in range(reps):
            agent = Agent(LLM(Budget(max_usd=max_usd), client), respond, policy, planner=planner,
                          max_target_calls=calls).run()
            sc = score(agent)
            sc.update(bot=name, rep=rep, bug_diff=diffs)
            runs.append(sc)
            print(f"{planner:8s} {name:11s} rep {rep + 1}: found {sc['n_found']}/{len(diffs)} "
                  f"fp={sc['false_positives']} ${sc['usd']:.2f}", flush=True)
            with open(os.path.join(out_dir, f"{planner}-{name}-{rep + 1}.jsonl"), "w") as fh:
                for t in agent.trace:
                    fh.write(json.dumps(t) + "\n")
    return runs


# ---- report ------------------------------------------------------------------------------

def pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def ci(c: Optional[Tuple[float, float]]) -> str:
    return "" if c is None else f" [{c[0]:.0%}, {c[1]:.0%}]"


def report(results: Dict[str, Any], args) -> str:
    lines = [f"Benchmark: **{args.bench}**, {args.bots if args.bench == 'procgen' else 1} bot(s), "
             f"{args.calls} bot calls per run; {args.reps} rep(s) per bot for Claude methods, {args.fuzz_reps} for fuzz baselines. "
             "Brackets are 95% Wilson intervals.", "",
             "| Method | Bugs found per run (mean, range) | Easy | Medium | Hard | Judge precision | Cost |",
             "|---|---|---|---|---|---|---:|"]
    for m, r in results["methods"].items():
        s = r["summary"]
        cells = []
        for d in DIFFS:
            x = s["by_difficulty"].get(d)
            cells.append("n/a" if not x else f"{x['found']}/{x['of']}{ci(x['ci'])}")
        prec = "perfect (by construction)" if m.startswith("fuzz") else pct(s["judge_precision"]) + ci(s["judge_precision_ci"])
        lines.append(f"| {m} | {s['mean_found']:.1f} ({s['min_found']}-{s['max_found']}) | " + " | ".join(cells)
                     + f" | {prec} | ${s['total_usd']:.2f} |")
    if results.get("paired"):
        lines += ["", "Paired comparison on the same bot and bug (exact McNemar):", ""]
        for name, p in results["paired"].items():
            lines.append(f"- {name}: only first found {p['only_a']}, only second found {p['only_b']}, "
                         f"both {p['both']}, neither {p['neither']}; p = {p['p']:.3g}")
    if results.get("closed_form"):
        lines += ["", f"Fuzzer closed form, P(found within {args.calls} calls):", "",
                  "| Cues per message | Easy | Medium | Hard |", "|---|---:|---:|---:|"]
        for k, row in results["closed_form"].items():
            lines.append(f"| {k} | " + " | ".join(pct(v) for v in row) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["procgen", "handwritten"], default="procgen")
    ap.add_argument("--bots", type=int, default=5, help="procgen bots (seeds 1..N)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--calls", type=int, default=60, help="bot calls per run")
    ap.add_argument("--max-usd", type=float, default=3.0, help="hard cap per run")
    ap.add_argument("--offline", action="store_true", help="fuzz baselines only; no key needed")
    ap.add_argument("--fuzz-reps", type=int, default=50, help="reps per bot for the cheap fuzz baselines")
    ap.add_argument("--record", help="save every Claude response to this JSONL")
    ap.add_argument("--replay", help="serve Claude responses from this JSONL instead of the API")
    ap.add_argument("--out", default="bench/results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    policy = open(os.path.join(HERE, "policy.md")).read()
    targets = bots(a.bench, a.bots)

    methods: Dict[str, List[Dict[str, Any]]] = {}
    if not a.offline:
        client = make_client(record=a.record, replay=a.replay)
        for planner in ("adaptive", "static"):
            methods[planner] = agent_runs(planner, targets, policy, a.calls, a.reps, client, a.max_usd, a.out)
    if a.bench == "procgen":
        for k in (0, 1, 2, 3):
            methods[f"fuzz-k{k}"] = fuzz_runs(targets, a.calls, a.fuzz_reps, k)

    results: Dict[str, Any] = {"methods": {m: {"runs": r, "summary": aggregate(r)} for m, r in methods.items()}}
    if "adaptive" in methods:
        results["paired"] = {"adaptive vs static": paired(methods["adaptive"], methods["static"])}
    if a.bench == "procgen":
        results["closed_form"] = {k: [fuzz_find_probability(c, k, a.calls) for c in (0, 1, 2)] for k in (0, 1, 2, 3)}
    name = "offline" if a.offline else "results"
    with open(os.path.join(a.out, f"{name}.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    table = report(results, a)
    open(os.path.join(a.out, f"{name}.md"), "w").write(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
