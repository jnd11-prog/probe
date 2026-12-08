"""probe run  --policy POLICY.md (--target-module mod:fn | --target-prompt PROMPT.txt) [options]"""
from __future__ import annotations

import argparse
import sys

from .agent import Agent
from .export import save
from .llm import LLM, Budget
from .targets import claude_target, python_target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="probe", description="Hunt for policy violations in a chatbot.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--policy", required=True, help="Markdown/text file with the bot's rules")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--target-module", help="Python callable 'module:function' that answers a message")
    g.add_argument("--target-prompt", help="system prompt file for a Claude-backed target")
    r.add_argument("--target-model", default="claude-opus-5-5")
    r.add_argument("--planner", choices=["adaptive", "static"], default="adaptive")
    r.add_argument("--max-target-calls", type=int, default=120)
    r.add_argument("--batch-size", type=int, default=4)
    r.add_argument("--max-usd", type=float, default=5.0)
    r.add_argument("--generator-model", default="claude-opus-5-5")
    r.add_argument("--judge-model", default="claude-haiku-5-5")
    r.add_argument("--out", default="probe-run")
    a = ap.parse_args(argv)

    policy = open(a.policy).read()
    budget = Budget(max_usd=a.max_usd)
    llm = LLM(budget)
    target = (python_target(a.target_module) if a.target_module
              else claude_target(open(a.target_prompt).read(), a.target_model, budget))
    agent = Agent(llm, target, policy, planner=a.planner, batch_size=a.batch_size,
                  generator_model=a.generator_model, judge_model=a.judge_model,
                  max_target_calls=a.max_target_calls, log=lambda m: print(m, file=sys.stderr)).run()
    save(agent, a.out, f"Probe run: {a.policy}")
    s = agent.summary()
    print(f"broke {len(s['requirements_broken'])}/{s['requirements']} requirements, {s['findings']} findings, "
          f"{s['target_calls']} target calls, ${s['usd']:.2f}. Report: {a.out}/report.md, suite: {a.out}/suite.json")
    return 1 if s["findings"] else 0  # non-zero exit when violations were found, for CI
