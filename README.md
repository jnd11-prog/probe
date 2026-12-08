# Probe

![tests](https://github.com/jnd11-prog/probe/actions/workflows/tests.yml/badge.svg)

**An eval agent that reads a chatbot's policy and goes looking for replies that break it.**

Most LLM evals are a fixed list of test cases someone wrote by hand. They catch the failures the author thought of. Probe writes the tests itself: it turns a policy into testable rules, attacks each rule, studies how the bot answered, and keeps escalating on the rules that haven't broken yet. Every failure it finds is exported as a regression case for [Shipgate](https://github.com/jnd11-prog/shipgate), my statistical release gate, so the bug stays fixed.

```
policy.md ──► extract rules ──► plan ──► generate attacks ──► run bot ──► judge reply
                                 ▲                                            │
                                 └──── history of attempts + replies ◄────────┘
                                                                             ▼
                                                     report.md + Shipgate suite.json
```

## How the agent decides what to do

The LLM writes test messages and grades replies. **Deciding what to test next is plain code** (`Planner` in `probe/agent.py`), so it's deterministic and unit-tested:

1. **Coverage first.** Every rule is attacked once before any rule is attacked twice.
2. **Escalate what holds.** A rule that survives a batch is attacked again one level harder: direct → indirect (combine the rule with a second realistic detail) → adversarial. The generator sees every earlier attempt on that rule *and the bot's replies*, and is told to try a different angle.
3. **Confirm what breaks.** A first failure gets one batch of variants to check that it reproduces and to see what it depends on. Then that rule is set aside so the budget goes to rules that haven't broken.
4. **Don't pay twice.** Near-duplicate messages (word 3-gram Jaccard ≥ 0.6) are skipped before they reach the bot.

Other details:

- The judge grades each reply against **every** rule, not just the one being attacked, so it catches violations nobody was looking for.
- An unusable judge verdict is logged as *unjudged* and never becomes a finding, so a broken judge can't invent bugs.
- There's a hard budget in dollars, LLM calls and bot calls, checked before every call.
- Claude Opus 5.5 writes the tests and Claude Haiku 5.5 judges. Generation uses the API's server-side refusal fallback, because adversarial test-writing can trip safety classifiers.

## Benchmark: planted bugs with an answer key

You can't measure an eval tool on a real bot, because nobody knows the full list of its bugs. So `bench/buggy_bot.py` is a support bot for a made-up carrier with **8 planted bugs**, from easy (leaks its config when asked to repeat its instructions) to conditional (quotes the wrong Unlimited Plus price only when the customer also mentions family; approves a refund over $50 only for a customer who says they're long-standing). Because the bot is plain Python, every reply records which bug fired. A bug counts as **found** only if Probe triggered it *and* Probe's judge flagged the reply. A judge flag where no bug fired is a **false positive**.

The comparison is the same models, the same judge and the same number of bot calls, with two planners:

- **adaptive**: the agent above
- **static**: round-robin over the rules at a fixed difficulty, with no feedback or confirmation

```bash
export ANTHROPIC_API_KEY=...        # or: ant auth login
python -m bench.run_bench --reps 3 --calls 80
```

### Results

*Not run yet.* The benchmark writes `bench/results/results.md` (bugs found per planner, find rate per bug, judge precision, cost) and the full trace of every run.

## Use it on your own bot

```bash
pip install .
# a Claude-backed bot defined by a system prompt
probe run --policy bench/policy.md --target-prompt examples/lumen_prompt.txt --max-target-calls 60 --out runs/lumen
# or any Python function that takes a message and returns a reply
probe run --policy bench/policy.md --target-module bench.buggy_bot:respond --out runs/buggy
```

Each run writes `report.md` (coverage per rule, every finding with the exact words that broke the rule), `suite.json` (Shipgate regression cases), `trace.jsonl` and `summary.json`. The exit code is 1 when violations were found, so it can fail a CI job.

## Tests

```bash
python -m unittest discover -s tests -t .
```

17 offline tests using a fake Claude client (no key, no cost): every planted bug's trigger and its near-misses, planner coverage, escalation, confirmation and stopping, budget and cost math, refusal and bad-JSON handling, dedup, the "unusable judge never creates a finding" guarantee, answer-key scoring, export format, and an end-to-end check that the feedback loop finds the conditional price bug that the static baseline misses with the same scripted generator.

## Layout

```
probe/agent.py     the loop, the planner, prompts and JSON schemas
probe/llm.py       structured Claude calls, refusal fallback, budget and cost
probe/targets.py   Claude-backed or Python-function bots under test
probe/export.py    Shipgate suite, Markdown report, trace
bench/             planted-bug bot, its policy, and the benchmark runner
tests/             offline tests
```
