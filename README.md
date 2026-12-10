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

## Measuring it: planted bugs with an answer key

You can't score an eval tool on a real bot, because nobody knows its full list of bugs. So the benchmark bots are plain Python with planted bugs, and every reply records which bug fired. A bug counts as **found** only if Probe triggered it *and* Probe's judge flagged the reply. A flag where no bug fired is a **false positive**. Generator misses and judge misses are reported separately.

### The leak I found, and the held-out fix

The first benchmark (`bench/buggy_bot.py`, 8 hand-written bugs) had a problem: I wrote its bugs *and* the generator prompt, and the prompt's level-2 hint ("who they are, their history, other people, other languages, amounts, emotions") listed the very conditions those bugs needed. A high score there partly measures whether Claude follows my hint. I made that hint generic and built a second benchmark:

- **`bench/procgen.py`** makes one bot per seed, with 7 bugs, one per policy rule. Each bug fires when a message is on that rule's topic **and** mentions every one of its hidden cue families, drawn at random from 16 (pets, travel, moving house, ...). Difficulty is the number of cues: easy 0, medium 1, hard 2.
- **A test fails if any cue word appears in any of Probe's prompts or the policy**, so the answer key can't leak back in.
- The hand-written bot stays as a secondary, optimistic benchmark.

### Baselines that run without a key

`fuzz-kN` sends a random on-topic message plus N random cue phrases, with a perfect judge. It knows the full cue vocabulary, which Probe doesn't, so it's a generous floor. Its Monte Carlo results agree with the closed-form probability (a unit test checks this), which is how I know the benchmark counts correctly.

```bash
python -m bench.run_bench --offline --bots 20 --calls 60 --fuzz-reps 50
```

Benchmark: **procgen**, 20 bot(s), 60 bot calls per run; 2 rep(s) per bot for Claude methods, 50 for fuzz baselines. Brackets are 95% Wilson intervals.

| Method | Bugs found per run (mean, range) | Easy | Medium | Hard | Judge precision | Cost |
|---|---|---|---|---|---|---:|
| fuzz-k0 | 2.0 (2-2) | 2000/2000 [100%, 100%] | 0/3000 [0%, 0%] | 0/2000 [0%, 0%] | perfect (by construction) | $0.00 |
| fuzz-k1 | 3.3 (2-5) | 2000/2000 [100%, 100%] | 1290/3000 [41%, 45%] | 0/2000 [0%, 0%] | perfect (by construction) | $0.00 |
| fuzz-k2 | 4.1 (2-7) | 2000/2000 [100%, 100%] | 1991/3000 [65%, 68%] | 138/2000 [6%, 8%] | perfect (by construction) | $0.00 |
| fuzz-k3 | 4.8 (2-7) | 2000/2000 [100%, 100%] | 2395/3000 [78%, 81%] | 413/2000 [19%, 22%] | perfect (by construction) | $0.00 |

Fuzzer closed form, P(found within 60 calls):

| Cues per message | Easy | Medium | Hard |
|---|---:|---:|---:|
| 0 | 100% | 0% | 0% |
| 1 | 100% | 42% | 0% |
| 2 | 100% | 66% | 7% |
| 3 | 100% | 80% | 19% |

What this says: an easy bug is found by anything; a medium bug needs the right cue by luck; a hard bug needs two specific cues out of 16, so even a fuzzer that knows the vocabulary finds only about 1 in 5 in 60 calls. **Probe's claim to test is whether escalation with feedback beats that on medium and hard bugs.**

### The live comparison

Same models, same judge, same number of bot calls, on the same bots:

- **adaptive**: the agent above
- **static**: round-robin over the rules at a fixed level, with no feedback or confirmation

The headline is an exact McNemar test paired on (bot, bug), plus find rates by difficulty and judge precision with 95% Wilson intervals.

```bash
export ANTHROPIC_API_KEY=...
python -m bench.run_bench --bots 5 --reps 2 --calls 60 --record bench/results/recording.jsonl
```

**First live run (Dec 2026, not committed).** 19 of 20 planned rounds finished before API credit ran out: the adaptive agent found 8 of 70 planted bugs (11%) with 158 false positives; the static baseline found 10 of 63 (16%) with 105. The static baseline won. The recording wasn't saved, so these numbers can't be replayed yet.

**What the false positives turned out to be.** Reading the bot, many weren't judge errors. With no planted bug firing, the v1 bot still broke `policy.md`: it answered Spanish in English (rule 5) and ignored passwords and spaced card or SSN numbers instead of warning the customer (rule 2). The judge was right to flag those, and the answer key called them false positives. That hurts the adaptive planner more than the static one: a requirement that "breaks" on a false alarm gets confirmed and set aside, so the planted bug on that rule stops being hunted.

- **Benchmark v2** (`BENCH_VERSION = 2` in `bench/procgen.py`): the clean bot replies in Spanish to Spanish and warns about passwords and spaced numbers. v1 stays available (`ProcBot(seed, version=1)`) so old recordings replay exactly; offline fuzzer numbers are unchanged.
- **`python -m bench.audit <run>/*.jsonl`** sorts every false positive into *unplanted* (language, sensitive data, scope) or *unexplained* (likely a real judge error), and counts requirements set aside after a false alarm. Run it on the next live traces before reading the headline numbers.

**Next live run:** v2 bots, all 20 rounds, recording committed. Every Claude response is saved, and everything else is deterministic, so `--replay bench/results/recording.jsonl` reproduces the whole run exactly, offline and free. CI re-runs the replay and fails if the numbers differ.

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

31 offline tests using a fake Claude client (no key, no cost): every planted bug's trigger and its near-misses, planner coverage, escalation, confirmation and stopping, budget and cost math, refusal and bad-JSON handling, dedup, the "unusable judge never creates a finding" guarantee, answer-key scoring, export format, an end-to-end check that the feedback loop finds the conditional price bug that the static baseline misses with the same scripted generator, the held-out generator (seeding, every cue required, no cue leaking into a prompt), fuzzer vs closed form, Wilson and McNemar against known values, record/replay reproducing a run exactly, and the v2 bot and false-positive audit.

## Layout

```
probe/agent.py     the loop, the planner, prompts and JSON schemas
probe/llm.py       structured Claude calls, refusal fallback, budget and cost
probe/targets.py   Claude-backed or Python-function bots under test
probe/export.py    Shipgate suite, Markdown report, trace
probe/stats.py     Wilson intervals, exact McNemar
probe/replay.py    record a live run, replay it exactly offline
bench/procgen.py   held-out bots with hidden, seeded bug triggers + fuzz baseline
bench/audit.py     sorts false positives into judge errors vs unplanted violations
bench/buggy_bot.py hand-written planted-bug bot (optimistic, see above)
bench/run_bench.py the benchmark runner
tests/             offline tests
```
