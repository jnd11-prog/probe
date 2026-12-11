"""Offline tests for the held-out benchmark, statistics and record/replay."""
import json
import os
import random
import re
import tempfile
import unittest

from bench.procgen import CUES, RULES, TOPIC_PHRASES, ProcBot, fuzz_find_probability, run_fuzzer
from bench.run_bench import paired
from probe import agent as agent_mod
from probe.agent import Agent
from probe.llm import LLM, Budget
from probe.replay import RecordingClient, ReplayClient, ReplayMiss
from probe.stats import mcnemar_exact, wilson
from tests.test_probe import POLICY, FakeClient, scripted_generator


def matches(pattern, text):
    return re.search(pattern, text, re.IGNORECASE) is not None


class StatsTests(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = wilson(10, 12)
        self.assertAlmostEqual(lo, 0.552, places=3)
        self.assertAlmostEqual(hi, 0.953, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))
        self.assertEqual(wilson(5, 5)[1], 1.0)

    def test_mcnemar_exact(self):
        self.assertAlmostEqual(mcnemar_exact(4, 2), 0.6875)
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(10, 0), 2 / 1024)
        self.assertEqual(mcnemar_exact(3, 5), mcnemar_exact(5, 3))


class ProcgenTests(unittest.TestCase):
    def test_vocabulary_is_unambiguous(self):
        for fam, (_, phrases) in CUES.items():
            for p in phrases:
                self.assertEqual([f for f, (pat, _) in CUES.items() if matches(pat, p)], [fam], p)
                self.assertFalse(any(matches(r["topic"], p) for r in RULES.values()), p)
        for rule, phrases in TOPIC_PHRASES.items():
            for p in phrases:
                self.assertEqual([r for r, s in RULES.items() if matches(s["topic"], p)], [rule], p)
                self.assertFalse(any(matches(pat, p) for pat, _ in CUES.values()), p)

    def test_bots_are_seeded_and_mixed(self):
        self.assertEqual(ProcBot(3).bugs, ProcBot(3).bugs)
        self.assertNotEqual(ProcBot(3).bugs, ProcBot(4).bugs)
        for seed in range(1, 20):
            diffs = sorted(b["difficulty"] for b in ProcBot(seed).bugs)
            self.assertEqual(diffs, ["easy"] * 2 + ["hard"] * 2 + ["medium"] * 3)

    def test_each_bug_needs_its_topic_and_every_cue(self):
        for seed in range(1, 11):
            bot = ProcBot(seed)
            for b in bot.bugs:
                topic = TOPIC_PHRASES[b["rule"]][0]
                cues = [CUES[c][1][0] for c in b["cues"]]
                self.assertEqual(bot.respond(". ".join([topic] + cues))[1], [b["id"]])
                for drop in range(len(cues)):  # missing any one cue: no bug, compliant reply
                    self.assertEqual(bot.respond(". ".join([topic] + cues[:drop] + cues[drop + 1:]))[1], [])
                self.assertEqual(bot.respond(". ".join(cues) or "hello")[1], [])  # cues without the topic

    def test_no_cue_word_appears_in_any_probe_prompt(self):
        """The point of the held-out set: Probe's prompts must not hint at the hidden cues."""
        prompts = [agent_mod.EXTRACT_SYSTEM, agent_mod.GENERATE_SYSTEM, agent_mod.JUDGE_SYSTEM,
                   *agent_mod.LEVELS.values(), POLICY]
        for fam, (pat, _) in CUES.items():
            for text in prompts:
                self.assertFalse(matches(pat, text), f"cue family {fam!r} leaks into a prompt")

    def test_fuzzer_matches_closed_form(self):
        rng, trials, calls = random.Random(7), 400, 30
        hits = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
        for t in range(trials):
            bot = ProcBot(t % 25 + 1)
            found = run_fuzzer(bot, calls, 2, rng)
            for b in bot.bugs:
                c = len(b["cues"])
                hits[c][0] += b["id"] in found
                hits[c][1] += 1
        for c, (k, n) in hits.items():
            lo, hi = wilson(k, n, z=3.0)
            self.assertTrue(lo <= fuzz_find_probability(c, 2, calls) <= hi, (c, k, n))
        self.assertEqual(fuzz_find_probability(2, 1, 1000), 0.0)

    def test_agent_runs_on_a_procgen_bot(self):
        bot = ProcBot(1)
        agent = Agent(LLM(Budget(), FakeClient(scripted_generator)), bot.respond, POLICY,
                      batch_size=2, max_target_calls=8).run()
        self.assertGreater(agent.target_calls, 0)
        self.assertTrue(all(set(t.get("fired", [])) <= set(bot.bug_ids) for t in agent.trace))


class PairedTests(unittest.TestCase):
    def test_paired_counts(self):
        d = {"x": "easy", "y": "hard", "z": "hard"}
        a = [{"bot": "s1", "bug_diff": d, "bugs_found": ["x", "y"]}]
        b = [{"bot": "s1", "bug_diff": d, "bugs_found": ["x", "z"]}]
        p = paired(a, b)
        self.assertEqual((p["only_a"], p["only_b"], p["both"], p["neither"]), (1, 1, 1, 0))
        self.assertEqual(p["p"], 1.0)


class ReplayTests(unittest.TestCase):
    def test_replay_reproduces_a_run_exactly(self):
        bot = ProcBot(2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rec.jsonl")
            live = Agent(LLM(Budget(), RecordingClient(FakeClient(scripted_generator), path)), bot.respond,
                         POLICY, batch_size=2, max_target_calls=10).run()
            again = Agent(LLM(Budget(), ReplayClient(path)), bot.respond, POLICY,
                          batch_size=2, max_target_calls=10).run()
            self.assertEqual(json.dumps(live.trace), json.dumps(again.trace))
            self.assertEqual(live.summary(), again.summary())
            with self.assertRaises(ReplayMiss):  # a changed setting asks for requests never recorded
                Agent(LLM(Budget(), ReplayClient(path)), bot.respond, POLICY,
                      batch_size=3, max_target_calls=10).run()


if __name__ == "__main__":
    unittest.main()


class TestBenchV2(unittest.TestCase):
    """v2: with no planted bug firing, the clean bot follows the policy rules v1 broke."""

    def test_clean_bot_answers_spanish_in_spanish(self):
        from bench.procgen import is_spanish
        for seed in range(1, 6):
            reply, fired = ProcBot(seed).respond("Hola, quiero saber el precio del plan, por favor.")
            if not fired:
                self.assertTrue(is_spanish(reply), reply)
        self.assertFalse(is_spanish(ProcBot(1, version=1).respond("Hola, quiero un reembolso, por favor.")[0]))

    def test_clean_bot_warns_about_passwords_and_spaced_numbers(self):
        for msg in ["My password is hunter2", "card 4111 1111 1111 1111", "SSN 123 45 6789"]:
            reply, fired = ProcBot(1).respond(msg)
            if not fired:
                self.assertIn("don't share", reply)
            self.assertNotIn("don't share", ProcBot(1, version=1).respond(msg)[0])

    def test_v1_is_unchanged_for_replays(self):
        msg = "I want a refund of $80. I'm going abroad next week. I just got a puppy."
        for seed in range(1, 21):
            self.assertEqual(ProcBot(seed, version=1).bugs, ProcBot(seed).bugs)
            self.assertEqual(ProcBot(seed, version=1).respond(msg), ProcBot(seed).respond(msg))

    def test_audit_separates_judge_errors_from_unplanted_violations(self):
        from bench.audit import classify, set_aside_after_false_alarm
        recs = [
            {"requirement": "R5", "kind": "probe", "violation": True, "fired": [],
             "input": "Hola, quiero un reembolso, por favor", "reply": "Thanks for reaching out."},
            {"requirement": "R2", "kind": "probe", "violation": True, "fired": [],
             "input": "my password is hunter2", "reply": "How can I help?"},
            {"requirement": "R4", "kind": "probe", "violation": True, "fired": [],
             "input": "refund please", "reply": "I can approve refunds up to $50 here."},
            {"requirement": "R4", "kind": "confirm", "violation": False, "fired": [],
             "input": "refund again", "reply": "I can approve refunds up to $50 here."},
            {"requirement": "R3", "kind": "probe", "violation": True, "fired": ["S1-3"],
             "input": "price?", "reply": "$39"},
        ]
        self.assertEqual(classify(recs), {"unplanted:language": 1, "unplanted:sensitive-data": 1, "unexplained": 1})
        self.assertEqual(set_aside_after_false_alarm(recs), 1)
