"""Run:  python -m unittest discover -s tests -v"""
import copy
import os
import tempfile
import unittest
import numpy as np
from sla_poc.task import TSPTask
from sla_poc.harness import Harness
from sla_poc.advisor import SLAAdvisor, render_advisor_context
from sla_poc.baseline import run_stateful_swarm
from sla_poc.tokens import count
from sla_poc.workers import render_worker_context


class TestSLA(unittest.TestCase):
    def setUp(self):
        self.task = TSPTask(40, 1)

    def test_advisor_is_stateless(self):
        h = Harness(self.task, seed=1, moves=30).run(SLAAdvisor(), 300_000)
        ctx = h.advisor_context()
        adv = SLAAdvisor()
        before = copy.deepcopy(adv.__dict__)
        a1, a2 = adv.advise(ctx), adv.advise(ctx)
        self.assertEqual(a1, a2)                        # pure function of its context
        self.assertEqual(before, adv.__dict__)          # nothing accumulated between calls

    def test_checkpoint_resume_matches_continuous_run(self):
        direct = Harness(self.task, seed=3, moves=30).run(SLAAdvisor(), 600_000)
        part = Harness(self.task, seed=3, moves=30).run(SLAAdvisor(), 300_000)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ck.json")
            part.save(p)
            resumed = Harness(self.task, seed=3, moves=30).load(p).run(SLAAdvisor(), 600_000)
        self.assertAlmostEqual(direct.global_best[1], resumed.global_best[1], places=9)
        self.assertEqual(direct.trials, resumed.trials)

    def test_harness_rejects_invalid_candidates(self):
        h = Harness(self.task, seed=2, moves=30, fail_prob=1.0).run(SLAAdvisor(), 200_000)
        self.assertTrue(all(r["status"] == "failed" for r in h.records))
        self.assertTrue(self.task.is_valid(h.global_best[0]))      # state never corrupted

    def test_failures_are_not_counted_as_negative_evidence(self):
        h = Harness(self.task, seed=2, moves=30, fail_prob=0.5).run(SLAAdvisor(), 300_000)
        ctx = h.advisor_context()
        for s in ctx["directions"].values():
            self.assertIn("failed", s)
        n_fail = sum(s["failed"] for s in ctx["directions"].values())
        self.assertGreater(n_fail, 0)

    def test_worker_context_is_bounded_and_isolated(self):
        h = Harness(self.task, seed=1, moves=30).run(SLAAdvisor(), 200_000)
        w = h.workers[0]
        text = render_worker_context(self.task, {"direction": "two_opt", "variant": "fine"}, w["tour"], "x")
        self.assertNotIn("worker1", text)               # no view of other Workers
        small = count(text)
        h.run(SLAAdvisor(), 600_000)                    # run much longer...
        text2 = render_worker_context(self.task, {"direction": "two_opt", "variant": "fine"}, h.workers[0]["tour"], "x")
        self.assertLess(abs(count(text2) - small), 20)  # ...context size does not grow with the run

    def test_advisor_context_is_compact(self):
        h = Harness(self.task, seed=1, moves=30).run(SLAAdvisor(), 600_000)
        self.assertLess(count(render_advisor_context(h.advisor_context())), 1500)
        self.assertGreater(len(h.records), 100)         # full record kept by the harness, not shown

    def test_stateful_replay_cost_grows_until_cap(self):
        r = run_stateful_swarm(self.task, 400_000, moves=30)
        steps = np.diff([t[0] for t in r["traj"]])
        self.assertGreater(steps[-1], steps[0])         # per-step cost rises as history accumulates


class TestLLMMode(unittest.TestCase):
    """No API key needed: uses a fake client to test parsing, fallbacks and metering."""
    def _fake(self, reply):
        from sla_poc.llm import Meter
        m = Meter()
        class C:
            meter = m
            def chat(self, messages, system=""):
                m.total += 100
                return reply
        return C(), m

    def test_garbage_advisor_reply_falls_back_safely(self):
        from sla_poc.llm import LLMAdvisor
        client, _ = self._fake("sorry, I cannot do that")
        task = TSPTask(30, 1)
        ctx = Harness(task, seed=1, moves=10).advisor_context()
        plan = LLMAdvisor(client).advise(ctx)
        self.assertEqual(len(plan), 3)

    def test_garbage_worker_reply_is_rejected_by_evaluator(self):
        from sla_poc.llm import make_llm_worker
        client, m = self._fake("no json here")
        task = TSPTask(30, 1)
        h = Harness(task, seed=1, meter=m, worker_fn=make_llm_worker(client))
        h.step_epoch(__import__("sla_poc.advisor", fromlist=["SLAAdvisor"]).SLAAdvisor())
        self.assertTrue(all(r["status"] == "failed" for r in h.records))
        self.assertTrue(task.is_valid(h.global_best[0]))
        self.assertGreater(h.tokens["worker"], 0)       # real-usage metering is wired in


if __name__ == "__main__":
    unittest.main()
