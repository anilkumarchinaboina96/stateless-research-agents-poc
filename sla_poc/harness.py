"""The SLA harness: it OWNS the research state and rebuilds a fresh, role-specific
context for every Advisor epoch and every Worker trial. No agent keeps a conversation.
"""
import json
import numpy as np
from .operators import DIRECTIONS
from .tokens import Costs, count
from .advisor import render_advisor_context
from .workers import run_worker, render_worker_context

WINDOW_EPOCHS = 10


class Harness:
    def __init__(self, task, n_workers=3, trials_per_epoch=3, moves=150, seed=0,
                 fail_prob=0.04, costs=None, worker_fn=None, meter=None):
        self.task, self.W, self.T = task, n_workers, trials_per_epoch
        self.moves, self.seed, self.fail_prob = moves, seed, fail_prob
        self.costs = costs or Costs()
        # Optional LLM mode: worker_fn(task, tour, assignment, ctx_text) -> candidate;
        # meter reports REAL API token usage (otherwise the char/4 cost model is used).
        self.worker_fn, self.meter = worker_fn, meter
        start = task.initial(seed)
        _, s0 = task.evaluate(start)
        # ---- research state (everything that persists lives here) ----
        self.epoch = 0
        self.global_best = (list(map(int, start)), s0)
        names = list(DIRECTIONS)
        self.workers = [{"id": i, "direction": names[i % len(names)], "variant": "fine",
                         "tour": list(map(int, start)), "score": s0, "last_status": "none"}
                        for i in range(n_workers)]
        self.records = []          # full chronological record (Advisor never reads it raw)
        self.tokens = {"advisor": 0, "worker": 0}
        self.trials = 0
        self.traj = [(0, 0, s0)]   # (cumulative tokens, trials, global best)

    # ------------------------------------------------------------------ contexts
    def advisor_context(self):
        recent = [r for r in self.records if r["epoch"] >= self.epoch - WINDOW_EPOCHS]
        dirs = {}
        for d in DIRECTIONS:
            rs = [r for r in recent if r["direction"] == d]
            meas = [r for r in rs if r["status"] != "failed"]
            imp = [r for r in meas if r["status"] == "improved"]
            allimp = [r["epoch"] for r in self.records if r["direction"] == d and r["status"] == "improved"]
            dirs[d] = {"attempts": len(meas), "improved": len(imp),
                       "mean_gain": (sum(r["gain"] for r in imp) / len(meas)) if meas else 0.0,
                       "failed": len(rs) - len(meas),
                       "last_improved_epoch": max(allimp) if allimp else -1}
        return {"epoch": self.epoch, "global_best": self.global_best[1], "directions": dirs,
                "workers": [{"id": w["id"], "direction": w["direction"], "variant": w["variant"],
                             "local_score": w["score"], "last_status": w["last_status"]}
                            for w in self.workers]}

    # ------------------------------------------------------------------ main loop
    def run(self, advisor, budget_tokens):
        while self.tokens["advisor"] + self.tokens["worker"] < budget_tokens:
            self.step_epoch(advisor)
        return self

    def step_epoch(self, advisor):
        c = self.costs
        ctx = self.advisor_context()
        m0 = self.meter.total if self.meter else 0
        plan = {a["worker"]: a for a in advisor.advise(ctx)}
        if self.meter:
            self.tokens["advisor"] += self.meter.total - m0
        else:
            self.tokens["advisor"] += count(render_advisor_context(ctx)) + count(self.task.spec()) + c.advisor_out
        for w in self.workers:
            a = plan[w["id"]]
            if (a["direction"], a["variant"]) != (w["direction"], w["variant"]):
                # redirected: restart from the global best; a new direction may start worse
                w["tour"], w["score"] = list(self.global_best[0]), self.global_best[1]
                w["direction"], w["variant"] = a["direction"], a["variant"]
            for t in range(self.T):
                self._trial(w, a, t)
        self.epoch += 1

    def _trial(self, w, assignment, t):
        c = self.costs
        feedback = f"previous status={w['last_status']} local_score={w['score']:.4f}"
        ctx_text = render_worker_context(self.task, assignment, w["tour"], feedback)
        rng = np.random.default_rng([self.seed, self.epoch, w["id"], t])
        if self.worker_fn:
            m0 = self.meter.total
            out = self.worker_fn(self.task, w["tour"], assignment, ctx_text)
            self.tokens["worker"] += self.meter.total - m0
        else:
            self.tokens["worker"] += count(ctx_text) + c.work_tokens + c.worker_out
            out = run_worker(self.task, w["tour"], w["direction"], w["variant"], rng, self.moves, self.fail_prob)
        ok, score = self.task.evaluate(out)            # protected evaluator, never the agent's claim
        before = w["score"]
        if not ok:
            status, gain = "failed", 0.0
        elif score < before - 1e-12:
            status, gain = "improved", before - score
            w["tour"], w["score"] = list(map(int, out)), score
            if score < self.global_best[1] - 1e-12:
                self.global_best = (list(map(int, out)), score)
        else:
            status, gain = "non_improved", 0.0
        w["last_status"] = status
        self.trials += 1
        self.records.append({"epoch": self.epoch, "worker": w["id"], "direction": w["direction"],
                             "variant": w["variant"], "status": status, "gain": gain})
        self.traj.append((self.tokens["advisor"] + self.tokens["worker"], self.trials, self.global_best[1]))

    # ------------------------------------------------------------------ checkpointing
    def save(self, path):
        state = {k: getattr(self, k) for k in
                 ("epoch", "global_best", "workers", "records", "tokens", "trials", "traj")}
        with open(path, "w") as f:
            json.dump(state, f)

    def load(self, path):
        with open(path) as f:
            state = json.load(f)
        for k, v in state.items():
            setattr(self, k, [tuple(x) for x in v] if k == "traj" else v)
        self.global_best = (state["global_best"][0], state["global_best"][1])
        return self
