"""Baseline: a *stateful* autonomous swarm (in the spirit of CORAL / SwarmResearch).

Each agent keeps ONE long-running conversation: it replays its whole history on every
step (up to the compaction cap), picks its own next direction from that history only,
and nobody assigns work. Same Workers (operators), same failure rate, same protected
evaluator, same per-trial work cost as SLA.
"""
import numpy as np
from .operators import DIRECTIONS
from .tokens import Costs, count
from .workers import run_worker


def run_stateful_swarm(task, budget_tokens, n_workers=3, moves=150, seed=0,
                       fail_prob=0.04, costs=None, eps=0.3, sync_after=5):
    c = costs or Costs()
    start = task.initial(seed)
    _, s0 = task.evaluate(start)
    gbest = (list(map(int, start)), s0)
    names = list(DIRECTIONS)
    agents = [{"tour": list(map(int, start)), "score": s0, "hist": {d: [] for d in names},
               "hist_tokens": count(task.spec()), "stall": 0} for _ in range(n_workers)]
    tokens, trials, step = 0, 0, 0
    traj = [(0, 0, s0)]
    while tokens < budget_tokens:
        for i, a in enumerate(agents):
            rng = np.random.default_rng([seed, step, i, 99])
            # direction chosen from the agent's OWN history (no global view, no assignment)
            if rng.random() < eps or all(len(v) == 0 for v in a["hist"].values()):
                d = names[int(rng.integers(len(names)))]
            else:
                d = max(names, key=lambda x: (np.mean(a["hist"][x]) if a["hist"][x] else 0.0))
            v = ["fine", "broad"][int(rng.integers(2))]
            tokens += min(a["hist_tokens"], c.context_cap) + c.work_tokens + c.worker_out   # history replay
            out = run_worker(task, a["tour"], d, v, rng, moves, fail_prob)
            ok, score = task.evaluate(out)
            gain = 0.0
            if ok and score < a["score"] - 1e-12:
                gain = a["score"] - score
                a["tour"], a["score"], a["stall"] = list(map(int, out)), score, 0
                if score < gbest[1] - 1e-12:
                    gbest = (list(map(int, out)), score)
            else:
                a["stall"] += 1
            a["hist"][d].append(gain)          # failures look like non-improvements to a stateful agent
            a["hist_tokens"] += c.transcript
            if a["stall"] >= sync_after and gbest[1] < a["score"]:   # pulls shared best from notes
                a["tour"], a["score"], a["stall"] = list(gbest[0]), gbest[1], 0
            trials += 1
            traj.append((tokens, trials, gbest[1]))
            if tokens >= budget_tokens:
                break
        step += 1
    return {"traj": traj, "trials": trials, "tokens": tokens, "best": gbest[1]}
