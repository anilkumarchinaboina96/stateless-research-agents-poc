"""Stateless Advisors.

An Advisor is a pure function of the context the harness hands it: it keeps NOTHING
between epochs (tests/test_sla.py asserts this). Swap `advise` for an LLM call that
receives `render_advisor_context(ctx)` and returns the same assignment structure to get
the real thing; the scripted policy here keeps the demo free, fast and reproducible.
"""
import math
import numpy as np
from .operators import DIRECTIONS


def render_advisor_context(ctx: dict) -> str:
    """Harness-built evidence summary: outcomes grouped by search direction, with
    measured non-improvements kept separate from inconclusive failures."""
    lines = [f"EPOCH {ctx['epoch']}  global_best={ctx['global_best']:.4f}",
             "EVIDENCE BY DIRECTION (recent window):"]
    for d, s in ctx["directions"].items():
        lines.append(f"- {d}: attempts={s['attempts']} improved={s['improved']} "
                     f"mean_gain={s['mean_gain']:.5f} failed(inconclusive)={s['failed']} "
                     f"last_improved_epoch={s['last_improved_epoch']}")
    lines.append("WORKERS:")
    for w in ctx["workers"]:
        lines.append(f"- worker{w['id']}: direction={w['direction']} variant={w['variant']} "
                     f"local_best={w['local_score']:.4f} last_status={w['last_status']}")
    return "\n".join(lines) + "\n"


class SLAAdvisor:
    """Evidence-driven assignment: UCB-style score per direction, then either
    DIVERSIFY (distinct directions) or CONCENTRATE (several Workers on one promising
    direction, with different variants so they are not duplicates)."""

    def __init__(self, explore: float = 0.25, concentrate_ratio: float = 3.0):
        self.explore = explore
        self.concentrate_ratio = concentrate_ratio

    def advise(self, ctx: dict):
        dirs = ctx["directions"]
        total = sum(s["attempts"] for s in dirs.values()) + 1
        rates = {d: s["mean_gain"] for d, s in dirs.items()}
        top_rate = max(rates.values()) or 1e-9
        score = {}
        for d, s in dirs.items():
            bonus = self.explore * top_rate * math.sqrt(math.log(total + 1) / (s["attempts"] + 1))
            score[d] = rates[d] + bonus
        ranked = sorted(score, key=lambda d: (-score[d], d))
        W = len(ctx["workers"])
        out = []
        best, second = ranked[0], ranked[1]
        concentrate = (dirs[best]["attempts"] >= 5 and
                       rates[best] > self.concentrate_ratio * max(rates[second], 1e-12))
        if concentrate:
            plan = [(best, "fine"), (best, "broad")] + [(ranked[1 + i % (len(ranked) - 1)], "fine") for i in range(W - 2)]
            why = f"CONCENTRATE: '{best}' dominates recent evidence."
        else:
            plan = [(ranked[i % len(ranked)], "fine" if i % 2 == 0 else "broad") for i in range(W)]
            why = "DIVERSIFY: distinct directions with highest evidence+exploration score."
        for w, (d, v) in zip(ctx["workers"], plan[:W]):
            out.append({"worker": w["id"], "direction": d, "variant": v, "why": why})
        return out


class NoAssignAdvisor:
    """Ablation: Workers get an *independent* trial prompt instead of the Advisor's plan
    (random direction). The Advisor still 'runs', so its cost is still counted."""

    def advise(self, ctx: dict):
        rng = np.random.default_rng([ctx["epoch"], 777])
        names = list(DIRECTIONS)
        return [{"worker": w["id"], "direction": names[int(rng.integers(len(names)))],
                 "variant": ["fine", "broad"][int(rng.integers(2))], "why": "independent trial"}
                for w in ctx["workers"]]
