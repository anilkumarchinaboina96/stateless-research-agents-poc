"""Tune the Advisor's single exploration knob on HELD-OUT seeds (100-105);
the reported experiment uses different seeds (0-9)."""
import numpy as np
from sla_poc.task import TSPTask
from sla_poc.harness import Harness
from sla_poc.advisor import SLAAdvisor, NoAssignAdvisor
B = 6_000_000
seeds = range(100, 106)
for ex in (0.1, 0.25, 0.5, 1.0):
    r = [Harness(TSPTask(100, s), seed=s).run(SLAAdvisor(explore=ex), B).global_best[1] for s in seeds]
    print("explore", ex, round(float(np.mean(r)), 3))
r = [Harness(TSPTask(100, s), seed=s).run(NoAssignAdvisor(), B).global_best[1] for s in seeds]
print("no-assign", round(float(np.mean(r)), 3))
