"""Compare SLA vs a stateful LLM swarm with a REAL model.

  export ANTHROPIC_API_KEY=sk-ant-...
  python run_llm_experiment.py --budget 400000 --instances 3 --cities 25 --model claude-haiku-5-5
  python run_llm_experiment.py --mock      # offline dry run with a fake LLM (no key, no cost)

Budget is in REAL API tokens (input + output) PER METHOD PER INSTANCE. Start small:
cost ~= instances x 2 methods x budget tokens x your model's price.
"""
import argparse
import json
import numpy as np
from sla_poc.task import TSPTask
from sla_poc.harness import Harness
from sla_poc.advisor import SLAAdvisor
from sla_poc.llm import Meter, LLMClient, LLMAdvisor, make_llm_worker, run_stateful_llm_swarm


class MockClient:
    """Fake LLM for dry runs/tests: a deterministic 'model' that sometimes improves the tour."""
    def __init__(self, meter, task_ref):
        self.meter, self.task, self.rng = meter, task_ref, np.random.default_rng(0)

    def chat(self, messages, system=""):
        text = " ".join(m["content"] for m in messages)
        self.meter.total += len(text) // 4 + 60
        self.meter.calls += 1
        if "research Advisor" in system:
            n = text.count("worker")
            names = ["two_opt", "or_opt", "swap"]
            return json.dumps({"assignments": [{"worker": i, "direction": names[i % 3], "variant": "fine"} for i in range(max(n, 3))]})
        import re
        tour = json.loads(re.findall(r"\[[0-9, ]+\]", text)[-1])
        i, j = sorted(self.rng.choice(len(tour), 2, replace=False))
        tour[i:j + 1] = tour[i:j + 1][::-1]
        return json.dumps({"tour": tour})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=400_000)
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--cities", type=int, default=25)
    ap.add_argument("--model", default=None)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    rows = []
    for s in range(a.instances):
        task = TSPTask(a.cities, s)
        res = {}
        for method in ("SLA", "Stateful swarm"):
            meter = Meter()
            client = MockClient(meter, task) if a.mock else LLMClient(meter, a.model)
            if method == "SLA":
                h = Harness(task, seed=s, meter=meter, worker_fn=make_llm_worker(client)).run(LLMAdvisor(client), a.budget)
                res[method] = {"best": h.global_best[1], "tokens": meter.total, "trials": h.trials, "calls": meter.calls,
                               "advisor_share_pct": 100 * h.tokens["advisor"] / max(1, meter.total), "traj": h.traj}
            else:
                r = run_stateful_llm_swarm(task, client, meter, a.budget, seed=s)
                res[method] = {"best": r["best"], "tokens": meter.total, "trials": r["trials"], "calls": meter.calls, "traj": r["traj"]}
        print(f"instance {s}: " + "  ".join(f"{m}: best={v['best']:.3f} trials={v['trials']} tokens={v['tokens']}" for m, v in res.items()), flush=True)
        rows.append(res)
    sla = np.array([r["SLA"]["best"] for r in rows]); st = np.array([r["Stateful swarm"]["best"] for r in rows])
    print(f"\nmean best  SLA={sla.mean():.3f}  stateful={st.mean():.3f}  SLA wins {int((sla < st).sum())}/{len(rows)}")
    out = "results/llm_mock_summary.json" if a.mock else "results/llm_summary.json"
    json.dump(rows, open(out, "w"))
    print("saved", out)


if __name__ == "__main__":
    main()
