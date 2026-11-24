"""LLM mode: real language-model Advisor and Workers, plus a stateful LLM baseline.

* Every call is a FRESH single-turn request for SLA (no conversation is carried over).
* The stateful baseline keeps one growing message list per agent and re-sends it each step
  (the thing the paper argues against). Token usage comes from the API's own counters.
* Candidates are always re-scored by the protected evaluator in task.evaluate.

Needs:  pip install anthropic   and   export ANTHROPIC_API_KEY=...
"""
import json
import os
import re
import numpy as np
from .operators import DIRECTIONS
from .advisor import render_advisor_context

DIRECTION_HINTS = {
    "two_opt": "reverse a segment of the tour to remove crossing edges (2-opt)",
    "or_opt": "move a short run of 1-3 consecutive cities to a better position (or-opt)",
    "swap": "swap the positions of two cities",
    "kick_repair": "make a larger structural change (double-bridge), then repair it with local fixes",
    "nn_restart": "rebuild the tour greedily with nearest-neighbour from a chosen start city",
}


class Meter:
    """Counts real API tokens (input + output). Not agent state: it is harness bookkeeping."""
    def __init__(self):
        self.total = 0
        self.calls = 0


class LLMClient:
    def __init__(self, meter: Meter, model: str = None, max_tokens: int = 2000):
        import anthropic
        self.client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
        self.model = model or os.environ.get("SLA_MODEL", "claude-haiku-5-5")
        self.meter, self.max_tokens = meter, max_tokens

    def chat(self, messages, system: str = "") -> str:
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens,
                                        system=system, messages=messages)
        self.meter.total += r.usage.input_tokens + r.usage.output_tokens
        self.meter.calls += 1
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


def _json_in(text: str):
    m = re.search(r"\{.*\}|\[.*\]", text, re.S)
    if not m:
        raise ValueError("no JSON found")
    return json.loads(m.group(0))


WORKER_SYSTEM = ("You are a research Worker improving a travelling-salesman tour. Reply with ONLY a JSON "
                 "object {\"tour\": [..permutation of all city indices..]}. No prose.")
ADVISOR_SYSTEM = ("You are the research Advisor. Using ONLY the evidence given, assign each worker one search "
                  "direction. Reply with ONLY JSON: {\"assignments\":[{\"worker\":int,\"direction\":str,"
                  "\"variant\":\"fine\"|\"broad\"}]}. Prefer directions with recent measured gains; "
                  "treat 'failed(inconclusive)' as NOT evidence against a direction; use distinct directions "
                  "unless one clearly dominates. No prose.")


def task_view(task) -> str:
    """Coordinates are given so the LLM can actually reason about geometry."""
    pts = "; ".join(f"{i}:({x:.3f},{y:.3f})" for i, (x, y) in enumerate(task.pts))
    return task.spec() + "\nCITY COORDINATES: " + pts


def make_llm_worker(client: LLMClient):
    def worker(task, tour, assignment, ctx_text):
        prompt = (task_view(task) + f"\nAssignment: {assignment['direction']} -- "
                  f"{DIRECTION_HINTS[assignment['direction']]} (variant={assignment['variant']}).\n"
                  f"Current tour: {list(map(int, tour))}\n{ctx_text.splitlines()[-1]}\n"
                  "Return an improved tour as JSON.")
        try:
            out = _json_in(client.chat([{"role": "user", "content": prompt}], WORKER_SYSTEM))["tour"]
            return np.array(out, dtype=int)
        except Exception:
            return np.array(tour[:-1] + [tour[0]])   # malformed output -> invalid -> harness marks 'failed'
    return worker


class LLMAdvisor:
    """Stateless: each call is a brand-new single-turn request built from the harness summary."""
    def __init__(self, client: LLMClient):
        self.client = client

    def advise(self, ctx: dict):
        prompt = (render_advisor_context(ctx) + "Available directions: " + ", ".join(DIRECTIONS) + ".\n"
                  "Return the assignments JSON for every worker.")
        fallback = [{"worker": w["id"], "direction": list(DIRECTIONS)[w["id"] % len(DIRECTIONS)],
                     "variant": "fine", "why": "fallback"} for w in ctx["workers"]]
        try:
            data = _json_in(self.client.chat([{"role": "user", "content": prompt}], ADVISOR_SYSTEM))
            plan = {a["worker"]: a for a in data["assignments"]}
            out = []
            for w in ctx["workers"]:
                a = plan.get(w["id"])
                if not a or a.get("direction") not in DIRECTIONS or a.get("variant") not in ("fine", "broad"):
                    return fallback
                out.append({"worker": w["id"], "direction": a["direction"], "variant": a["variant"],
                            "why": "LLM Advisor assignment"})
            return out
        except Exception:
            return fallback


def run_stateful_llm_swarm(task, client: LLMClient, meter: Meter, budget_tokens, n_workers=3, seed=0):
    """Baseline: each agent owns ONE conversation that grows every step and is re-sent in full.
    Agents choose their own next idea; nobody assigns work."""
    start = task.initial(seed)
    _, s0 = task.evaluate(start)
    gbest = (list(map(int, start)), s0)
    agents = [{"tour": list(map(int, start)), "score": s0, "msgs": []} for _ in range(n_workers)]
    traj, trials = [(0, 0, s0)], 0
    while meter.total < budget_tokens:
        for a in agents:
            if not a["msgs"]:
                first = task_view(task) + "\nYou are an autonomous researcher; improve your tour over many steps."
            else:
                first = ""
            user = (first + f"\nYour current tour: {a['tour']} (length {a['score']:.4f}). "
                    f"Choose your own next idea and return JSON {{\"tour\":[...]}}.")
            a["msgs"].append({"role": "user", "content": user})
            try:
                text = client.chat(a["msgs"], WORKER_SYSTEM)          # whole history is re-sent
                a["msgs"].append({"role": "assistant", "content": text})
                out = np.array(_json_in(text)["tour"], dtype=int)
            except Exception:
                a["msgs"].append({"role": "assistant", "content": "(invalid)"})
                out = np.array([0])
            ok, score = task.evaluate(out)
            if ok and score < a["score"] - 1e-12:
                a["tour"], a["score"] = list(map(int, out)), score
                if score < gbest[1] - 1e-12:
                    gbest = (list(map(int, out)), score)
            trials += 1
            traj.append((meter.total, trials, gbest[1]))
            if meter.total >= budget_tokens:
                break
    return {"traj": traj, "trials": trials, "tokens": meter.total, "best": gbest[1]}
