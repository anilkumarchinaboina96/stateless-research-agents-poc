<<<<<<< HEAD
# sla-poc: a miniature *Stateless Language Agents* harness

A small, runnable proof of concept of the core idea in
[**Stateless Language Agents: Scaling Long-Horizon Automated Research**](https://arxiv.org/abs/2610.07625)
(Zhang, Ji, Sun et al., Stanford / CMU / UW / SambaNova / UC Berkeley, Oct 2026).

> **Scope, stated plainly.** This is an independent, toy re-implementation of the *architecture*, not the
> authors' code and not a reproduction of their results. The agents are scripted search policies on a
> 100-city TSP, not LLMs, and token costs are a documented model, not API measurements.
> It demonstrates the mechanism and an honest comparison methodology; it does not validate the paper's numbers.

## The idea in 60 seconds

Long-running research agents tend to (1) replay an ever-growing conversation, (2) duplicate each other's work,
and (3) stall while still burning tokens. The paper's fix is **stateful search with stateless agents**:

* The **harness owns the research state** (candidates + measured outcomes).
* **No agent keeps its conversation.** For every invocation the harness rebuilds a fresh, *role-specific* context.
* A stateless **Advisor** reads a harness-built evidence summary and assigns concrete experiments to parallel **Workers**.

```
            ┌────────────────────── Harness (owns all state) ──────────────────────┐
            │ global best · per-worker candidates · full outcome record · checkpoints │
            └───────┬───────────────────────────────▲──────────────────────────────┘
        summary of  │ evidence                      │ protected evaluator re-scores
        (fresh ctx) ▼                               │ every candidate
              Advisor (stateless) ──assignments──▶ Worker 1..W (stateless, isolated)
```

## What is implemented

| Paper concept | Where here |
|---|---|
| Harness-owned research state, checkpoint / resume | `sla_poc/harness.py` (`save`, `load`) |
| Fresh Advisor context = evidence grouped by direction | `Harness.advisor_context`, `advisor.render_advisor_context` |
| Measured non-improvement ≠ inconclusive failure | `status` is `failed` vs `non_improved`; Advisor stats keep them apart |
| Stateless Advisor, diversify vs. concentrate | `sla_poc/advisor.py` (`SLAAdvisor`) |
| Worker sees only its assignment + own candidate + local feedback | `workers.render_worker_context` |
| Redirected Worker restarts from the global best | `Harness.step_epoch` |
| Protected evaluator (agent claims are never trusted) | `task.evaluate`, called by the harness |
| Stateful autonomous-swarm baseline (history replay, own-history decisions) | `sla_poc/baseline.py` |
| Ablation from shared checkpoints | `run_experiment.py` (last section) |

## Results (10 random 100-city instances, 8M-token budget, 3 Workers)

Reproduce everything: `python run_experiment.py` (about 2 minutes, CPU only). Raw numbers: `results/summary.json`.

![results](results/sla_poc_results.png)

| Method | Final tour length (mean ± sd, lower is better) | Trials in budget |
|---|---|---|
| **SLA** | **7.99 ± 0.23** | 2,349 |
| SLA, no Advisor assignments | 8.04 ± 0.23 | 2,358 |
| Stateful swarm (baseline) | 8.31 ± 0.37 | 404 |

* **SLA beats the stateful swarm on 8 of 10 instances**: mean improvement 0.32 (3.8%), paired bootstrap 95% CI [0.17, 0.46].
* **Tokens to match**: SLA reached the stateful swarm's final result in 8/10 instances, using a median **83.5% fewer tokens**.
* Advisor overhead: 1.7% of tokens (the paper reports 0.24-0.51% in its setup; our accounting model differs).

### How to read this honestly

1. **The win here comes from bounded context, not smarter decisions.** At an *equal number of trials*
   (panel b) SLA is not better than the baseline (improvement −0.08, CI [−0.24, +0.03], 4/10 wins).
   SLA wins per *token* because a stateless Worker's context stays small while a stateful agent re-reads a growing
   history until it hits its compaction cap, so SLA completes about 5.8× more trials per budget (panel c).
   That relies on the cost model below, which is an assumption.
2. **The "explicit assignments" effect did not show up.** Removing Advisor assignments changed the result by
   0.05 (CI [−0.03, +0.12]); in resumed-from-checkpoint runs the gap was 0.027 (CI [−0.004, +0.066], 18 paired
   continuations). Both intervals include zero. In this toy, duplicated work is cheap because operators are
   stochastic; in the paper's software-engineering traces, duplicated work means re-implementing the *same
   feature* for zero gain. This toy cannot test that claim, and a result that isn't supported is reported as such.
3. One Advisor setting (`explore=0.25`) was chosen on held-out instances (`tune.py`, seeds 100-105);
   reported runs use seeds 0-9 and 20-25. The differences between settings were within noise.

## Cost model (all in `sla_poc/tokens.py`, identical for every method)

Tokens = characters / 4. Every trial costs 3,000 "work" tokens + 150 output tokens + (for SLA) the rendered
context it actually receives. A stateful agent additionally replays its accumulated history on every step
(250 tokens added per finished trial, capped at 32k to model automatic compaction). Change `Costs` and re-run to
see how sensitive the conclusion is; with a small enough replay cost the token advantage shrinks.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v   # 9 tests: statelessness, checkpoint resume, rejection of bad candidates, ...
python run_experiment.py                  # regenerates results/
```

## Using real LLM agents

`sla_poc/llm.py` adds real-model versions of the Advisor and Workers plus a stateful LLM baseline.
SLA calls are fresh single-turn requests; the baseline re-sends each agent's whole growing conversation.
Token counts come from the API's own usage fields, and every candidate is still re-scored by the protected evaluator.

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python run_llm_experiment.py --budget 400000 --instances 3 --cities 25 --model claude-haiku-5-5
python run_llm_experiment.py --mock        # offline dry run with a FAKE model, only checks the plumbing
```

Budget is real tokens per method per instance, so cost is roughly instances x 2 x budget x your model price. Start small.
**Status:** the plumbing, parsing, fallbacks and metering are unit-tested with a fake client; the live API path
has not been run by the author of this repo because no key was available. Treat the first run as a smoke test, and
report whatever it shows, including a null result. The `--mock` output is not a result.

## Layout

```
sla_poc/  task.py  operators.py  workers.py  advisor.py  harness.py  baseline.py  tokens.py
tests/    test_sla.py          run_experiment.py   run_llm_experiment.py   tune.py   results/
sla_poc/llm.py   real-LLM Advisor / Workers / stateful baseline
```

## Limitations

Toy task; scripted (non-LLM) agents; assumed token-cost model; 10 instances; the paper's strongest claims
(assignments prevent duplicate feature work; focused contexts compound over 1B-token runs) are **not** reproduced here.
=======
# stateless-research-agents
Proof of concept of Stateless Language Agents (arXiv 2610.07625): harness-owned state, stateless Advisor/Workers, token-metered comparison vs a stateful swarm. Scripted agents + optional LLM mode.
>>>>>>> research/main
