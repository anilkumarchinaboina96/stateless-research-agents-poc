"""Reproduces every number and figure in the README.  python run_experiment.py  (~2 min, CPU only)"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sla_poc.task import TSPTask
from sla_poc.harness import Harness
from sla_poc.advisor import SLAAdvisor, NoAssignAdvisor
from sla_poc.baseline import run_stateful_swarm

SEEDS = list(range(10))
BUDGET = 8_000_000
N_CITIES = 100
COL = {"SLA": "#0E7C86", "SLA (no assignments)": "#F2A33A", "Stateful swarm": "#6B7F8A"}


def best_at(traj, xs, col):
    x = np.array([p[col] for p in traj]); y = np.array([p[2] for p in traj])
    idx = np.clip(np.searchsorted(x, xs, side="right") - 1, 0, len(y) - 1)
    return y[idx]


def first_reach(traj, target):
    for tok, _, best in traj:
        if best <= target:
            return tok
    return None


runs = {m: [] for m in COL}
for s in SEEDS:
    t = TSPTask(N_CITIES, s)
    h = Harness(t, seed=s).run(SLAAdvisor(), BUDGET)
    runs["SLA"].append({"traj": h.traj, "best": h.global_best[1], "trials": h.trials,
                        "advisor_share": h.tokens["advisor"] / sum(h.tokens.values())})
    h = Harness(t, seed=s).run(NoAssignAdvisor(), BUDGET)
    runs["SLA (no assignments)"].append({"traj": h.traj, "best": h.global_best[1], "trials": h.trials})
    runs["Stateful swarm"].append(run_stateful_swarm(t, BUDGET, seed=s))
    print(f"seed {s}: " + "  ".join(f"{m}={runs[m][-1]['best']:.3f}" for m in COL), flush=True)

summary = {"budget_tokens": BUDGET, "n_cities": N_CITIES, "seeds": SEEDS, "methods": {}}
for m, rs in runs.items():
    b = np.array([r["best"] for r in rs])
    summary["methods"][m] = {"final_mean": float(b.mean()), "final_std": float(b.std(ddof=1)),
                             "trials_mean": float(np.mean([r["trials"] for r in rs])), "final_per_seed": b.tolist()}
sla, st, na = (np.array([r["best"] for r in runs[k]]) for k in ("SLA", "Stateful swarm", "SLA (no assignments)"))
summary["sla_beats_stateful_seeds"] = int((sla < st).sum())
summary["sla_vs_stateful_mean_gap_pct"] = float(100 * (st.mean() - sla.mean()) / st.mean())
summary["sla_beats_noassign_seeds"] = int((sla < na).sum())
summary["advisor_token_share_pct"] = float(100 * np.mean([r["advisor_share"] for r in runs["SLA"]]))

# tokens needed by SLA to reach the stateful swarm's final result (paired by instance)
saved = []
for r_sla, r_st in zip(runs["SLA"], runs["Stateful swarm"]):
    tok = first_reach(r_sla["traj"], r_st["best"])
    saved.append(None if tok is None else 1 - tok / BUDGET)
ok = [x for x in saved if x is not None]
summary["tokens_to_match_stateful"] = {"reached_in": f"{len(ok)}/{len(saved)} seeds",
                                       "median_token_reduction_pct": float(100 * np.median(ok)) if ok else None}

# equal-TRIALS comparison: removes the token-cost effect, isolates decision quality
eq = []
for r_sla, r_st in zip(runs["SLA"], runs["Stateful swarm"]):
    n = r_st["trials"]
    eq.append((float(best_at(r_sla["traj"], np.array([n]), 1)[0]), r_st["best"]))
summary["equal_trials"] = {"sla_mean": float(np.mean([a for a, _ in eq])), "stateful_mean": float(np.mean([b for _, b in eq])),
                           "sla_wins": int(sum(a < b for a, b in eq))}

# ---------- checkpoint ablation (paper-style): resume SLA vs no-assign from SHARED checkpoints
abl = {"full": [], "no_assign": []}
for s in range(20, 26):
    t = TSPTask(N_CITIES, s)
    base = Harness(t, seed=s).run(SLAAdvisor(), 3_000_000)
    base.save("results/_ckpt.json")
    start = base.global_best[1]
    for k in range(3):                      # three independent continuations per checkpoint
        for name, adv in (("full", SLAAdvisor()), ("no_assign", NoAssignAdvisor())):
            h = Harness(t, seed=s).load("results/_ckpt.json")
            h.seed = 1000 + k               # fresh randomness after the shared checkpoint
            h.run(adv, 3_000_000 + 2_000_000)
            abl[name].append(start - h.global_best[1])   # progress made after the checkpoint
summary["checkpoint_ablation_mean_progress"] = {k: float(np.mean(v)) for k, v in abl.items()}
summary["checkpoint_ablation_n"] = len(abl["full"])
def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d); rng = np.random.default_rng(seed)
    m = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# improvement = reduction in tour length (positive = SLA better); [mean, 95% CI low, CI high]
summary["ci95_sla_minus_stateful_improvement"] = boot_ci(st - sla)
summary["ci95_sla_minus_noassign_improvement"] = boot_ci(na - sla)
summary["ci95_equal_trials_improvement"] = boot_ci([b - a for a, b in eq])
summary["ci95_checkpoint_ablation_full_minus_noassign"] = boot_ci(np.array(abl["full"]) - np.array(abl["no_assign"]))
json.dump(summary, open("results/summary.json", "w"), indent=2)

# ---------- figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
xs = np.linspace(0, BUDGET, 300)
for m, rs in runs.items():
    ys = np.array([best_at(r["traj"], xs, 0) for r in rs])
    ax[0].plot(xs / 1e6, ys.mean(0), color=COL[m], lw=2.4, label=m)
    ax[0].fill_between(xs / 1e6, ys.min(0), ys.max(0), color=COL[m], alpha=0.12)
ax[0].set_ylim(7.6, 10.5); ax[0].set_xlabel("Cumulative tokens (M)"); ax[0].set_ylabel("Best tour length (lower is better)")
ax[0].set_title("(a) Progress per token"); ax[0].legend(frameon=False)
min_trials = min(r["trials"] for r in runs["Stateful swarm"])
ts = np.linspace(0, min_trials, 200)
for m, rs in runs.items():
    ys = np.array([best_at(r["traj"], ts, 1) for r in rs])
    ax[1].plot(ts, ys.mean(0), color=COL[m], lw=2.4, label=m)
ax[1].set_ylim(7.6, 10.5); ax[1].set_xlabel("Trials completed"); ax[1].set_title("(b) Progress per trial (same trial budget)")
names = list(COL)
trials = [summary["methods"][m]["trials_mean"] for m in names]
ax[2].bar(range(3), trials, color=[COL[m] for m in names])
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["SLA", "SLA\n(no assign)", "Stateful\nswarm"])
ax[2].set_ylabel("Trials completed in 8M tokens"); ax[2].set_title("(c) Trials per token budget")
for i, v in enumerate(trials):
    ax[2].text(i, v + 20, f"{v:.0f}", ha="center")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Toy SLA vs. stateful swarm on 100-city TSP (mean over {len(SEEDS)} instances; band = min-max)", y=1.02)
fig.tight_layout()
fig.savefig("results/sla_poc_results.png", dpi=160, bbox_inches="tight")
print(json.dumps(summary, indent=2))
