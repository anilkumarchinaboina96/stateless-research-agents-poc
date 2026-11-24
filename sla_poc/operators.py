"""Search directions a Worker can pursue. Each is a bounded, local improvement attempt.

A *direction* is a family of ideas (the paper's "search direction"); a *variant*
('fine' = local moves, 'broad' = global moves) lets the Advisor concentrate several
Workers on one direction while keeping their implementations distinct.
"""
import numpy as np

WINDOWS = {"fine": 10, "broad": None}


def _accept(task, best, bl, cand):
    cl = task.length(cand)
    return (cand, cl) if cl < bl else (best, bl)


def two_opt(t, task, rng, k, window=None):
    best, bl = t.copy(), task.length(t)
    n = len(t)
    for _ in range(k):
        i = int(rng.integers(0, n - 1))
        j = int(rng.integers(i + 1, n)) if window is None else min(n - 1, i + 1 + int(rng.integers(0, window)))
        if j <= i:
            continue
        c = best.copy()
        c[i:j + 1] = c[i:j + 1][::-1]
        best, bl = _accept(task, best, bl, c)
    return best


def or_opt(t, task, rng, k, window=None):
    best, bl = t.copy(), task.length(t)
    n = len(t)
    for _ in range(k):
        L = int(rng.integers(1, 4))
        i = int(rng.integers(0, n - L + 1))
        seg = best[i:i + L]
        rest = np.concatenate((best[:i], best[i + L:]))
        if window is None:
            pos = int(rng.integers(0, len(rest) + 1))
        else:
            pos = int(np.clip(i + rng.integers(-window, window + 1), 0, len(rest)))
        c = np.concatenate((rest[:pos], seg, rest[pos:]))
        best, bl = _accept(task, best, bl, c)
    return best


def swap(t, task, rng, k, window=None):
    best, bl = t.copy(), task.length(t)
    n = len(t)
    for _ in range(k):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n)) if window is None else int(np.clip(i + rng.integers(-window, window + 1), 0, n - 1))
        if i == j:
            continue
        c = best.copy()
        c[i], c[j] = c[j], c[i]
        best, bl = _accept(task, best, bl, c)
    return best


def kick_repair(t, task, rng, k, window=None):
    """Double-bridge kick, then repair with 2-opt; keep only if the net result improves."""
    n = len(t)
    a, b, c_ = sorted(rng.choice(np.arange(1, n), size=3, replace=False))
    kicked = np.concatenate((t[:a], t[b:c_], t[a:b], t[c_:]))
    repaired = two_opt(kicked, task, rng, max(1, k - 1), window)
    return repaired if task.length(repaired) < task.length(t) else t.copy()


def nn_restart(t, task, rng, k, window=None):
    """Nearest-neighbour construction from a random city: great early, useless later."""
    n = len(t)
    cur = int(rng.integers(0, n))
    left = set(range(n)) - {cur}
    tour = [cur]
    while left:
        cand = np.fromiter(left, dtype=int)
        cur = int(cand[np.argmin(task.D[cur, cand])])
        tour.append(cur)
        left.remove(cur)
    tour = np.array(tour)
    return tour if task.length(tour) < task.length(t) else t.copy()


DIRECTIONS = {
    "two_opt": two_opt,
    "or_opt": or_opt,
    "swap": swap,
    "kick_repair": kick_repair,
    "nn_restart": nn_restart,
}
