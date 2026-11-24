"""A toy research task with a measurable objective: shortest tour through N cities (TSP).

The evaluator is *protected*: the harness re-scores every candidate itself and never
trusts a number reported by an agent (mirrors the paper's protected evaluators).
"""
import numpy as np


class TSPTask:
    name = "tsp"

    def __init__(self, n: int = 100, seed: int = 0):
        self.n = n
        rng = np.random.default_rng(seed)
        self.pts = rng.random((n, 2))
        diff = self.pts[:, None, :] - self.pts[None, :, :]
        self.D = np.sqrt((diff ** 2).sum(-1))

    def length(self, tour) -> float:
        t = np.asarray(tour)
        return float(self.D[t, np.roll(t, -1)].sum())

    def is_valid(self, tour) -> bool:
        t = list(tour)
        return len(t) == self.n and sorted(t) == list(range(self.n))

    def evaluate(self, tour):
        """Independent evaluator -> (ok, score). Lower score is better."""
        if not self.is_valid(tour):
            return False, float("inf")
        return True, self.length(tour)

    def initial(self, seed: int = 0):
        return np.random.default_rng(seed).permutation(self.n)

    def spec(self) -> str:
        return (f"TASK: find the shortest closed tour visiting all {self.n} cities exactly once. "
                "Candidate = a permutation of 0..N-1 (a Python list). Score = tour length "
                "(lower is better). You may only edit the candidate; the evaluator is protected.")
