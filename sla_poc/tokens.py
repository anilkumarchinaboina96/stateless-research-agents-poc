"""Token accounting. Tokens are approximated as characters / 4 (a common rule of thumb)."""
import math
from dataclasses import dataclass


def count(text: str) -> int:
    return math.ceil(len(text) / 4)


@dataclass
class Costs:
    """Assumed per-invocation costs, identical for every method being compared.

    work_tokens   : tokens an agent spends reasoning / calling tools inside ONE invocation
                    (not caused by context replay). Same for SLA and baseline.
    advisor_out   : output tokens of one Advisor epoch.
    worker_out    : output tokens of one Worker trial report.
    transcript    : tokens one finished trial adds to a *stateful* agent's conversation
                    (tool calls + results + reasoning it keeps replaying).
    context_cap   : the stateful agent's context-compaction ceiling; replay cost stops
                    growing here (real coding agents compact automatically).
    """
    work_tokens: int = 3000
    advisor_out: int = 250
    worker_out: int = 150
    transcript: int = 250
    context_cap: int = 32000
