"""The 'Worker' implementation step, shared by SLA and the stateful baseline so that the
only difference between methods is state/context management and who picks directions."""
import numpy as np
from .operators import DIRECTIONS, WINDOWS


def run_worker(task, tour, direction, variant, rng, moves, fail_prob):
    """One trial. With probability fail_prob the agent returns a broken candidate
    (e.g. a duplicated city) -- an *inconclusive failure*, not evidence about the direction."""
    out = DIRECTIONS[direction](np.asarray(tour).copy(), task, rng, moves, WINDOWS[variant])
    if rng.random() < fail_prob:
        out = out.copy()
        out[0] = out[1]
    return out


def render_worker_context(task, assignment, local_tour, feedback):
    """What a stateless Worker sees: task spec, its assignment, its own candidate and
    compact local feedback -- nothing about other Workers or the full history."""
    return (f"{task.spec()}\nASSIGNMENT: direction={assignment['direction']} "
            f"variant={assignment['variant']}. {assignment.get('why', '')}\n"
            f"CANDIDATE: {list(map(int, local_tour))}\n"
            f"LOCAL FEEDBACK: {feedback}\n")
