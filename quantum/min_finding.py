"""Durr-Hoyer quantum maximum finding (1996): argmax of N values with
O(sqrt(N)) oracle queries (expected <= 22.5 sqrt(N) + 1.4 log2(N)^2),
versus N - 1 comparisons / N evaluations classically.

Chess use: one ply of minimax -- pick the move with the best value, where a
move's value is supplied by an oracle (here: exact tablebase values, so the
answer can be checked).  Note what this is NOT: it is one max over one
node's children.  Full minimax nests max/min; with bounded-error nesting
(Hoyer-Mosca-de Wolf 2003) depth-d costs O(sqrt(b)^d) = O(sqrt(N)) queries,
which brings us back to formula evaluation (formula_eval.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .grover import bbht_search


@dataclass
class MaxResult:
    index: int
    is_true_max: bool
    oracle_queries: int        # coherent threshold-oracle calls (Grover iterations)
    classical_checks: int      # measured candidates compared classically
    rounds: int


def durr_hoyer_max(values: Sequence[float], rng: np.random.Generator,
                   budget_factor: float = 22.5) -> MaxResult:
    N = len(values)
    y = int(rng.integers(0, N))
    queries = checks = rounds = 0
    budget = budget_factor * math.sqrt(N) + 1.4 * math.log2(max(N, 2)) ** 2
    while queries + checks < budget:
        rounds += 1
        marked = [v > values[y] for v in values]   # threshold oracle O_y
        out = bbht_search(marked, rng)
        queries += out.quantum_oracle_queries
        checks += out.classical_checks
        if out.found is None:
            # BBHT gave up: y is the maximum with high probability.  The
            # give-up cost (~9 sqrt(N) queries) is charged in full.
            break
        y = out.found
    best = max(values)
    return MaxResult(y, values[y] == best, queries, checks, rounds)
