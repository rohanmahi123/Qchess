"""Grover search / amplitude amplification over chess move lists.

What these experiments CAN show: the oracle-query count needed to find a
marked item among N candidates (e.g. "a move that mates", "a tablebase-
optimal move") scales as ~(pi/4) sqrt(N/M) instead of ~N/M classically.
That is a proven, optimal, *query-complexity* separation (BBBV 1997).

What they CANNOT show: wall-clock advantage.  The oracle here is a diagonal
phase computed classically by the simulator; on real hardware it would be a
reversible circuit for the chess predicate, executed coherently and
fault-tolerantly, with cost reported separately (see resources.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .circuit import Circuit, probabilities


def n_qubits_for(N: int) -> int:
    return max(1, math.ceil(math.log2(N)))


def phase_oracle(marked: Sequence[bool], n: int) -> np.ndarray:
    ph = np.ones(2 ** n, dtype=complex)
    for i, m in enumerate(marked):
        if m:
            ph[i] = -1
    return ph


def optimal_iterations(N_padded: int, M: int) -> int:
    if M == 0:
        return 0
    theta = math.asin(math.sqrt(M / N_padded))
    return max(0, math.floor(math.pi / (4 * theta)))


def grover_circuit(marked: Sequence[bool], iterations: Optional[int] = None) -> Circuit:
    N = len(marked)
    n = n_qubits_for(N)
    M = sum(bool(m) for m in marked)
    k = optimal_iterations(2 ** n, M) if iterations is None else iterations
    qc = Circuit(n)
    for q in range(n):
        qc.h(q)
    ph = phase_oracle(marked, n)
    for _ in range(k):
        qc.oracle(ph)
        qc.diffusion(range(n))
    return qc


@dataclass
class GroverRun:
    N: int
    M: int
    qubits: int
    iterations: int
    success_probability: float
    resources: Dict[str, object]


def run_grover(marked: Sequence[bool], iterations: Optional[int] = None) -> GroverRun:
    qc = grover_circuit(marked, iterations)
    p = probabilities(qc.simulate())
    succ = float(sum(p[i] for i, m in enumerate(marked) if m))
    res = qc.resources()
    return GroverRun(len(marked), sum(map(bool, marked)), qc.n, res["oracle_queries"], succ, res)


@dataclass
class SearchOutcome:
    found: Optional[int]
    quantum_oracle_queries: int
    classical_checks: int
    rounds: int


def bbht_search(marked: Sequence[bool], rng: np.random.Generator,
                max_queries_factor: float = 9.0) -> SearchOutcome:
    """Boyer-Brassard-Hoyer-Tapp search for an unknown number of solutions.

    Expected O(sqrt(N/M)) oracle queries when M >= 1.  Stops (reporting
    "none found") after max_queries_factor * sqrt(N) queries -- for M = 0 that
    is the correct answer; for M >= 1 it is a bounded-error failure.
    """
    N = len(marked)
    n = n_qubits_for(N)
    Np = 2 ** n
    ph = phase_oracle(marked, n)
    lam, m = 6 / 5, 1.0
    queries = checks = rounds = 0
    budget = max_queries_factor * math.sqrt(Np)
    while queries <= budget:
        rounds += 1
        j = int(rng.integers(0, max(1, int(m))))
        qc = Circuit(n)
        for q in range(n):
            qc.h(q)
        for _ in range(j):
            qc.oracle(ph)
            qc.diffusion(range(n))
        queries += j
        p = probabilities(qc.simulate())
        p /= p.sum()
        x = int(rng.choice(Np, p=p))
        checks += 1  # one classical evaluation to confirm the candidate
        if x < N and marked[x]:
            return SearchOutcome(x, queries, checks, rounds)
        m = min(lam * m, math.sqrt(Np))
    return SearchOutcome(None, queries, checks, rounds)


def classical_expected_queries(N: int, M: int) -> float:
    """Expected predicate evaluations for random-order classical search."""
    return (N + 1) / (M + 1) if M > 0 else float(N)


# --------------------------------------------------------- chess wrappers
def chess_marked_moves(board, predicate: Callable) -> (List[int], List[bool]):
    """Enumerate legal moves (the candidate register's basis states) and the
    classical truth table of the predicate on them.  The truth table is used
    ONLY to build the simulated oracle; it is not available to the algorithm."""
    moves = board.legal_moves()
    return moves, [bool(predicate(board, m)) for m in moves]


def mates_in_one(board, m) -> bool:
    board.push(m)
    r = board.in_check() and not board.legal_moves()
    board.pop()
    return r
