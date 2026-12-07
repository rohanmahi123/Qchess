"""QAOA on a chess-derived combinatorial optimisation problem.

Why this problem and not "QAOA plays chess"?  QAOA approximately maximises a
classical cost function C(x) over bit strings: a single existential
quantifier (max_x).  Solving a game needs alternating quantifiers
(exists a move, for all replies, exists a move, ...), which is not a
QUBO/Ising objective.  So QAOA cannot directly decide game values.  We
therefore study it where it applies: static placement problems on the
chessboard (here: maximum set of mutually non-attacking pieces, i.e. a
Maximum Independent Set on the piece's attack graph), with an exact
brute-force baseline.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


def attack_graph(k: int, piece: str = "queen") -> List[Tuple[int, int]]:
    cells = [(f, r) for r in range(k) for f in range(k)]
    edges = []
    for i, j in itertools.combinations(range(len(cells)), 2):
        (f1, r1), (f2, r2) = cells[i], cells[j]
        df, dr = abs(f1 - f2), abs(r1 - r2)
        if piece == "queen":
            att = df == 0 or dr == 0 or df == dr
        elif piece == "knight":
            att = {df, dr} == {1, 2}
        elif piece == "king":
            att = max(df, dr) == 1
        elif piece == "rook":
            att = df == 0 or dr == 0
        else:
            raise ValueError(piece)
        if att:
            edges.append((i, j))
    return edges


def cost_vector(n: int, edges: List[Tuple[int, int]], penalty: float = 2.0) -> np.ndarray:
    """C(x) = sum_i x_i - penalty * sum_{(i,j) in E} x_i x_j (penalty > 1 makes
    every maximiser an independent set)."""
    idx = np.arange(2 ** n)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(np.int64)
    c = bits.sum(axis=1).astype(float)
    for i, j in edges:
        c -= penalty * (bits[:, i] & bits[:, j])
    return c


def _apply_mixer(psi: np.ndarray, n: int, beta: float) -> np.ndarray:
    c, s = math.cos(beta), -1j * math.sin(beta)
    for q in range(n):
        v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
        a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = c * a + s * b
        v[:, 1, :] = s * a + c * b
        psi = v.reshape(-1)
    return psi


def qaoa_state(cost: np.ndarray, n: int, gammas, betas) -> np.ndarray:
    psi = np.full(2 ** n, 1 / math.sqrt(2 ** n), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * cost)
        psi = _apply_mixer(psi, n, b)
    return psi


def expectation(cost, n, gammas, betas) -> float:
    psi = qaoa_state(cost, n, gammas, betas)
    return float(np.real(np.vdot(psi, cost * psi)))


@dataclass
class QAOAResult:
    p: int
    gammas: List[float]
    betas: List[float]
    expected_cost: float
    optimum: float
    approx_ratio: float          # <C>/C_max; can be negative because of penalties
    prob_optimal: float          # probability of sampling an optimal bit string
    evaluations: int
    resources: Dict[str, int]


def repair(x: int, n: int, adj: List[set]) -> int:
    """Classical post-processing: drop conflicting vertices until independent.
    Returns the size of the resulting independent set."""
    chosen = {i for i in range(n) if (x >> i) & 1}
    while True:
        bad = max(chosen, key=lambda v: len(adj[v] & chosen), default=None)
        if bad is None or not (adj[bad] & chosen):
            return len(chosen)
        chosen.discard(bad)


def sampled_quality(probs: np.ndarray, n: int, edges, shots: int, rng) -> float:
    """Mean independent-set size after repair, from `shots` samples."""
    adj = [set() for _ in range(n)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    xs = rng.choice(len(probs), size=shots, p=probs / probs.sum())
    return float(np.mean([repair(int(x), n, adj) for x in xs]))


def optimise(cost: np.ndarray, n: int, n_edges: int, p: int = 1, grid: int = 24,
             refine_steps: int = 60, seed: int = 0, gamma_max: float = 0.6) -> QAOAResult:
    rng = np.random.default_rng(seed)
    evals = 0
    best = (-math.inf, [], [])
    # layer-wise: grid for the new layer, warm start previous layers
    gs, bs = [], []
    for layer in range(p):
        cand = None
        for g in np.linspace(0, gamma_max, grid, endpoint=False)[1:]:
            for b in np.linspace(0, math.pi / 2, grid, endpoint=False):
                e = expectation(cost, n, gs + [g], bs + [b])
                evals += 1
                if cand is None or e > cand[0]:
                    cand = (e, g, b)
        gs, bs = gs + [cand[1]], bs + [cand[2]]
        best = (cand[0], gs[:], bs[:])
    # stochastic coordinate refinement of all angles
    step = 0.1
    for _ in range(refine_steps):
        k = int(rng.integers(0, 2 * p))
        for sgn in (+1, -1):
            g2, b2 = best[1][:], best[2][:]
            if k < p:
                g2[k] += sgn * step
            else:
                b2[k - p] += sgn * step
            e = expectation(cost, n, g2, b2)
            evals += 1
            if e > best[0]:
                best = (e, g2, b2)
                break
        else:
            step *= 0.8
    # (refinement uses only expectation values, as a real device would)
    psi = qaoa_state(cost, n, best[1], best[2])
    probs = np.abs(psi) ** 2
    opt = float(cost.max())
    p_opt = float(probs[cost == opt].sum())
    resources = {"qubits": n, "layers": p,
                 "two_qubit_ZZ_rotations": n_edges * p,
                 "cnot_count_standard_decomposition": 2 * n_edges * p,
                 "single_qubit_rotations": (2 * n) * p + n}
    return QAOAResult(p, best[1], best[2], best[0], opt, best[0] / opt, p_opt, evals, resources)


def brute_force(cost: np.ndarray) -> Tuple[float, int]:
    return float(cost.max()), len(cost)


def greedy_mis(n: int, edges: List[Tuple[int, int]]) -> int:
    adj = {i: set() for i in range(n)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    alive, size = set(range(n)), 0
    while alive:
        v = min(alive, key=lambda x: len(adj[x] & alive))
        size += 1
        alive -= adj[v] | {v}
    return size
