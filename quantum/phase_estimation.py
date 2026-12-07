"""Quantum phase estimation (QPE), amplitude estimation and quantum counting.

Simulation is exact: for t precision qubits the QPE state before the inverse
QFT is  2^{-t/2} sum_k |k> (x) U^k |psi>,  and the inverse QFT on the
precision register is a discrete Fourier transform, so the full output
distribution is computed with numpy (no sampling noise, no approximation).
Cost accounting: QPE with t precision qubits applies controlled-U a total
of 2^t - 1 times; for U = Grover operator each application is ONE oracle
query.

Chess use: count how many legal moves satisfy a predicate (e.g. "keeps the
tablebase win") -- quantum counting (Brassard-Hoyer-Tapp 1998) -- or
estimate a probability p (amplitude estimation, Brassard-Hoyer-Mosca-Tapp
2002) with error O(1/Q) after Q queries instead of the classical
O(1/sqrt(Q)).  Like Grover, this is a query-complexity statement; the
oracle's own cost is accounted for separately (resources.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .grover import n_qubits_for


def qpe_distribution(U: np.ndarray, psi: np.ndarray, t: int) -> np.ndarray:
    """Exact probability of each precision-register outcome k in [0, 2^t)."""
    M = 2 ** t
    d = len(psi)
    rows = np.empty((M, d), dtype=complex)
    v = psi.astype(complex)
    for k in range(M):          # rows[k] = U^k |psi>
        rows[k] = v
        v = U @ v
    # inverse QFT over k:  out[j] = M^{-1} sum_k e^{-2 pi i jk/M} U^k|psi>
    out = np.fft.fft(rows, axis=0) / M
    return np.sum(np.abs(out) ** 2, axis=1)


CONF = 8 / math.pi ** 2  # success probability in the BHMT error bound


def quantile_error(probs: np.ndarray, errors: np.ndarray, q: float = CONF) -> float:
    """Smallest e such that P(|estimate - truth| <= e) >= q."""
    order = np.argsort(errors)
    cum = np.cumsum(probs[order])
    return float(errors[order][min(np.searchsorted(cum, q - 1e-12), len(cum) - 1)])


def grover_operator(marked: Sequence[bool]) -> (np.ndarray, np.ndarray, int):
    """G = (2|s><s| - I) O over the padded index space, and |s>."""
    n = n_qubits_for(len(marked))
    N = 2 ** n
    s = np.full(N, 1 / math.sqrt(N))
    O = np.ones(N)
    for i, m in enumerate(marked):
        if m:
            O[i] = -1
    G = (2 * np.outer(s, s) - np.eye(N)) * O[None, :]
    return G, s, n


@dataclass
class CountingResult:
    N_candidates: int
    N_padded: int
    M_true: int
    precision_qubits: int
    oracle_queries: int
    total_qubits: int
    estimate_most_likely: float
    prob_exact_after_rounding: float
    rmse: float
    error_at_81pct: float
    classical_sampling_error_at_81pct: float
    classical_queries_exact: int
    classical_sampling_rmse_same_queries: float


def quantum_count(marked: Sequence[bool], t: int) -> CountingResult:
    """Quantum counting: estimate M = #marked via QPE on the Grover operator.

    G has eigenphases +-2*theta with sin^2(theta) = M/N_padded; outcome k
    gives theta_est = pi*k/2^t and M_est = N sin^2(theta_est)."""
    G, s, n = grover_operator(marked)
    Np = 2 ** n
    probs = qpe_distribution(G, s, t)
    k = np.arange(2 ** t)
    m_est = Np * np.sin(np.pi * k / 2 ** t) ** 2
    M = int(sum(map(bool, marked)))
    rmse = float(math.sqrt(np.sum(probs * (m_est - M) ** 2)))
    exact = float(np.sum(probs[np.rint(m_est) == M]))
    Q = 2 ** t - 1
    p = M / Np
    # classical baseline: Q uniform samples from the padded space, estimate Np * hits/Q
    cl = Np * math.sqrt(p * (1 - p) / Q) if Q else float("inf")
    z81 = 1.3105  # two-sided normal quantile for 81.06%
    return CountingResult(len(marked), Np, M, t, Q, n + t,
                          float(m_est[int(np.argmax(probs))]), exact, rmse,
                          quantile_error(probs, np.abs(m_est - M)), z81 * cl,
                          len(marked), cl)


def amplitude_estimation_curve(p: float, t_values: Sequence[int]) -> List[Dict[str, float]]:
    """RMSE of canonical amplitude estimation for a single-qubit Bernoulli(p)
    state preparation A|0> = sqrt(1-p)|0> + sqrt(p)|1>, versus classical
    sampling with the same number of A-applications."""
    a = math.asin(math.sqrt(p))
    A = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    psi = A @ np.array([1.0, 0.0])
    S0 = np.diag([-1.0, 1.0])        # -(I - 2|0><0|) up to sign convention
    Sx = np.diag([1.0, -1.0])        # mark the good state |1>
    Q = -A @ S0 @ A.T @ Sx           # Grover iterate -A S0 A^dag S_chi; eigenphases +-2a
    out = []
    for t in t_values:
        probs = qpe_distribution(Q, psi, t)
        k = np.arange(2 ** t)
        p_est = np.sin(np.pi * k / 2 ** t) ** 2
        rmse = float(math.sqrt(np.sum(probs * (p_est - p) ** 2)))
        calls = 2 ** t - 1 + 1       # controlled-Q applications + initial A
        sd = math.sqrt(p * (1 - p) / calls)
        out.append({"t": t, "A_applications": calls,
                    "quantum_error_at_81pct": quantile_error(probs, np.abs(p_est - p)),
                    "classical_error_at_81pct": 1.3105 * sd,
                    "quantum_rmse(heavy-tailed)": rmse, "classical_rmse": sd})
    return out
