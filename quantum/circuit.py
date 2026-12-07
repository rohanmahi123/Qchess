"""A small, auditable state-vector simulator with explicit resource accounting.

Why our own instead of only Qiskit/Cirq/PennyLane?
  * Experiments must report *resources* (qubits, gate counts, depth, oracle
    queries) next to results, and those must be counted the same way for
    every experiment.  The recorded gate list is the single source of truth;
    ``to_qiskit`` exports it so the same circuit can be transpiled and run
    on Qiskit simulators / IBM hardware for cross-checking.
  * Oracles are recorded as an explicit ``ORACLE`` gate.  Their *internal*
    cost (a reversible circuit computing a chess predicate) is NOT simulated
    gate-by-gate; it is reported separately via ``oracle_cost_estimate``.
    This prevents the classic error of comparing "1 oracle call" with
    "1 classical position evaluation" as if they cost the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

H_MAT = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
X_MAT = np.array([[0, 1], [1, 0]], dtype=complex)


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


@dataclass
class Gate:
    name: str
    qubits: Tuple[int, ...]
    param: Optional[float] = None
    data: object = None  # e.g. diagonal phases for ORACLE/COST


@dataclass
class Circuit:
    n: int
    gates: List[Gate] = field(default_factory=list)

    # ---------------------------------------------------------- builders
    def h(self, q):
        self.gates.append(Gate("H", (q,)))

    def x(self, q):
        self.gates.append(Gate("X", (q,)))

    def rx(self, q, theta):
        self.gates.append(Gate("RX", (q,), theta))

    def oracle(self, phases: np.ndarray, label: str = "ORACLE"):
        """Diagonal unitary on all qubits (phase oracle or cost layer)."""
        self.gates.append(Gate(label, tuple(range(self.n)), data=phases))

    def diffusion(self, qubits: Sequence[int]):
        """Grover diffusion 2|s><s| - I = H^n (2|0><0| - I) H^n."""
        for q in qubits:
            self.h(q)
        self.gates.append(Gate("ZERO_REFLECT", tuple(qubits)))
        for q in qubits:
            self.h(q)

    # --------------------------------------------------------- resources
    def counts(self) -> Dict[str, int]:
        c: Dict[str, int] = {}
        for g in self.gates:
            c[g.name] = c.get(g.name, 0) + 1
        return c

    def depth(self) -> int:
        """Logical depth with multi-qubit blocks counted as one layer each."""
        level = [0] * self.n
        for g in self.gates:
            d = max(level[q] for q in g.qubits) + 1
            for q in g.qubits:
                level[q] = d
        return max(level) if level else 0

    def resources(self) -> Dict[str, object]:
        c = self.counts()
        return {"qubits": self.n, "depth_logical": self.depth(), "gate_counts": c,
                "oracle_queries": c.get("ORACLE", 0)}

    # -------------------------------------------------------- simulation
    def simulate(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        n = self.n
        psi = np.zeros(2 ** n, dtype=complex) if state is None else state.astype(complex).copy()
        if state is None:
            psi[0] = 1.0
        for g in self.gates:
            if g.name in ("H", "X", "RX"):
                m = H_MAT if g.name == "H" else X_MAT if g.name == "X" else rx(g.param)
                q = g.qubits[0]
                psi = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
                psi = np.einsum("ab,ibj->iaj", m, psi).reshape(-1)
            elif g.name == "ZERO_REFLECT":
                mask = 0
                for q in g.qubits:
                    mask |= 1 << q
                idx = np.arange(2 ** n)
                sel = (idx & mask) == 0
                psi = np.where(sel, psi, -psi)  # 2|0><0| - I on the register
            else:  # diagonal block
                psi = psi * g.data
        return psi

    # ---------------------------------------------------------- export
    def to_qiskit(self, synthesize_oracles: bool = True):
        """Export to a qiskit.QuantumCircuit (diagonals -> qiskit Diagonal gates)."""
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import DiagonalGate
        qc = QuantumCircuit(self.n)
        for g in self.gates:
            if g.name == "H":
                qc.h(g.qubits[0])
            elif g.name == "X":
                qc.x(g.qubits[0])
            elif g.name == "RX":
                qc.rx(g.param, g.qubits[0])
            elif g.name == "ZERO_REFLECT":
                k = len(g.qubits)
                diag = -np.ones(2 ** k, dtype=complex)
                diag[0] = 1
                qc.append(DiagonalGate(list(diag)), list(g.qubits))
            else:
                if synthesize_oracles:
                    qc.append(DiagonalGate(list(g.data)), list(range(self.n)))
                else:
                    qc.barrier(label=g.name)
        return qc


def probabilities(psi: np.ndarray) -> np.ndarray:
    return np.abs(psi) ** 2


def sample(psi: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    p = probabilities(psi)
    p = p / p.sum()
    return rng.choice(len(p), size=shots, p=p)
