"""Order-of-magnitude resource estimates for coherent chess oracles.

Every number here is derived from explicitly stated assumptions (the
``Assumptions`` dataclass).  Change them and the conclusions change; that is
the point -- the estimate is a model, not a measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List

# Published reference figures (see docs/proposal.md for citations)
LEGAL_POSITIONS = 4.82e44        # Tromp (2021/22), estimate of legal positions
GAME_TREE_COMPLEXITY = 1e123     # Allis (1994), estimate
MAX_LEGAL_MOVES = 218            # max legal moves in a reachable position


@dataclass
class Assumptions:
    logical_qubits_per_board: int = 263          # 64 x 4-bit squares + side/castling/e.p. (7)
    ancilla_per_board: int = 1500                # reversible movegen workspace (assumed)
    t_gates_per_ply_oracle: float = 1e6          # T-count of one coherent move-gen+apply (assumed)
    logical_t_gate_seconds: float = 1e-6         # optimistic fault-tolerant logical T rate
    physical_per_logical_qubit: int = 1000       # surface code, d ~ 20-25 (assumed)
    classical_nodes_per_second: float = 1e8      # multi-core classical search rate


def grover_over_sequences(plies: int, a: Assumptions = Assumptions()) -> Dict[str, float]:
    """Brute-force Grover over all move sequences of a given length.

    This is the naive 'Grover solves chess' idea; it is wrong as a solver
    (a sequence is not a strategy), but its cost is instructive."""
    idx_bits = plies * math.ceil(math.log2(MAX_LEGAL_MOVES))
    N = 2.0 ** idx_bits
    boards = plies + 1  # reversible: keep every intermediate board
    logical = idx_bits + boards * (a.logical_qubits_per_board + a.ancilla_per_board)
    oracle_t = plies * a.t_gates_per_ply_oracle * 2  # compute + uncompute
    queries = math.pi / 4 * math.sqrt(N)
    return {"plies": plies, "index_qubits": idx_bits, "search_space_N": N,
            "logical_qubits": logical, "physical_qubits": logical * a.physical_per_logical_qubit,
            "oracle_T_count": oracle_t, "grover_queries": queries,
            "quantum_seconds": queries * oracle_t * a.logical_t_gate_seconds,
            "classical_seconds_bruteforce": N / a.classical_nodes_per_second}


def break_even(a: Assumptions = Assumptions(), plies_in_oracle: int = 1) -> Dict[str, float]:
    """Problem size N* where sqrt(N) quantum queries match N classical steps.

    classical: N / r_c        quantum: sqrt(N) * t_q
    => N* = (r_c * t_q)^2, at which both take r_c * t_q^2 seconds."""
    t_q = 2 * plies_in_oracle * a.t_gates_per_ply_oracle * a.logical_t_gate_seconds
    n_star = (a.classical_nodes_per_second * t_q) ** 2
    return {"seconds_per_quantum_query": t_q, "N_break_even": n_star,
            "seconds_at_break_even": n_star / a.classical_nodes_per_second}


def solve_chess_bounds(a: Assumptions = Assumptions()) -> Dict[str, float]:
    """Optimistic lower bounds on work to *solve* chess.

    Classical: a weak solution needs at least a proof tree; with perfect
    ordering its size is ~sqrt(game-tree size) (Knuth-Moore).  Transpositions
    reduce it further but the full state space bounds strong solutions.
    Quantum: AND-OR formula evaluation costs ~sqrt(#leaves) queries, i.e.
    the same sqrt scaling the classical *best case* already achieves, and it
    yields no certificate."""
    year = 3.15e7
    sqrt_tree = math.sqrt(GAME_TREE_COMPLEXITY)
    return {
        "state_space": LEGAL_POSITIONS,
        "state_space_bits_lower_bound": math.log2(LEGAL_POSITIONS),
        "game_tree_leaves": GAME_TREE_COMPLEXITY,
        "classical_strong_solution_years": LEGAL_POSITIONS / a.classical_nodes_per_second / year,
        "classical_min_proof_tree_years(no transpositions)": sqrt_tree / a.classical_nodes_per_second / year,
        "quantum_formula_eval_queries": sqrt_tree,
        "quantum_formula_eval_years": sqrt_tree * 2 * a.t_gates_per_ply_oracle * a.logical_t_gate_seconds / year,
        "assumptions": asdict(a),
    }
