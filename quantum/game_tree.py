"""Game-tree (AND-OR formula) evaluation: the honest place to look for a
quantum advantage in *solving* games.

Facts this module illustrates numerically (proofs in docs/proposal.md s.3):
  * Deciding the value of a game tree with N leaves is evaluating an AND-OR
    formula of size N.  Quantum query complexity: Theta(sqrt(N)) for
    balanced formulas (Farhi-Goldstone-Gutmann 2008; Ambainis-Childs-
    Reichardt-Spalek-Zhang 2010: N^{1/2+o(1)} for any AND-OR formula).
  * Classical randomized: Theta(N^{0.7537}) for balanced binary NAND trees
    (Saks-Wigderson 1986, Santha 1995).  Deterministic: N in the worst case.
  * BUT with perfect move ordering, alpha-beta reads only a minimal proof
    (or disproof) tree: b^floor(d/2) or b^ceil(d/2) leaves for a Boolean
    value, b^ceil(d/2) + b^floor(d/2) - 1 for a numeric minimax value
    (Knuth-Moore 1975) -- i.e. ~sqrt(N), the same scaling as the quantum
    algorithm.
    So the quantum advantage is over *unordered / adversarial* trees; the
    better classical heuristics get, the smaller the remaining gap.
  * Any classically verifiable certificate must contain a proof tree, whose
    size is >= the minimal proof tree.  A quantum evaluator outputs a bit,
    not a certificate; it cannot shrink the certificate.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class Tree:
    b: int
    d: int
    leaves: List[bool]  # leaf values, True = win for the root player (OR player)


def random_tree(b: int, d: int, rng: random.Random, p: Optional[float] = None) -> Tree:
    """Uniform tree; root is an OR node, levels alternate OR/AND.

    Default leaf probability is the fixed point that keeps every level
    near-balanced (so the root value is not trivially predictable)."""
    if p is None:
        p = _balanced_leaf_prob(b, d)
    return Tree(b, d, [rng.random() < p for _ in range(b ** d)])


def _balanced_leaf_prob(b: int, d: int) -> float:
    # search p such that P(root = True) ~ 0.5
    def root_prob(p):
        q = p
        for level in range(d - 1, -1, -1):
            is_or = level % 2 == 0
            q = 1 - (1 - q) ** b if is_or else q ** b
        return q
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if root_prob(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def evaluate(tree: Tree, order: str = "natural", rng: Optional[random.Random] = None) -> (bool, int):
    """Short-circuit (alpha-beta on Boolean values) evaluation.

    order: 'natural' (left to right), 'random' (randomized directional
    algorithm), 'perfect' (an oracle orders children so the deciding child
    comes first -> reads exactly a minimal proof/disproof tree).
    Returns (value, leaves_read)."""
    b, d, L = tree.b, tree.d, tree.leaves
    reads = 0
    memo: Dict[tuple, bool] = {}

    def true_value(level, idx):
        key = (level, idx)
        if key in memo:
            return memo[key]
        if level == d:
            v = L[idx]
        else:
            vals = (true_value(level + 1, idx * b + i) for i in range(b))
            v = any(vals) if level % 2 == 0 else all(vals)
        memo[key] = v
        return v

    def ev(level, idx):
        nonlocal reads
        if level == d:
            reads += 1
            return L[idx]
        kids = list(range(idx * b, idx * b + b))
        if order == "random":
            rng.shuffle(kids)
        elif order == "perfect":
            want = level % 2 == 0  # OR wants a True child, AND wants a False child
            target = want if true_value(level, idx) == want else None
            if target is not None:
                kids.sort(key=lambda k: true_value(level + 1, k) != target)
        is_or = level % 2 == 0
        for k in kids:
            v = ev(level + 1, k)
            if is_or and v:
                return True
            if not is_or and not v:
                return False
        return not is_or

    return ev(0, 0), reads


def knuth_moore_minimal(b: int, d: int) -> int:
    return b ** math.ceil(d / 2) + b ** math.floor(d / 2) - 1


def compare(b: int, d: int, trials: int = 20, seed: int = 1) -> Dict[str, float]:
    rng = random.Random(seed)
    acc = {"natural": 0, "random": 0, "perfect": 0}
    for _ in range(trials):
        t = random_tree(b, d, rng)
        vals = set()
        for k in acc:
            v, r = evaluate(t, k, rng)
            vals.add(v)
            acc[k] += r
        assert len(vals) == 1, "evaluation orders disagree -- bug"
    N = b ** d
    out = {"b": b, "d": d, "N_leaves": N}
    out.update({f"classical_{k}_mean_reads": acc[k] / trials for k in acc})
    out["knuth_moore_min_tree"] = knuth_moore_minimal(b, d)
    out["sqrt_N"] = math.sqrt(N)
    out["note"] = ("quantum formula evaluation: O(sqrt(N)) queries asymptotically; "
                   "constants not established for small N, so sqrt_N is a scaling "
                   "reference, not a measured quantum cost")
    return out


# ------------------------------------------------------------ chess trees
def chess_tree_sizes(board, plies: int) -> Dict[str, int]:
    """Full-width node counts by ply (the 'N' a game-tree algorithm faces)."""
    from ..core.board import perft
    return {f"leaves_at_ply_{k}": perft(board.copy(), k) for k in range(1, plies + 1)}
