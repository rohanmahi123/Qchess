"""Spectral (quantum-walk / phase-estimation) evaluation of game trees.

This is the algorithmic idea behind the quantum AND-OR / NAND-tree
algorithms (Farhi-Goldstone-Gutmann 2008; Ambainis-Childs-Reichardt-Spalek-
Zhang 2010; Reichardt-Spalek 2008): the game value is encoded in the
spectrum of a graph Hamiltonian, and phase estimation of e^{iAt} started at
the root reads it out with evolution time ~ 1/(spectral gap).

Construction used here (unweighted, FGG-style):
  * Normal-play encoding: W(v) = "player to move at v wins".  For every
    internal node W(v) = NOT AND_children W(c) = NAND, at OR and AND levels
    alike (the AND/OR alternation is absorbed by switching perspective).
  * The graph is the game tree itself; a leaf whose player-to-move WINS gets
    one extra pendant vertex (a child that is a loss); a leaf that LOSES
    stays childless.  (This is how the inputs enter the Hamiltonian.)
  * Theorem (undirected vertex geography on trees; Fraenkel-Scheinerman-
    Ullman 1993, plus the kernel/maximum-matching correspondence for trees):
        W(root) = True  <=>  root is covered by every maximum matching
                        <=>  <root| Pi_0 |root> = 0,
    where Pi_0 projects onto the kernel of the adjacency matrix A.
    (Verified numerically on thousands of random trees in the tests.)
  * Quantum algorithm: phase estimation of U = e^{i tau A} on the start
    vertex with t bits (2^t - 1 controlled-U applications).  P(phase = 0)
    is >= the kernel weight kappa for "kernel" instances and -> 0, once
    2^t*tau exceeds ~1/gap, for the others.  Distinguishing kappa from
    kappa/2 needs ~1/sqrt(kappa) rounds of amplitude amplification, so the
    total cost is ~ (1/gap) * (1/sqrt(kappa)).  Which of the two shrinks
    with N depends on the construction; balancing them (edge weights) is
    exactly what the optimal algorithms do.

Simulation: exact, via eigendecomposition of A (polynomial in the graph
size; the quantum register would hold ceil(log2 |V|) + t qubits).  The
probability of phase 0 is  sum_j |<v_j|root>|^2 * Fejer_M(tau*lambda_j).

Cost model: evolution time T = (2^t - 1) * tau.  In the Hamiltonian-oracle
model each unit of evolution time costs O(1) queries for bounded degree;
we report T and do not invent constants.  The unweighted construction is
known to be good for balanced trees; for unbalanced trees ACRSZ reweight
edges -- not done here, so chess (unbalanced) results are a measurement of
THIS construction, not of the optimal algorithm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .game_tree import Tree, evaluate as classical_evaluate


# ---------------------------------------------------------------- graphs
@dataclass
class GameGraph:
    n: int                              # vertices (root = 0)
    edges: List[Tuple[int, int]]
    root_wins: bool                     # classical ground truth W(root)
    leaves: int                         # game-tree leaves (formula size N)
    meta: Dict[str, object] = field(default_factory=dict)
    leafset: frozenset = frozenset()    # vertices that are game-tree leaves
    pendants: frozenset = frozenset()   # input-encoding vertices (child of a winning leaf)

    def adjacency(self) -> np.ndarray:
        A = np.zeros((self.n, self.n))
        for u, v in self.edges:
            A[u, v] = A[v, u] = 1.0
        return A


def graph_from_bool_tree(tree: Tree) -> GameGraph:
    """Uniform OR/AND tree (root = OR player's turn, leaf True = OR wins)."""
    b, d = tree.b, tree.d
    edges: List[Tuple[int, int]] = []
    count = [1]
    leafset, pend = set(), set()

    def build(level: int, idx: int, vid: int) -> bool:
        if level == d:
            # player to move at depth d is the OR player iff d is even
            w = tree.leaves[idx] if d % 2 == 0 else not tree.leaves[idx]
            leafset.add(vid)
            if w:
                c = count[0]; count[0] += 1
                edges.append((vid, c))
                pend.add(c)
            return w
        w = False
        for i in range(b):
            c = count[0]; count[0] += 1
            edges.append((vid, c))
            if not build(level + 1, idx * b + i, c):
                w = True
        return w

    root_w = build(0, 0, 0)
    return GameGraph(count[0], edges, root_w, b ** d, {"b": b, "d": d},
                     frozenset(leafset), frozenset(pend))


def graph_from_chess(board, max_moves: int, vertex_limit: int = 6000) -> GameGraph:
    """Full-width game tree of the question 'side to move mates within
    max_moves moves' (2*max_moves - 1 plies), as a normal-play graph."""
    plies = 2 * max_moves - 1
    edges: List[Tuple[int, int]] = []
    count = [1]
    leaves = [0]
    leafset, pend = set(), set()

    def build(b, depth: int, vid: int, attacker: bool) -> bool:
        if count[0] > vertex_limit:
            raise ValueError("tree too large for exact spectral simulation")
        moves = b.legal_moves()
        if not moves:
            leaves[0] += 1
            leafset.add(vid)
            # mated or stalemated player-to-move.  Stalemate of the defender
            # means the attacker failed => defender "wins" this question.
            w = (not attacker) and (not b.in_check())
            if w:
                c = count[0]; count[0] += 1
                edges.append((vid, c))
                pend.add(c)
            return w
        if depth == plies:
            leaves[0] += 1
            leafset.add(vid)
            w = not attacker  # defender to move, not mated => attacker failed
            if w:
                c = count[0]; count[0] += 1
                edges.append((vid, c))
                pend.add(c)
            return w
        w = False
        for m in moves:
            c = count[0]; count[0] += 1
            edges.append((vid, c))
            b.push(m)
            child_w = build(b, depth + 1, c, not attacker)
            b.pop()
            if not child_w:
                w = True
        return w

    root_w = build(board.copy(), 0, 0, True)
    return GameGraph(count[0], edges, root_w, leaves[0],
                     {"fen": board.fen(), "claim": f"mate in <= {max_moves}"},
                     frozenset(leafset), frozenset(pend))


def random_unbalanced(n_leaves: int, rng, max_branch: int = 4, p_true: float = 0.5):
    """Random *unbalanced* game tree as nested lists (leaf = bool W).

    Leaf budgets are split at random cut points, so subtree sizes vary
    wildly -- the regime where unweighted walks lose and subtree-size
    weighting is supposed to help."""
    if n_leaves <= 1:
        return rng.random() < p_true
    k = min(rng.randint(2, max_branch), n_leaves)
    cuts = sorted(rng.sample(range(1, n_leaves), k - 1))
    parts = [b - a for a, b in zip([0] + cuts, cuts + [n_leaves])]
    return [random_unbalanced(m, rng, max_branch, p_true) for m in parts]


def graph_from_nested(tree) -> GameGraph:
    edges: List[Tuple[int, int]] = []
    count = [1]
    leafset, pend = set(), set()
    nleaves = [0]

    def build(node, vid) -> bool:
        if isinstance(node, bool):
            nleaves[0] += 1
            leafset.add(vid)
            if node:
                c = count[0]; count[0] += 1
                edges.append((vid, c))
                pend.add(c)
            return node
        w = False
        for ch in node:
            c = count[0]; count[0] += 1
            edges.append((vid, c))
            if not build(ch, c):
                w = True
        return w

    root_w = build(tree, 0)
    return GameGraph(count[0], edges, root_w, nleaves[0], {"kind": "unbalanced"},
                     frozenset(leafset), frozenset(pend))


def subtree_sizes(g: GameGraph) -> Dict[int, int]:
    """Number of game-tree leaves below each vertex (pendants excluded)."""
    kids: Dict[int, List[int]] = {}
    for u, v in g.edges:
        kids.setdefault(u, []).append(v)
    size: Dict[int, int] = {}
    order = [0]
    for v in order:
        order.extend(c for c in kids.get(v, []) if c not in g.pendants)
    for v in reversed(order):
        size[v] = 1 if v in g.leafset else sum(size[c] for c in kids.get(v, []) if c not in g.pendants)
    return size


# ------------------------------------------------------- spectral readout
def adjacency(g: GameGraph, w_out: Optional[float] = None,
              beta: float = 0.0) -> Tuple[np.ndarray, int]:
    """Weighted adjacency matrix and start vertex.

    * beta: parent->child edges get weight (s_child / s_parent)**beta, where
      s = number of game-tree leaves in the subtree (beta = 0: unweighted).
      Weighting by subformula size is how ACRSZ / Reichardt-Spalek handle
      unbalanced formulas; the exponent is scanned experimentally here.
      Input (pendant) edges keep weight 1.
    * w_out: an output vertex is attached to the root by an edge of weight
      w_out and the walk starts there; its kernel weight is then > 0 iff the
      ROOT WINS (the output vertex is the new root, one move above).
    For trees, the kernel's support does not depend on the (nonzero) edge
    weights -- verified in the tests -- so every weighting is a correct
    evaluator; weights only change the cost."""
    n = g.n + (1 if w_out is not None else 0)
    A = np.zeros((n, n))
    size = subtree_sizes(g) if beta else None
    for u, v in g.edges:
        w = 1.0 if (not beta or v in g.pendants) else (size[v] / size[u]) ** beta
        A[u, v] = A[v, u] = w
    if w_out is None:
        return A, 0
    A[0, g.n] = A[g.n, 0] = w_out
    return A, g.n


@dataclass
class Profile:
    """Spectral data seen from the start vertex."""
    lam: np.ndarray
    weight: np.ndarray
    kernel_weight: float
    gap: float              # smallest nonzero |lambda| with overlap > 1e-12
    norm_bound: float       # max weighted degree (>= ||A||)
    root_wins_classical: bool
    root_wins_spectral: bool
    vertices: int
    leaves: int


def profile(g: GameGraph, w_out: Optional[float] = None, beta: float = 0.0) -> Profile:
    A, s = adjacency(g, w_out, beta)
    lam, V = np.linalg.eigh(A)
    w = V[s, :] ** 2
    zero = np.abs(lam) < 1e-8
    kw = float(w[zero].sum())
    nz = (~zero) & (w > 1e-12)
    gap = float(np.min(np.abs(lam[nz]))) if nz.any() else float("inf")
    has_kernel = kw > 1e-9
    spectral_wins = has_kernel if w_out is not None else not has_kernel
    return Profile(lam, w, kw, gap, float(np.max(np.abs(A).sum(axis=1))),
                   g.root_wins, spectral_wins, A.shape[0], g.leaves)


def fejer(theta: np.ndarray, M: int) -> np.ndarray:
    s = np.sin(theta / 2)
    out = np.ones_like(theta)
    nz = np.abs(s) > 1e-12
    out[nz] = (np.sin(M * theta[nz] / 2) / (M * s[nz])) ** 2
    return out


def p_phase_zero(pr: Profile, tau: float, t: int) -> float:
    """P(precision register reads 0) for QPE of e^{i tau A} with t bits."""
    return float(np.sum(pr.weight * fejer(pr.lam * tau, 2 ** t)))


@dataclass
class UniformCost:
    """Cost of ONE algorithm (fixed t, threshold, repetitions) that must be
    correct on every instance of the batch -- parameters are chosen per
    problem size, never per instance."""
    instances: int
    spectral_equals_classical: int
    kappa_min: float            # min kernel weight among kernel-positive instances
    precision_bits: Optional[int]
    tau: float
    evolution_time: Optional[float]     # (2^t - 1) * tau
    amplification_rounds: float         # ~ 1/sqrt(kappa_min) (amplitude amplification)
    total_cost: Optional[float]         # evolution_time * amplification_rounds
    qubits: Optional[int]


def uniform_cost(profiles: List[Profile], max_t: int = 22) -> UniformCost:
    tau = math.pi / (max(p.norm_bound for p in profiles) + 1.0)
    agree = sum(p.root_wins_spectral == p.root_wins_classical for p in profiles)
    pos = [p.kernel_weight for p in profiles if p.kernel_weight > 1e-9]
    neg = [p for p in profiles if p.kernel_weight <= 1e-9]
    if not pos:
        return UniformCost(len(profiles), agree, float("nan"), None, tau, None, None, None, None)
    kmin = min(pos)
    chosen = None
    for t in range(1, max_t + 1):
        if all(p_phase_zero(p, tau, t) <= kmin / 2 for p in neg):
            chosen = t
            break
    if chosen is None:
        return UniformCost(len(profiles), agree, kmin, None, tau, None, None, None, None)
    T = (2 ** chosen - 1) * tau
    rounds = 1 / math.sqrt(kmin)
    vmax = max(p.vertices for p in profiles)
    return UniformCost(len(profiles), agree, kmin, chosen, tau, T, rounds, T * rounds,
                       math.ceil(math.log2(vmax)) + chosen)


def scaling_experiment(shapes, trees_per_shape: int = 8, seed: int = 0,
                       w_alpha: Optional[float] = None) -> List[Dict[str, object]]:
    """Uniform quantum cost vs formula size N, beside classical leaf reads.

    w_alpha: None -> start at the root (no output vertex); otherwise attach
    an output vertex with edge weight N**w_alpha.  Each batch contains
    trees_per_shape/2 winning and trees_per_shape/2 losing roots, so the
    uniform parameters must handle both classes."""
    import random
    from .game_tree import random_tree
    rng = random.Random(seed)
    rows = []
    for b, d in shapes:
        N = b ** d
        w_out = None if w_alpha is None else N ** w_alpha
        profs, nat, rnd, perf = [], [], [], []
        want = {True: trees_per_shape // 2, False: trees_per_shape - trees_per_shape // 2}
        while want[True] or want[False]:
            t = random_tree(b, d, rng)
            val = classical_evaluate(t, "natural", rng)[0]
            if not want[val]:
                continue
            want[val] -= 1
            profs.append(profile(graph_from_bool_tree(t), w_out))
            nat.append(classical_evaluate(t, "natural", rng)[1])
            rnd.append(classical_evaluate(t, "random", rng)[1])
            perf.append(classical_evaluate(t, "perfect", rng)[1])
        u = uniform_cost(profs)
        gaps = [p.gap for p in profs if p.kernel_weight <= 1e-9]
        rows.append({"b": b, "d": d, "N_leaves": N, "construction": "root-start" if w_alpha is None else f"output edge N^{w_alpha:+.2f}",
                     "spectral_equals_classical": f"{u.spectral_equals_classical}/{u.instances}",
                     "kappa_min": u.kappa_min, "min_gap": min(gaps) if gaps else None,
                     "precision_bits": u.precision_bits, "evolution_time": u.evolution_time,
                     "amplification_rounds": u.amplification_rounds, "quantum_total_cost": u.total_cost,
                     "qubits": u.qubits, "sqrt_N": math.sqrt(N),
                     "classical_natural_reads": float(np.mean(nat)),
                     "classical_random_reads": float(np.mean(rnd)),
                     "classical_perfect_reads": float(np.mean(perf))})
    return rows


def fit_exponent(xs, ys) -> float:
    """Least-squares slope of log y vs log x."""
    pts = [(x, y) for x, y in zip(xs, ys) if x and y]
    lx, ly = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(lx, ly, 1)[0])


# ------------------------------------------------------------ chess trees
def classical_reads(g: GameGraph) -> Dict[str, int]:
    """Leaf reads of short-circuit evaluation on the same game tree:
    'natural' = move-generation order, 'minimal' = size (in leaves) of the
    smallest proof/disproof tree, i.e. perfect ordering = smallest possible
    classical certificate."""
    kids: Dict[int, List[int]] = {}
    for u, v in g.edges:
        kids.setdefault(u, []).append(v)

    def is_leaf(v):
        if g.leafset:
            return v in g.leafset
        c = kids.get(v, [])  # legacy graphs: childless, or only a pendant input vertex
        return not c or (len(c) == 1 and not kids.get(c[0]))

    memo: Dict[int, Tuple[bool, int]] = {}

    def minimal(v) -> Tuple[bool, int]:
        if v in memo:
            return memo[v]
        if is_leaf(v):
            r = (bool(kids.get(v)), 1)
        else:
            res = [minimal(c) for c in kids[v]]
            losing = [cost for w, cost in res if not w]
            r = (True, min(losing)) if losing else (False, sum(cost for _, cost in res))
        memo[v] = r
        return r

    reads = [0]

    def natural(v) -> bool:
        if is_leaf(v):
            reads[0] += 1
            return bool(kids.get(v))
        for c in kids[v]:
            if not natural(c):
                return True
        return False

    w_nat = natural(0)
    nat_reads = reads[0]
    import random as _r
    rr = _r.Random(len(g.edges))
    rand_total = 0
    for _ in range(5):
        reads[0] = 0

        def rnd(v) -> bool:
            if is_leaf(v):
                reads[0] += 1
                return bool(kids.get(v))
            ks = kids[v][:]
            rr.shuffle(ks)
            return any(not rnd(c) for c in ks)

        assert rnd(0) == w_nat
        rand_total += reads[0]
    w_min, m = minimal(0)
    assert w_nat == w_min == g.root_wins
    return {"natural": nat_reads, "random": rand_total / 5, "minimal": m}


def chess_experiment(boards, max_moves: int, w_alpha: Optional[float] = -0.25) -> Dict[str, object]:
    """Spectral evaluation of 'mate in <= max_moves' on real positions, with
    ONE uniform parameter choice for the whole batch (positions of similar
    tree size), compared with classical reads on the same trees."""
    graphs = [graph_from_chess(b, max_moves) for b in boards]
    N = max(g.leaves for g in graphs)
    w_out = None if w_alpha is None else N ** w_alpha
    profs = [profile(g, w_out) for g in graphs]
    u = uniform_cost(profs)
    rows = []
    for b, g, p in zip(boards, graphs, profs):
        cr = classical_reads(g)
        rows.append({"fen": b.fen(), "mate_in_n_true": g.root_wins,
                     "spectral_answer": p.root_wins_spectral, "leaves_N": g.leaves,
                     "graph_vertices": p.vertices, "kernel_weight": p.kernel_weight,
                     "gap": p.gap if p.kernel_weight <= 1e-9 else None,
                     "classical_natural_reads": cr["natural"], "classical_minimal_reads": cr["minimal"]})
    return {"rows": rows, "uniform": u, "w_out": w_out}


# ------------------------------------------------------ weighting scan
def weighting_scan(batches: Dict[int, List[GameGraph]], configs) -> List[Dict[str, object]]:
    """Uniform cost per (problem size, construction).

    batches: N -> graphs of about N leaves, containing both wins and losses.
    configs: iterable of (label, w_alpha or None, beta); output-edge weight
    is N**w_alpha with N the batch's maximum leaf count."""
    rows = []
    reads = {N: [classical_reads(g) for g in gs] for N, gs in batches.items()}
    for label, w_alpha, beta in configs:
        for N, gs in sorted(batches.items()):
            nmax = max(g.leaves for g in gs)
            w_out = None if w_alpha is None else nmax ** w_alpha
            profs = [profile(g, w_out, beta) for g in gs]
            u = uniform_cost(profs)
            norm = max(float(np.max(np.abs(p.lam))) for p in profs)
            rs = reads[N]
            rows.append({"construction": label, "N": N, "instances": u.instances,
                         "correct": u.spectral_equals_classical, "kappa_min": u.kappa_min,
                         "precision_bits": u.precision_bits, "evolution_time": u.evolution_time,
                         "amplification_rounds": u.amplification_rounds,
                         "quantum_total_cost": u.total_cost, "qubits": u.qubits,
                         "spectral_norm_max": norm,
                         # simulating e^{iAT} needs Omega(||A|| T) queries (no fast-forwarding):
                         "query_cost_lower_proxy": (u.total_cost * norm) if u.total_cost else None,
                         "classical_natural_mean": float(np.mean([r["natural"] for r in rs])),
                         "classical_random_mean": float(np.mean([r["random"] for r in rs])),
                         "classical_minimal_mean": float(np.mean([r["minimal"] for r in rs])),
                         "classical_random_max": float(np.max([r["random"] for r in rs]))})
    return rows


def unbalanced_batches(sizes, per_size: int = 8, seed: int = 0) -> Dict[int, List[GameGraph]]:
    """Random unbalanced trees, half winning and half losing roots per size."""
    import random
    rng = random.Random(seed)
    out = {}
    for N in sizes:
        want = {True: per_size // 2, False: per_size - per_size // 2}
        gs = []
        while want[True] or want[False]:
            g = graph_from_nested(random_unbalanced(N, rng, p_true=rng.uniform(0.3, 0.7)))
            if want[g.root_wins]:
                want[g.root_wins] -= 1
                gs.append(g)
        out[N] = gs
    return out


DEFAULT_CONFIGS = [
    ("root-start, unweighted", None, 0.0),
    ("output N^-1/4, unweighted", -0.25, 0.0),
    ("output N^-1/4, subtree beta=1/4", -0.25, 0.25),
    ("output N^-1/4, subtree beta=1/2", -0.25, 0.5),
    ("root-start, subtree beta=1/2", None, 0.5),
]


def chess_batches(materials=("KRvK", "KQvK"), per_class: int = 5, max_vertices: int = 3500,
                  seed: int = 3) -> Dict[str, List[GameGraph]]:
    """Mate-in-2 game trees from tablebase positions: per material, per_class
    positions that ARE mate in <= 2 (DTM 3 plies) and per_class that are not
    (DTM 5-9 plies), white to move.  Requires the native tables."""
    import random
    from ..solve.native import NativeRegistry
    reg = NativeRegistry()
    rng = random.Random(seed)
    out = {}
    for mat in materials:
        t = reg.get(mat)
        v = t.values.astype(np.int32)
        white = (np.arange(len(v)) & 1) == 0
        gs = []
        for targets, k in (((3,), per_class), ((5, 7, 9), per_class)):
            idx = np.nonzero(np.isin(v, [10000 - x for x in targets]) & white)[0]
            for i in rng.sample(list(idx), min(len(idx), 60)):
                try:
                    g = graph_from_chess(t.decode(int(i)), 2, vertex_limit=max_vertices)
                except ValueError:
                    continue  # too large for exact eigendecomposition
                if g.n <= max_vertices:
                    gs.append(g)
                    k -= 1
                if k == 0:
                    break
        out[mat] = gs
    return out


CHESS_CONFIGS = [
    ("root-start, unweighted", None, 0.0),
    ("output N^-1/4, unweighted", -0.25, 0.0),
    ("output N^-1/4, subtree beta=1/4", -0.25, 0.25),
    ("output N^-1/8, unweighted", -0.125, 0.0),
    ("output N^-1/8, subtree beta=1/8", -0.125, 0.125),
]
