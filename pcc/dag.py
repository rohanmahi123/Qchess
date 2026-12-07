"""Proof DAGs: the strategy-closure of a position, with shared subproofs.

Given a *policy* (one move for the proving player in every position the
proof reaches), the proof object is the closure of the root under

    player to move   -> the policy move only,
    opponent to move -> every legal reply,

stopping at terminal positions (no legal moves, or a dead position).
Positions are merged when they are equal (transpositions) or, optionally,
equal up to a value-preserving board symmetry; each node is stored once and
referenced from every parent ("shared subproofs").

Node numbering is canonical breadth-first order: nodes are processed in id
order, children in sorted-UCI order, and a new id is assigned at first
reference.  The binary format (codec.py) relies on this: the verifier can
reconstruct every node's position from the root and the moves alone, so
positions are never stored.

Builder correctness is NOT relied on: every property is re-checked by the
independent verifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from ..core.board import Board, KING, KNIGHT, BISHOP, WHITE, move_uci
from . import symmetry as S

TERMINAL = 0


def is_dead(b: Board) -> bool:
    others = [p for p, _ in b.piece_list() if abs(p) != KING]
    return not others or (len(others) == 1 and abs(others[0]) in (KNIGHT, BISHOP))


def ref_encode(node_id: int, t: int) -> int:
    return ((node_id << 3) | t) + 1


def ref_decode(ref: int):
    return (ref - 1) >> 3, (ref - 1) & 7


@dataclass
class ProofNode:
    fen: str
    player_to_move: bool
    moves: List[str]            # player: [policy move]; opponent: all legal, sorted
    move_index: Optional[int]   # player node: index of the move in sorted legal list
    refs: List[int]             # TERMINAL or ref_encode(child_id, transform)
    n_legal: int


@dataclass
class ProofDAG:
    kind: str                   # "win" | "nonloss"
    player: str                 # "w" | "b"
    root_fen: str
    nodes: List[ProofNode] = field(default_factory=list)
    symmetry: bool = False

    # ------------------------------------------------------------ measures
    def edges(self) -> int:
        return sum(len(n.refs) for n in self.nodes)

    def player_nodes(self) -> int:
        return sum(1 for n in self.nodes if n.player_to_move)

    def is_acyclic(self) -> bool:
        return self.tree_size() is not None

    def tree_size(self) -> Optional[int]:
        """Number of nodes (incl. terminal leaves) of the proof when every
        shared subproof is copied out into a tree; None if the graph is
        cyclic (then no finite tree exists)."""
        size: Dict[int, int] = {}
        state: Dict[int, int] = {}
        stack = [(0, 0)]
        while stack:
            i, j = stack.pop()
            if j == 0:
                if state.get(i) == 1:
                    return None
                if i in size:
                    continue
                state[i] = 1
            refs = self.nodes[i].refs
            if j < len(refs):
                stack.append((i, j + 1))
                r = refs[j]
                if r != TERMINAL:
                    c, _ = ref_decode(r)
                    if state.get(c) == 1:
                        return None
                    if c not in size:
                        stack.append((c, 0))
            else:
                s = 1
                for r in refs:
                    s += 1 if r == TERMINAL else size[ref_decode(r)[0]]
                size[i] = s
                state[i] = 2
        return size[0]

    def heights(self) -> Optional[List[int]]:
        """Longest play (plies) to a terminal under the strategy; None if cyclic."""
        if self.tree_size() is None:
            return None
        h: Dict[int, int] = {}
        stack = [(0, 0)]
        while stack:
            i, j = stack.pop()
            if j == 0 and i in h:
                continue
            refs = self.nodes[i].refs
            if j < len(refs):
                stack.append((i, j + 1))
                r = refs[j]
                if r != TERMINAL and ref_decode(r)[0] not in h:
                    stack.append((ref_decode(r)[0], 0))
            else:
                h[i] = 1 + max((0 if r == TERMINAL else h[ref_decode(r)[0]]) for r in refs)
        return [h.get(i, -1) for i in range(len(self.nodes))]


Policy = Callable[[Board], int]
Rank = Callable[[Board], Optional[int]]


def build(root: Board, player: str, kind: str, policy: Policy, use_symmetry: bool = True,
          max_nodes: int = 3_000_000, rank: Optional[Rank] = None,
          reuse: bool = True) -> ProofDAG:
    """Closure of ``root`` under ``policy`` (see module docstring).

    ``policy(b)`` returns one move, or a list of acceptable moves (best
    first).  With a list and ``reuse=True`` the builder prefers, in order:
    a move that ends the game, a move into a position the proof already
    contains, else the first move.  Reusing existing nodes keeps the proof
    small (this matters most for draw invariants).  Every listed move must
    be sound for the claim; for WIN claims they must all keep ``rank``
    strictly decreasing (e.g. DTM-optimal moves only).

    ``rank`` (optional): a proven upper bound on plies-to-mate for each
    position, e.g. df-pn's minimal proven depth.  Merging a position into a
    *symmetric* representative reuses the representative's strategy; that
    is only done when the representative's rank is <= the position's own
    rank.  Then ranks strictly decrease along every edge, so the merged
    graph is acyclic and the root's bound is preserved.  (Exact
    transpositions are always merged: same position, same policy.)"""
    pside = WHITE if player == "w" else -WHITE
    dag = ProofDAG(kind, player, root.fen(), symmetry=use_symmetry)
    index: Dict[tuple, List[int]] = {S.canonical(root, use_symmetry): [0]}
    exact: Dict[tuple, int] = {S.signature(root): 0}
    ranks: List[Optional[int]] = [rank(root) if rank else None]
    fens = [root.fen()]

    def terminal(bb: Board) -> bool:
        return not bb.legal_moves() or is_dead(bb)

    def lookup(bb: Board) -> Optional[int]:
        j = exact.get(S.signature(bb))
        if j is None and use_symmetry:
            r_child = rank(bb) if rank else None
            for cand in index.get(S.canonical(bb, True), ()):
                if rank is None or (ranks[cand] is not None and r_child is not None
                                    and ranks[cand] <= r_child):
                    return cand
        return j

    def choose(bb: Board, cands: List[int]) -> int:
        if len(cands) == 1 or not reuse:
            return cands[0]
        fallback = None
        for m in cands:
            bb.push(m)
            if terminal(bb):
                bb.pop()
                return m
            hit = lookup(bb) is not None
            bb.pop()
            if hit and fallback is None:
                fallback = m
        return fallback if fallback is not None else cands[0]

    i = 0
    while i < len(fens):
        if len(fens) > max_nodes:
            raise RuntimeError(f"proof exceeds {max_nodes} nodes")
        b = Board(fens[i])
        legal = sorted(((move_uci(m), m) for m in b.legal_moves()), key=lambda x: x[0])
        if not legal:
            raise ValueError(f"node {i} is terminal; terminals must be referenced, not stored")
        if b.side == pside:
            pm = policy(b)
            m = choose(b, pm) if isinstance(pm, list) else pm
            u = move_uci(m)
            k = next((j for j, (uu, _) in enumerate(legal) if uu == u), None)
            if k is None:
                raise ValueError(f"policy returned illegal move {u} in {b.fen()}")
            chosen, idx = [legal[k]], k
        else:
            chosen, idx = legal, None
        refs = []
        for u, m in chosen:
            b.push(m)
            if terminal(b):
                refs.append(TERMINAL)
            else:
                j = lookup(b)
                if j is None:
                    j = len(fens)
                    index.setdefault(S.canonical(b, use_symmetry), []).append(j)
                    exact[S.signature(b)] = j
                    fens.append(b.fen())
                    ranks.append(rank(b) if rank else None)
                    refs.append(ref_encode(j, 0))
                else:
                    t = 0
                    if use_symmetry and exact.get(S.signature(b)) != j:
                        t = S.find_transform(Board(fens[j]), b)
                        if t < 0:
                            raise AssertionError("canonical keys equal but no transform found")
                    refs.append(ref_encode(j, t))
            b.pop()
        dag.nodes.append(ProofNode(fens[i], b.side == pside, [u for u, _ in chosen], idx, refs,
                                   len(legal)))
        i += 1
    return dag
