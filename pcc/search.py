"""Proof searches for bounded mate claims, all exposing a *policy* so that a
certificate can be built and checked independently (see dag.py).

    alphabeta   existing heuristic Searcher (finds mate *scores*, no proof)
    pns_tree    existing tree PNS (Allis 1994), no transpositions
    PNSTT       PNS on a DAG: nodes keyed by (position, plies left)
    dfpn        existing df-pn (Nagai 2002) with TT, extended to LOSS claims

Claims are "side P mates within k plies".  Keying by (position, k) makes
the search graph acyclic (k strictly decreases), so transposition merging
cannot suffer from the graph-history-interaction problem.

Instrumentation counts calls of Board.push ("positions visited") and
Board.legal_moves ("move generations") identically for every algorithm.
"""

from __future__ import annotations

import contextlib
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..core.board import Board, WHITE, move_uci
from ..search.alphabeta import Searcher
from ..solve.prover import Dfpn, prove_mate
from .dag import is_dead

INF = 10 ** 12


# ----------------------------------------------------------- instrumentation
@dataclass
class Counters:
    pushes: int = 0
    movegens: int = 0


@contextlib.contextmanager
def counting():
    """Count Board.push and Board.legal_moves calls (all Board instances)."""
    c = Counters()
    orig_push, orig_gen = Board.push, Board.legal_moves

    def push(self, m):
        c.pushes += 1
        return orig_push(self, m)

    def gen(self):
        c.movegens += 1
        return orig_gen(self)
    Board.push, Board.legal_moves = push, gen
    try:
        yield c
    finally:
        Board.push, Board.legal_moves = orig_push, orig_gen


@dataclass
class MateSearchResult:
    algorithm: str
    proven: bool
    disproven: bool
    seconds: float
    pushes: int = 0
    movegens: int = 0
    stored_nodes: int = 0          # nodes/entries held in memory at the end
    peak_kib: Optional[float] = None
    policy: Optional[Dict[str, str]] = None   # EPD -> uci for the proving player
    ranks: Optional[Dict[str, int]] = None    # EPD -> proven bound (plies to mate)
    note: str = ""

    def rank_fn(self):
        ranks = self.ranks or {}
        return lambda b: ranks.get(b.epd())

    def policy_fn(self):
        pol = self.policy

        def f(b: Board) -> int:
            return b.parse_uci(pol[b.epd()])
        return f


def run_measured(fn, measure_memory: bool):
    """Run fn() under counters (and optionally tracemalloc)."""
    if measure_memory:
        tracemalloc.start()
    with counting() as c:
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
    peak = None
    if measure_memory:
        peak = tracemalloc.get_traced_memory()[1] / 1024
        tracemalloc.stop()
    res.seconds, res.pushes, res.movegens, res.peak_kib = dt, c.pushes, c.movegens, peak
    return res


# --------------------------------------------------------------- PNS on DAG
class _N:
    __slots__ = ("pn", "dn", "is_or", "k", "kids", "parents", "expanded")

    def __init__(self, is_or, k):
        self.pn = self.dn = 1
        self.is_or, self.k = is_or, k
        self.kids: List[Tuple[int, tuple]] = []
        self.parents: List[tuple] = []
        self.expanded = False


class PNSTT:
    """Proof-number search on the transposition DAG of (position, plies-left)."""

    def __init__(self, node_limit: int = 2_000_000, time_limit: Optional[float] = None):
        self.node_limit, self.time_limit = node_limit, time_limit
        self.t: Dict[tuple, _N] = {}

    def _leaf(self, b: Board, n: _N) -> None:
        moves = b.legal_moves()
        if not moves or is_dead(b):
            win = (not moves) and (not n.is_or) and b.in_check()
            n.pn, n.dn, n.expanded = (0, INF, True) if win else (INF, 0, True)
        elif n.k <= 0:
            n.pn, n.dn, n.expanded = INF, 0, True
        elif n.is_or:
            n.pn, n.dn = 1, len(moves)
        else:
            n.pn, n.dn = len(moves), 1

    def _recompute(self, n: _N) -> bool:
        if not n.kids:
            return False
        vals = [self.t[k] for _, k in n.kids]
        if n.is_or:
            pn, dn = min(v.pn for v in vals), min(INF, sum(v.dn for v in vals))
        else:
            pn, dn = min(INF, sum(v.pn for v in vals)), min(v.dn for v in vals)
        changed = (pn, dn) != (n.pn, n.dn)
        n.pn, n.dn = pn, dn
        return changed

    def prove(self, board: Board, plies: int, root_or: bool = True) -> MateSearchResult:
        t0 = time.perf_counter()
        b = board.copy()
        rkey = (b.hash, plies)
        root = _N(root_or, plies)
        self.t[rkey] = root
        self._leaf(b, root)
        while root.pn not in (0, INF) and root.dn not in (0, INF):
            if len(self.t) >= self.node_limit or (
                    self.time_limit and time.perf_counter() - t0 > self.time_limit):
                break
            n, key, path = root, rkey, []
            while n.expanded:
                pick = min(n.kids, key=(lambda c: self.t[c[1]].pn) if n.is_or else (lambda c: self.t[c[1]].dn))
                b.push(pick[0])
                path.append(pick[0])
                key, n = pick[1], self.t[pick[1]]
            n.expanded = True
            for m in b.legal_moves():
                b.push(m)
                ck = (b.hash, n.k - 1)
                c = self.t.get(ck)
                if c is None:
                    c = _N(not n.is_or, n.k - 1)
                    self.t[ck] = c
                    self._leaf(b, c)
                c.parents.append(key)
                n.kids.append((m, ck))
                b.pop()
            for _ in path:
                b.pop()
            work, first = [key], True
            while work:
                k = work.pop()
                node = self.t[k]
                if self._recompute(node) or first:
                    work.extend(node.parents)
                first = False
        res = MateSearchResult("pns-tt", root.pn == 0, root.dn == 0, time.perf_counter() - t0,
                               stored_nodes=len(self.t))
        if res.proven:
            res.policy = self._policy(board, plies, root_or)
            res.ranks = self.ranks
        return res

    def _policy(self, board: Board, plies: int, root_or: bool) -> Dict[str, str]:
        """Walk the proof from the root; for OR nodes take the proved child."""
        pol: Dict[str, str] = {}
        best_k: Dict[str, int] = {}
        self.ranks: Dict[str, int] = {}
        stack = [(board.copy(), plies)]
        seen = set()
        while stack:
            b, k = stack.pop()
            if (b.hash, k) in seen:
                continue
            seen.add((b.hash, k))
            n = self.t[(b.hash, k)]
            e = b.epd()
            if e not in self.ranks or k < self.ranks[e]:
                self.ranks[e] = k
            if not n.kids:
                continue
            if n.is_or:
                m, ck = next(c for c in n.kids if self.t[c[1]].pn == 0)
                e = b.epd()
                if e not in pol or k < best_k[e]:
                    pol[e], best_k[e] = move_uci(m), k
                nb = b.copy()
                nb.push(m)
                stack.append((nb, k - 1))
            else:
                for m, ck in n.kids:
                    nb = b.copy()
                    nb.push(m)
                    stack.append((nb, k - 1))
        return pol


# ----------------------------------------------------------- other searches
def pns_tree(board: Board, plies: int, node_limit: int = 2_000_000,
             time_limit: Optional[float] = None) -> MateSearchResult:
    """Existing tree PNS (attacker to move at the root only)."""
    if plies % 2 == 0:
        raise ValueError("tree PNS here proves 'side to move mates' (odd plies)")
    r = prove_mate(board, (plies + 1) // 2, node_limit=node_limit, time_limit=time_limit)
    res = MateSearchResult("pns-tree", r.proven, r.disproven, r.seconds, stored_nodes=r.nodes)
    if r.proven:
        res.policy = {k: v["move"] for k, v in r.certificate.nodes.items() if v.get("move")}
        res.ranks = {k: v["rank"] for k, v in r.certificate.nodes.items()}
        # policy keys are 4-field EPDs as produced by Board.epd()
    return res


def dfpn(board: Board, plies: int, root_or: bool = True, node_limit: int = 2_000_000) -> MateSearchResult:
    d = Dfpn(node_limit)
    t0 = time.perf_counter()
    b = board.copy()
    d._mid(b, plies, root_or, d.INF, d.INF)
    pn, dn = d._lookup(b.hash, plies, root_or)
    res = MateSearchResult("df-pn", pn == 0, dn == 0, time.perf_counter() - t0,
                           stored_nodes=len(d.tt) + len(d.proven) + len(d.disproven))
    if res.proven:
        res.policy = {epd: move_uci(mv) for (_, mv, epd) in d.proven.values() if mv is not None}
        res.ranks = {epd: k for (k, _, epd) in d.proven.values()}
    return res


def alphabeta_mate(board: Board, plies: int, time_limit: float = 60.0) -> MateSearchResult:
    """Iterative deepening until a mate score within `plies` appears.
    The result is NOT a proof: no certificate is produced."""
    t0 = time.perf_counter()
    s = Searcher()
    r = s.search(board, max_depth=plies, time_limit=time_limit)
    from ..search.alphabeta import MATE
    found = r.is_mate_score and r.score > 0 and MATE - r.score <= plies
    stored = len(s.tt)
    return MateSearchResult("alpha-beta", found, False, time.perf_counter() - t0, stored_nodes=stored,
                            note="heuristic: mate score found, no certificate")


ALGORITHMS = {
    "alpha-beta": lambda b, p, lim: alphabeta_mate(b, p),
    "pns-tree": lambda b, p, lim: pns_tree(b, p, node_limit=lim, time_limit=120),
    "pns-tt": lambda b, p, lim: PNSTT(lim, time_limit=120).prove(b, p),
    "df-pn": lambda b, p, lim: dfpn(b, p, node_limit=lim),
}
