"""Local retrograde analysis: exact WIN / LOSS / DRAW for any position whose
reachable game graph is small enough, with cycles handled exactly.

1. Forward: enumerate every position reachable from the root (all
   materials, pawns on both sides, castling, en passant), up to a cap.
2. Backward: the standard attractor fixed point on that finite graph
       mated (no moves, in check)        -> LOSS for the side to move, dtm 0
       stalemate / dead position         -> DRAW (fixed)
       some child is LOSS                -> WIN,  dtm = 1 + min
       every child is WIN                -> LOSS, dtm = 1 + max
       everything else after the fixed point -> DRAW
   "Everything else" is where cycles live: neither side can force mate, so
   with best play the game is infinite, i.e. a draw by FIDE Art. 9.6
   (fivefold repetition / 75-move rule).  Model M0 in docs/proposal.md:
   no 50-move *claims*; the verifier reports 50-move safety for wins.

Unlike the native C generator (one material class, no two-sided pawns),
this works for any position, but only for small reachable sets.  The
result is untrusted: it is turned into a certificate and verified.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..core.board import Board
from .dag import is_dead

WIN, LOSS, DRAW = 1, -1, 0


class TooLarge(Exception):
    pass


@dataclass
class LocalSolution:
    ids: Dict[int, int]       # position hash -> id
    value: List[int]          # WIN / LOSS / DRAW for the side to move
    dtm: List[int]            # plies to mate for WIN/LOSS, -1 for DRAW
    positions: int
    seconds: float

    def probe(self, b: Board):
        i = self.ids[b.hash]
        return self.value[i], self.dtm[i]

    def _children(self, b: Board):
        out = []
        for m in b.legal_moves():
            b.push(m)
            dead = is_dead(b) or not b.legal_moves()
            if not b.legal_moves():
                v, d = (LOSS, 0) if b.in_check() else (DRAW, -1)
            elif dead:
                v, d = DRAW, -1
            else:
                v, d = self.probe(b)
            b.pop()
            out.append((m, v, d))
        return out

    def win_policy(self, b: Board) -> int:
        """Fastest win (the child is LOSS for the opponent with dtm-1)."""
        best = min((d, m) for m, v, d in self._children(b) if v == LOSS)
        return best[1]

    def nonloss_policy(self, b: Board) -> int:
        kids = self._children(b)
        wins = [(d, m) for m, v, d in kids if v == LOSS]
        if wins:
            return min(wins)[1]
        draws = [m for m, v, d in kids if v == DRAW]
        if not draws:
            raise ValueError("position is lost; no non-loss move exists")
        return draws[0]

    def win_moves(self, b: Board) -> List[int]:
        """All DTM-optimal winning moves (keep the rank strictly decreasing)."""
        kids = [(d, m) for m, v, d in self._children(b) if v == LOSS]
        best = min(kids)[0]
        return [m for d, m in kids if d == best]

    def nonloss_moves(self, b: Board) -> List[int]:
        """Every move that does not lose: wins (fastest first), then draws."""
        kids = self._children(b)
        out = [m for d, m in sorted((d, m) for m, v, d in kids if v == LOSS)]
        out += [m for m, v, d in kids if v == DRAW]
        if not out:
            raise ValueError("position is lost; no non-loss move exists")
        return out

    def rank(self, b: Board) -> Optional[int]:
        v, d = self.probe(b)
        return d if v != DRAW else None


def solve(root: Board, cap: int = 300_000, time_limit: Optional[float] = None) -> LocalSolution:
    t0 = time.perf_counter()
    b = root.copy()
    ids: Dict[int, int] = {}
    children: List[List[int]] = []
    term: List[int] = []          # 0 expand, 1 mated, 2 drawn terminal

    def new(bb: Board):
        i = len(term)
        ids[bb.hash] = i
        children.append([])
        ms = bb.legal_moves()
        if not ms:
            term.append(1 if bb.in_check() else 2)
            return i, None
        if is_dead(bb):
            term.append(2)
            return i, None
        term.append(0)
        return i, ms

    i0, ms0 = new(b)
    stack = [[i0, ms0, 0, False]] if ms0 else []
    while stack:
        fr = stack[-1]
        i, ms, j, entered = fr
        if j < len(ms):
            fr[2] = j + 1
            b.push(ms[j])
            c = ids.get(b.hash)
            if c is None:
                if len(term) >= cap or (time_limit and time.perf_counter() - t0 > time_limit):
                    raise TooLarge(f"more than {len(term)} reachable positions")
                c, cms = new(b)
                children[i].append(c)
                if cms:
                    stack.append([c, cms, 0, True])
                    continue
            else:
                children[i].append(c)
            b.pop()
        else:
            stack.pop()
            if entered:
                b.pop()

    n = len(term)
    parents: List[List[int]] = [[] for _ in range(n)]
    count = [0] * n
    for p in range(n):
        kids = set(children[p])
        count[p] = len(kids)
        for c in kids:
            parents[c].append(p)
    value = [None] * n
    dtm = [-1] * n
    q = deque()
    for i in range(n):
        if term[i] == 1:
            value[i], dtm[i] = LOSS, 0
            q.append(i)
        elif term[i] == 2:
            value[i] = DRAW
    while q:
        c = q.popleft()
        for p in parents[c]:
            if value[p] is not None:
                continue
            if value[c] == LOSS:
                value[p], dtm[p] = WIN, dtm[c] + 1
                q.append(p)
            else:
                count[p] -= 1
                if count[p] == 0:
                    value[p], dtm[p] = LOSS, dtm[c] + 1
                    q.append(p)
    value = [DRAW if v is None else v for v in value]
    return LocalSolution(ids, value, dtm, n, time.perf_counter() - t0)
