"""Heuristic search: negamax alpha-beta with iterative deepening, a
transposition table, quiescence search and standard move ordering.

IMPORTANT (see docs/proposal.md section 2): the score returned here is a
*heuristic estimate*.  It is never used as evidence in a proof.  The only
outputs of this module that carry mathematical meaning are mate scores that
were found by a full-width search without forward pruning -- and even those
are re-proved by ``qchess.solve`` before being reported as proven.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..core.board import (Board, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
                          WHITE, m_to, m_from, m_promo, to64)

MATE = 100_000
INF = 10 ** 9
VALUES = {PAWN: 100, KNIGHT: 320, BISHOP: 330, ROOK: 500, QUEEN: 900, KING: 0}

# Small piece-square tables (from White's point of view, a1..h8 as 0..63).
_CENTER = [0, 1, 2, 3, 3, 2, 1, 0]
PST = {}
for _p in (KNIGHT, BISHOP, QUEEN):
    PST[_p] = [(_CENTER[i & 7] + _CENTER[i >> 3]) * (4 if _p == KNIGHT else 2)
               for i in range(64)]
PST[ROOK] = [10 if (i >> 3) == 6 else 0 for i in range(64)]
PST[PAWN] = [(i >> 3) * 6 + (_CENTER[i & 7] * 3 if 2 <= (i >> 3) <= 4 else 0)
             for i in range(64)]
PST[KING] = [0] * 64  # deliberately neutral; this is not a strength project


def evaluate(board: Board) -> int:
    """Static evaluation from the side to move's perspective (centipawns)."""
    score = 0
    for s64 in range(64):
        s = (s64 >> 3) * 16 + (s64 & 7)
        p = board.sq[s]
        if not p:
            continue
        t = abs(p)
        if p > 0:
            score += VALUES[t] + PST[t][s64]
        else:
            score -= VALUES[t] + PST[t][(7 - (s64 >> 3)) * 8 + (s64 & 7)]
    return score if board.side == WHITE else -score


TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2


@dataclass
class SearchStats:
    nodes: int = 0
    qnodes: int = 0
    tt_hits: int = 0
    cutoffs: int = 0
    depth_reached: int = 0
    elapsed: float = 0.0

    @property
    def nps(self) -> float:
        return (self.nodes + self.qnodes) / self.elapsed if self.elapsed else 0.0


@dataclass
class SearchResult:
    best_move: Optional[int]
    score: int
    pv: List[int]
    stats: SearchStats
    is_mate_score: bool = False

    def mate_in(self) -> Optional[int]:
        """Moves to mate (positive: side to move mates) if the score is a mate score."""
        if abs(self.score) < MATE - 1000:
            return None
        plies = MATE - abs(self.score)
        return (plies + 1) // 2 if self.score > 0 else -((plies + 1) // 2)


class Searcher:
    def __init__(self, tt_size: int = 1 << 20):
        self.tt: Dict[int, Tuple[int, int, int, int]] = {}  # hash -> (depth, flag, score, move)
        self.tt_size = tt_size
        self.killers: Dict[int, List[int]] = {}
        self.history: Dict[int, int] = {}
        self.stats = SearchStats()
        self.deadline = INF
        self.stopped = False

    # ------------------------------------------------------------ ordering
    def order(self, board: Board, moves: List[int], tt_move: int, ply: int) -> List[int]:
        killers = self.killers.get(ply, [])

        def key(m: int) -> int:
            if m == tt_move:
                return -10 ** 7
            victim = board.sq[m_to(m)]
            if victim or m_promo(m):
                attacker = abs(board.sq[m_from(m)])
                return -10 ** 6 - VALUES.get(abs(victim), 100) * 10 + VALUES[attacker] // 10 \
                    - (VALUES[m_promo(m)] if m_promo(m) else 0)
            if m in killers:
                return -10 ** 5
            return -self.history.get(m, 0)

        return sorted(moves, key=key)

    # ------------------------------------------------------------ search
    def quiesce(self, board: Board, alpha: int, beta: int, ply: int) -> int:
        self.stats.qnodes += 1
        stand = evaluate(board)
        if stand >= beta:
            return stand
        alpha = max(alpha, stand)
        moves = [m for m in board.legal_moves() if board.is_capture(m) or m_promo(m) == QUEEN]
        for m in self.order(board, moves, 0, ply):
            board.push(m)
            score = -self.quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def negamax(self, board: Board, depth: int, alpha: int, beta: int, ply: int) -> int:
        if self.stats.nodes & 1023 == 0 and time.perf_counter() > self.deadline:
            self.stopped = True
        if self.stopped:
            return 0
        self.stats.nodes += 1
        if ply > 0 and (board.halfmove >= 100 or board.repetition_count() >= 2):
            return 0  # draw by rule / repetition (twofold inside search)

        alpha_orig = alpha
        entry = self.tt.get(board.hash)
        tt_move = 0
        if entry:
            e_depth, e_flag, e_score, tt_move = entry
            if e_depth >= depth and ply > 0:
                self.stats.tt_hits += 1
                # mate scores are stored relative to the node
                if e_score > MATE - 1000:
                    e_score -= ply
                elif e_score < -MATE + 1000:
                    e_score += ply
                if e_flag == TT_EXACT:
                    return e_score
                if e_flag == TT_LOWER and e_score >= beta:
                    return e_score
                if e_flag == TT_UPPER and e_score <= alpha:
                    return e_score

        moves = board.legal_moves()
        if not moves:
            return -(MATE - ply) if board.in_check() else 0
        if depth <= 0:
            return self.quiesce(board, alpha, beta, ply)

        best, best_move = -INF, moves[0]
        for m in self.order(board, moves, tt_move, ply):
            board.push(m)
            score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best, best_move = score, m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.stats.cutoffs += 1
                if not board.is_capture(m):
                    k = self.killers.setdefault(ply, [])
                    if m not in k:
                        k.insert(0, m)
                        del k[2:]
                    self.history[m] = self.history.get(m, 0) + depth * depth
                break

        if not self.stopped:
            flag = TT_EXACT
            if best <= alpha_orig:
                flag = TT_UPPER
            elif best >= beta:
                flag = TT_LOWER
            stored = best
            if stored > MATE - 1000:
                stored += ply
            elif stored < -MATE + 1000:
                stored -= ply
            if len(self.tt) >= self.tt_size:
                self.tt.clear()  # simplest replacement policy; documented limitation
            self.tt[board.hash] = (depth, flag, stored, best_move)
        return best

    def extract_pv(self, board: Board, max_len: int) -> List[int]:
        pv, b, seen = [], board.copy(), set()
        while len(pv) < max_len:
            e = self.tt.get(b.hash)
            if not e or b.hash in seen:
                break
            seen.add(b.hash)
            m = e[3]
            if m not in b.legal_moves():
                break
            pv.append(m)
            b.push(m)
        return pv

    def search(self, board: Board, max_depth: int = 64,
               time_limit: Optional[float] = None) -> SearchResult:
        self.stats = SearchStats()
        self.stopped = False
        start = time.perf_counter()
        self.deadline = start + time_limit if time_limit else INF
        root = board.copy()
        root.hash_history = list(board.hash_history)
        best_move, best_score, pv = None, 0, []
        for depth in range(1, max_depth + 1):
            score = self.negamax(root, depth, -INF, INF, 0)
            if self.stopped:
                break
            best_score = score
            pv = self.extract_pv(root, depth)
            best_move = pv[0] if pv else best_move
            self.stats.depth_reached = depth
            if abs(score) > MATE - 1000 and MATE - abs(score) <= depth:
                break  # mate found within full-width horizon
        self.stats.elapsed = time.perf_counter() - start
        return SearchResult(best_move, best_score, pv, self.stats,
                            abs(best_score) > MATE - 1000)
