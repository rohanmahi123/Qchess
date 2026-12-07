"""Exact endgame solving by retrograde analysis.

Computes, for every legal position of a given material set (no castling
rights, no e.p.), the game-theoretic value with distance-to-mate (DTM) in
plies.  This is a *strong* solution of that sub-game: the value of every
position, not only of one start position.

Value encoding (from the side to move's perspective, larger = better):
    WIN in k plies  -> V_SCALE - k    (k odd, k >= 1)
    DRAW            -> 0
    LOSS in k plies -> -(V_SCALE - k) (k even, k >= 0; k = 0 means checkmated)

Rules model: FIDE laws without the 50/75-move rule (the usual DTM
convention).  Positions not won or lost under optimal play are draws because
play can then be prolonged forever, which in FIDE chess ends in a draw by
(fivefold) repetition.  See docs/proposal.md section 5.

Algorithm: level-synchronous retrograde propagation over a forward-generated
move graph (successors are generated with the audited move generator rather
than an un-move generator; this costs memory but removes a second rules
implementation from the trusted base).  Moves that change material
(captures, promotions) leave the table and are resolved by recursively
building the smaller table.
"""

from __future__ import annotations

import itertools
import time
from array import array
from typing import Dict, List, Optional, Sequence, Tuple

from ..core.board import (Board, BLACK, WHITE, KING, PAWN, PIECE_CHARS, CHAR_PIECES,
                          board_from_pieces, to64)

V_SCALE = 10_000
DRAW = 0


def win_in(k: int) -> int:
    return V_SCALE - k


def loss_in(k: int) -> int:
    return -(V_SCALE - k)


def describe(v: int) -> str:
    if v == DRAW:
        return "draw"
    return f"win in {V_SCALE - v} plies" if v > 0 else f"loss in {V_SCALE + v} plies"


def plies(v: int) -> Optional[int]:
    return None if v == DRAW else (V_SCALE - abs(v))


def negate_step(v: int) -> int:
    """Value for the parent when the child (opponent to move) has value v."""
    if v == DRAW:
        return DRAW
    return -v + (1 if v > 0 else -1)  # loss_in(k) -> win_in(k+1); win_in(k) -> loss_in(k+1)


# ---------------------------------------------------------------- symmetry
def _transforms(with_pawns: bool) -> List[List[int]]:
    def t(f):
        return [f(s & 7, s >> 3) for s in range(64)]
    ts = [t(lambda f, r: r * 8 + f), t(lambda f, r: r * 8 + (7 - f))]
    if not with_pawns:
        ts += [t(lambda f, r: (7 - r) * 8 + f), t(lambda f, r: (7 - r) * 8 + (7 - f)),
               t(lambda f, r: f * 8 + r), t(lambda f, r: f * 8 + (7 - r)),
               t(lambda f, r: (7 - f) * 8 + r), t(lambda f, r: (7 - f) * 8 + (7 - r))]
    return ts


def material_name(codes: Sequence[int]) -> str:
    w = "".join(PIECE_CHARS[c].upper() for c in sorted((c for c in codes if c > 0), reverse=True))
    b = "".join(PIECE_CHARS[c].upper() for c in sorted((-c for c in codes if c < 0), reverse=True))
    return f"{w}v{b}"


def parse_material(name: str) -> Tuple[int, ...]:
    w, b = name.upper().split("V")
    codes = [CHAR_PIECES[ch.lower()] for ch in w] + [-CHAR_PIECES[ch.lower()] for ch in b]
    return tuple(sorted(codes, reverse=True))


class Tablebase:
    """A fully solved material configuration."""

    def __init__(self, codes: Tuple[int, ...], registry: "TablebaseRegistry"):
        self.codes = tuple(sorted(codes, reverse=True))
        self.name = material_name(self.codes)
        self.n = len(self.codes)
        self.registry = registry
        self.has_pawns = any(abs(c) == PAWN for c in self.codes)
        self.transforms = _transforms(self.has_pawns)
        self.positions: List[Tuple[int, Tuple[int, ...]]] = []  # (side, squares)
        self.index: Dict[Tuple[int, Tuple[int, ...]], int] = {}
        self.raw: Optional[array] = None  # raw placement -> canonical idx
        self.values: Optional[array] = None
        self.stats: Dict[str, float] = {}

    # ----------------------------------------------------------- indexing
    def _raw_index(self, side: int, squares: Sequence[int]) -> int:
        i = 0
        for s in squares:
            i = i * 64 + s
        return i * 2 + (0 if side == WHITE else 1)

    def _canonical(self, squares: Tuple[int, ...]) -> Tuple[int, ...]:
        codes = self.codes
        best = None
        for T in self.transforms:
            mapped = sorted(zip(codes, (T[s] for s in squares)), key=lambda x: (-x[0], x[1]))
            cand = tuple(s for _, s in mapped)
            if best is None or cand < best:
                best = cand
        return best

    def squares_of(self, board: Board) -> Tuple[int, ...]:
        pl = sorted(board.piece_list(), key=lambda x: (-x[0], x[1]))
        return tuple(s for _, s in pl)

    def lookup_index(self, board: Board) -> int:
        idx = self.raw[self._raw_index(board.side, self.squares_of(board))]
        if idx < 0:
            raise KeyError(f"position not in {self.name}: {board.fen()}")
        return idx

    def probe(self, board: Board) -> int:
        return self.values[self.lookup_index(board)]

    # ----------------------------------------------------------- building
    def _enumerate(self) -> None:
        self.raw = array("i", [-1]) * (64 ** self.n * 2)
        pawn_ok = [8 <= s < 56 for s in range(64)]
        codes = self.codes
        for squares in itertools.permutations(range(64), self.n):
            if any(abs(c) == PAWN and not pawn_ok[s] for c, s in zip(codes, squares)):
                continue
            canon = self._canonical(squares)
            for side in (WHITE, BLACK):
                key = (side, canon)
                idx = self.index.get(key)
                if idx is None:
                    b = board_from_pieces(list(zip(codes, canon)), side)
                    if b.in_check(-side):  # side not to move is in check: illegal
                        idx = -2
                    else:
                        idx = len(self.positions)
                        self.positions.append(key)
                    self.index[key] = idx
                if idx >= 0:
                    self.raw[self._raw_index(side, squares)] = idx

    def build(self) -> "Tablebase":
        t0 = time.perf_counter()
        self._enumerate()
        t1 = time.perf_counter()
        N = len(self.positions)
        values = array("i", [DRAW]) * N
        resolved = bytearray(N)
        remaining = array("i", [0]) * N
        preds: List[List[int]] = [[] for _ in range(N)]
        # external events: ply level -> list of (position, kind) where kind
        # 'w' = position gets a win candidate, 'd' = decrement remaining
        ext: Dict[int, List[Tuple[int, str]]] = {}
        has_draw_exit = bytearray(N)
        mates: List[int] = []
        edges = 0
        for i, (side, squares) in enumerate(self.positions):
            b = board_from_pieces(list(zip(self.codes, squares)), side)
            moves = b.legal_moves()
            if not moves:
                if b.in_check():
                    mates.append(i)
                else:
                    resolved[i] = 1  # stalemate: draw, final
                continue
            remaining[i] = len(moves)
            for m in moves:
                edges += 1
                b.push(m)
                pl = b.piece_list()
                if len(pl) == self.n and sorted((p for p, _ in pl), reverse=True) == list(self.codes):
                    j = self.raw[self._raw_index(b.side, self.squares_of(b))]
                    preds[j].append(i)
                else:
                    sub = self.registry.get(tuple(sorted((p for p, _ in pl), reverse=True)))
                    v = sub.probe(b)
                    if v == DRAW:
                        has_draw_exit[i] = 1
                    elif v < 0:  # opponent loses in k plies -> we win in k+1
                        ext.setdefault(plies(v) + 1, []).append((i, "w"))
                    else:  # opponent wins in k plies -> this exit is resolved at level k
                        ext.setdefault(plies(v), []).append((i, "d"))
                b.pop()
        t2 = time.perf_counter()

        # level-synchronous propagation; level = plies to mate
        frontier = mates
        for i in mates:
            values[i] = loss_in(0)
            resolved[i] = 1
        level = 0
        max_ext = max(ext) if ext else 0
        while frontier or level <= max_ext + 1:
            nxt: List[int] = []
            nl = level + 1
            if level % 2 == 0:  # frontier = losses in `level` -> preds win in level+1
                cands = [p for i in frontier for p in preds[i]]
                cands += [p for p, k in ext.get(nl, []) if k == "w"]
                for p in cands:
                    if not resolved[p]:
                        resolved[p] = 1
                        values[p] = win_in(nl)
                        nxt.append(p)
            else:  # frontier = wins in `level` -> preds may become losses in level+1
                dec = [p for i in frontier for p in preds[i]]
                dec += [p for p, k in ext.get(level, []) if k == "d"]
                for p in dec:
                    if resolved[p]:
                        continue
                    remaining[p] -= 1
                    if remaining[p] == 0 and not has_draw_exit[p]:
                        resolved[p] = 1
                        values[p] = loss_in(nl)
                        nxt.append(p)
            frontier = nxt
            level = nl
            if not frontier and level > max_ext + 1:
                break
        t3 = time.perf_counter()
        self.values = values
        wins = sum(1 for v in values if v > 0)
        losses = sum(1 for v in values if v < 0)
        self.stats = {"positions": N, "edges": edges, "wins": wins, "losses": losses,
                      "draws": N - wins - losses,
                      "max_dtm_plies": max((plies(v) for v in values if v != DRAW), default=0),
                      "t_enumerate": t1 - t0, "t_graph": t2 - t1, "t_propagate": t3 - t2}
        return self

    # ------------------------------------------------------------- queries
    def longest_win(self) -> Tuple[Board, int]:
        best_i = max(range(len(self.values)),
                     key=lambda i: plies(self.values[i]) if self.values[i] > 0 else -1)
        side, squares = self.positions[best_i]
        return board_from_pieces(list(zip(self.codes, squares)), side), self.values[best_i]


class TablebaseRegistry:
    """Builds and caches tables on demand (captures/promotions recurse)."""

    def __init__(self, verbose: bool = False):
        self.tables: Dict[Tuple[int, ...], Tablebase] = {}
        self.verbose = verbose

    def get(self, codes) -> Tablebase:
        if isinstance(codes, str):
            codes = parse_material(codes)
        codes = tuple(sorted(codes, reverse=True))
        tb = self.tables.get(codes)
        if tb is None:
            tb = Tablebase(codes, self)
            self.tables[codes] = tb  # register before build (no material cycles exist)
            if self.verbose:
                print(f"building {tb.name} ...", flush=True)
            tb.build()
            if self.verbose:
                print(f"  {tb.name}: {tb.stats}", flush=True)
        return tb

    def probe(self, board: Board) -> int:
        if board.castling or board.ep != -1:
            raise ValueError("tablebases cover positions without castling rights or e.p.")
        codes = tuple(sorted((p for p, _ in board.piece_list()), reverse=True))
        return self.get(codes).probe(board)

    def best_moves(self, board: Board) -> List[Tuple[int, int]]:
        """[(move, value_for_mover)] sorted best first."""
        out = []
        for m in board.legal_moves():
            board.push(m)
            v = negate_step(self.probe(board))
            board.pop()
            out.append((m, v))
        out.sort(key=lambda x: -x[1])
        return out
