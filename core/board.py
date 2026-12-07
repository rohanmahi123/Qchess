"""Board representation, legal move generation and FEN I/O.

Design goals (in priority order):
  1. Correctness -- validated by perft against published node counts and
     cross-checked against an independent implementation (python-chess).
  2. Transparency -- small, readable, no bit tricks, so that the rules
     implementation can be audited as part of a proof's trusted base.
  3. Adequate speed for research-scale experiments (this is not Stockfish).

Representation: 0x88 mailbox.  Square index = rank * 16 + file, rank 0 is
White's first rank.  ``sq & 0x88 != 0`` detects off-board squares.
Pieces: +1..+6 = white P N B R Q K, negative values = black.  0 = empty.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

WHITE, BLACK = 1, -1
EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5, 6

PIECE_CHARS = {PAWN: "p", KNIGHT: "n", BISHOP: "b", ROOK: "r", QUEEN: "q", KING: "k"}
CHAR_PIECES = {v: k for k, v in PIECE_CHARS.items()}

KNIGHT_DELTAS = (33, 31, 18, 14, -33, -31, -18, -14)
BISHOP_DELTAS = (17, 15, -17, -15)
ROOK_DELTAS = (16, -16, 1, -1)
KING_DELTAS = BISHOP_DELTAS + ROOK_DELTAS

# Castling-rights bits
WK, WQ, BK, BQ = 1, 2, 4, 8

# Move encoding (int): from | to << 7 | promo << 14 | flag << 17
FLAG_NONE, FLAG_EP, FLAG_CASTLE, FLAG_DOUBLE = 0, 1, 2, 4

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def sq(file: int, rank: int) -> int:
    return rank * 16 + file


def sq_name(s: int) -> str:
    return "abcdefgh"[s & 7] + str((s >> 4) + 1)


def parse_sq(name: str) -> int:
    return sq("abcdefgh".index(name[0]), int(name[1]) - 1)


def to64(s: int) -> int:
    return (s >> 4) * 8 + (s & 7)


def from64(i: int) -> int:
    return (i >> 3) * 16 + (i & 7)


def make_move(frm: int, to: int, promo: int = 0, flag: int = FLAG_NONE) -> int:
    return frm | (to << 7) | (promo << 14) | (flag << 17)


def m_from(m: int) -> int:
    return m & 0x7F


def m_to(m: int) -> int:
    return (m >> 7) & 0x7F


def m_promo(m: int) -> int:
    return (m >> 14) & 0x7


def m_flag(m: int) -> int:
    return m >> 17


def move_uci(m: int) -> str:
    s = sq_name(m_from(m)) + sq_name(m_to(m))
    if m_promo(m):
        s += PIECE_CHARS[m_promo(m)]
    return s


# Castling-rights masks: rights &= CASTLE_MASK[square] for from- and to-square.
CASTLE_MASK = [15] * 128
CASTLE_MASK[sq(0, 0)] = 15 & ~WQ
CASTLE_MASK[sq(4, 0)] = 15 & ~(WK | WQ)
CASTLE_MASK[sq(7, 0)] = 15 & ~WK
CASTLE_MASK[sq(0, 7)] = 15 & ~BQ
CASTLE_MASK[sq(4, 7)] = 15 & ~(BK | BQ)
CASTLE_MASK[sq(7, 7)] = 15 & ~BK

# Zobrist keys: deterministic seed => reproducible hashes across runs.
_rng = random.Random(0x5EED_C4E55)
Z_PIECE = {(p, c): [_rng.getrandbits(64) for _ in range(128)]
           for p in range(1, 7) for c in (WHITE, BLACK)}
Z_SIDE = _rng.getrandbits(64)
Z_CASTLE = [_rng.getrandbits(64) for _ in range(16)]
Z_EP = [_rng.getrandbits(64) for _ in range(8)]


@dataclass
class Undo:
    move: int
    captured: int
    castling: int
    ep: int
    halfmove: int
    hash: int


class Board:
    """Mutable chess position with make/unmake."""

    __slots__ = ("sq", "side", "castling", "ep", "halfmove", "fullmove",
                 "kings", "hash", "stack", "hash_history")

    def __init__(self, fen: str = STARTING_FEN):
        self.set_fen(fen)

    # ------------------------------------------------------------------ FEN
    def set_fen(self, fen: str) -> None:
        parts = fen.split()
        if len(parts) < 4:
            raise ValueError(f"FEN needs at least 4 fields: {fen!r}")
        placement, side, castling, ep = parts[:4]
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1

        self.sq = [EMPTY] * 128
        self.kings = {WHITE: -1, BLACK: -1}
        ranks = placement.split("/")
        if len(ranks) != 8:
            raise ValueError("FEN placement must have 8 ranks")
        for r_idx, row in enumerate(ranks):
            rank = 7 - r_idx
            file = 0
            for ch in row:
                if ch.isdigit():
                    file += int(ch)
                else:
                    color = WHITE if ch.isupper() else BLACK
                    ptype = CHAR_PIECES[ch.lower()]
                    if file > 7:
                        raise ValueError("FEN rank overflow")
                    s = sq(file, rank)
                    self.sq[s] = ptype * color
                    if ptype == KING:
                        if self.kings[color] != -1:
                            raise ValueError("more than one king per side")
                        self.kings[color] = s
                    file += 1
            if file != 8:
                raise ValueError(f"FEN rank {row!r} does not have 8 files")
        if self.kings[WHITE] == -1 or self.kings[BLACK] == -1:
            raise ValueError("each side needs exactly one king")

        self.side = WHITE if side == "w" else BLACK
        self.castling = 0
        for ch, bit in (("K", WK), ("Q", WQ), ("k", BK), ("q", BQ)):
            if ch in castling:
                self.castling |= bit
        self.ep = -1 if ep == "-" else parse_sq(ep)
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.stack: List[Undo] = []
        self._normalize_ep()
        self.hash = self.compute_hash()
        self.hash_history = [self.hash]

    def fen(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            row, empty = "", 0
            for file in range(8):
                p = self.sq[sq(file, rank)]
                if p == EMPTY:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                        empty = 0
                    ch = PIECE_CHARS[abs(p)]
                    row += ch.upper() if p > 0 else ch
            if empty:
                row += str(empty)
            rows.append(row)
        cast = "".join(ch for ch, bit in (("K", WK), ("Q", WQ), ("k", BK), ("q", BQ))
                       if self.castling & bit) or "-"
        ep = sq_name(self.ep) if self.ep != -1 else "-"
        return (f"{'/'.join(rows)} {'w' if self.side == WHITE else 'b'} {cast} {ep} "
                f"{self.halfmove} {self.fullmove}")

    def epd(self) -> str:
        """FEN without move counters: identifies the position for game theory."""
        return " ".join(self.fen().split()[:4])

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.sq = self.sq[:]
        b.side = self.side
        b.castling = self.castling
        b.ep = self.ep
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.kings = dict(self.kings)
        b.hash = self.hash
        b.stack = []
        b.hash_history = [self.hash]
        return b

    # -------------------------------------------------------------- hashing
    def _normalize_ep(self) -> None:
        """Keep an e.p. square only if an enemy pawn could pseudo-legally use it.

        This makes position identity (and therefore repetition detection)
        closer to the FIDE definition.  Residual deviation: a pawn that is
        pinned and so cannot legally capture e.p. still counts; documented in
        docs/proposal.md section 5.4.
        """
        if self.ep == -1:
            return
        pawn = PAWN * self.side
        behind = -16 * self.side  # from ep square towards capturing pawns
        for d in (behind - 1, behind + 1):
            s = self.ep + d
            if not (s & 0x88) and self.sq[s] == pawn:
                return
        self.ep = -1

    def compute_hash(self) -> int:
        h = 0
        for s in range(128):
            if s & 0x88:
                continue
            p = self.sq[s]
            if p:
                h ^= Z_PIECE[(abs(p), 1 if p > 0 else -1)][s]
        if self.side == BLACK:
            h ^= Z_SIDE
        h ^= Z_CASTLE[self.castling]
        if self.ep != -1:
            h ^= Z_EP[self.ep & 7]
        return h

    # -------------------------------------------------------------- attacks
    def is_attacked(self, target: int, by: int) -> bool:
        b = self.sq
        # pawns
        if by == WHITE:
            for d in (-15, -17):
                s = target + d
                if not (s & 0x88) and b[s] == PAWN:
                    return True
        else:
            for d in (15, 17):
                s = target + d
                if not (s & 0x88) and b[s] == -PAWN:
                    return True
        kn, kg = KNIGHT * by, KING * by
        for d in KNIGHT_DELTAS:
            s = target + d
            if not (s & 0x88) and b[s] == kn:
                return True
        for d in KING_DELTAS:
            s = target + d
            if not (s & 0x88) and b[s] == kg:
                return True
        bq, rq = (BISHOP * by, QUEEN * by), (ROOK * by, QUEEN * by)
        for d in BISHOP_DELTAS:
            s = target + d
            while not (s & 0x88):
                p = b[s]
                if p:
                    if p in bq:
                        return True
                    break
                s += d
        for d in ROOK_DELTAS:
            s = target + d
            while not (s & 0x88):
                p = b[s]
                if p:
                    if p in rq:
                        return True
                    break
                s += d
        return False

    def in_check(self, color: Optional[int] = None) -> bool:
        color = self.side if color is None else color
        return self.is_attacked(self.kings[color], -color)

    # -------------------------------------------------------------- movegen
    def pseudo_legal_moves(self) -> Iterator[int]:
        b, us = self.sq, self.side
        fwd = 16 * us
        start_rank = 1 if us == WHITE else 6
        promo_rank = 7 if us == WHITE else 0
        for s in range(128):
            if s & 0x88:
                continue
            p = b[s]
            if p == EMPTY or (p > 0) != (us == WHITE):
                continue
            t = abs(p)
            if t == PAWN:
                to = s + fwd
                if not (to & 0x88) and b[to] == EMPTY:
                    if to >> 4 == promo_rank:
                        for pr in (QUEEN, ROOK, BISHOP, KNIGHT):
                            yield make_move(s, to, pr)
                    else:
                        yield make_move(s, to)
                        to2 = to + fwd
                        if s >> 4 == start_rank and b[to2] == EMPTY:
                            yield make_move(s, to2, 0, FLAG_DOUBLE)
                for d in (fwd - 1, fwd + 1):
                    to = s + d
                    if to & 0x88:
                        continue
                    if b[to] * us < 0:
                        if to >> 4 == promo_rank:
                            for pr in (QUEEN, ROOK, BISHOP, KNIGHT):
                                yield make_move(s, to, pr)
                        else:
                            yield make_move(s, to)
                    elif to == self.ep:
                        yield make_move(s, to, 0, FLAG_EP)
            elif t == KNIGHT or t == KING:
                for d in (KNIGHT_DELTAS if t == KNIGHT else KING_DELTAS):
                    to = s + d
                    if not (to & 0x88) and b[to] * us <= 0:
                        yield make_move(s, to)
            else:
                deltas = (BISHOP_DELTAS if t == BISHOP else
                          ROOK_DELTAS if t == ROOK else KING_DELTAS)
                for d in deltas:
                    to = s + d
                    while not (to & 0x88):
                        q = b[to]
                        if q == EMPTY:
                            yield make_move(s, to)
                        else:
                            if q * us < 0:
                                yield make_move(s, to)
                            break
                        to += d
        # castling
        if self.castling:
            r = 0 if us == WHITE else 112
            ks, qs = (WK, WQ) if us == WHITE else (BK, BQ)
            king = KING * us
            if b[r + 4] == king:
                if (self.castling & ks and b[r + 7] == ROOK * us
                        and b[r + 5] == EMPTY and b[r + 6] == EMPTY
                        and not self.is_attacked(r + 4, -us)
                        and not self.is_attacked(r + 5, -us)
                        and not self.is_attacked(r + 6, -us)):
                    yield make_move(r + 4, r + 6, 0, FLAG_CASTLE)
                if (self.castling & qs and b[r] == ROOK * us
                        and b[r + 1] == EMPTY and b[r + 2] == EMPTY and b[r + 3] == EMPTY
                        and not self.is_attacked(r + 4, -us)
                        and not self.is_attacked(r + 3, -us)
                        and not self.is_attacked(r + 2, -us)):
                    yield make_move(r + 4, r + 2, 0, FLAG_CASTLE)

    def legal_moves(self) -> List[int]:
        out = []
        us = self.side
        for m in self.pseudo_legal_moves():
            self.push(m)
            if not self.is_attacked(self.kings[us], -us):
                out.append(m)
            self.pop()
        return out

    # ------------------------------------------------------------ make/undo
    def push(self, m: int) -> None:
        b, us = self.sq, self.side
        frm, to, promo, flag = m_from(m), m_to(m), m_promo(m), m_flag(m)
        piece = b[frm]
        captured = b[to]
        h = self.hash
        self.stack.append(Undo(m, captured, self.castling, self.ep, self.halfmove, h))

        zp = Z_PIECE
        color = us
        h ^= zp[(abs(piece), color)][frm]
        if captured:
            h ^= zp[(abs(captured), -color)][to]
        if flag == FLAG_EP:
            cap_sq = to - 16 * us
            captured = b[cap_sq]
            b[cap_sq] = EMPTY
            h ^= zp[(PAWN, -color)][cap_sq]
            self.stack[-1].captured = captured
        b[frm] = EMPTY
        placed = promo * us if promo else piece
        b[to] = placed
        h ^= zp[(abs(placed), color)][to]

        if flag == FLAG_CASTLE:
            r = frm & 0x70
            if to & 7 == 6:
                rf, rt = r + 7, r + 5
            else:
                rf, rt = r, r + 3
            b[rt], b[rf] = b[rf], EMPTY
            h ^= zp[(ROOK, color)][rf] ^ zp[(ROOK, color)][rt]

        if abs(piece) == KING:
            self.kings[us] = to

        h ^= Z_CASTLE[self.castling]
        self.castling &= CASTLE_MASK[frm] & CASTLE_MASK[to]
        h ^= Z_CASTLE[self.castling]

        if self.ep != -1:
            h ^= Z_EP[self.ep & 7]
        self.ep = (frm + to) // 2 if flag == FLAG_DOUBLE else -1
        self.side = -us
        self._normalize_ep()
        if self.ep != -1:
            h ^= Z_EP[self.ep & 7]

        self.halfmove = 0 if (abs(piece) == PAWN or captured) else self.halfmove + 1
        if us == BLACK:
            self.fullmove += 1
        h ^= Z_SIDE
        self.hash = h
        self.hash_history.append(h)

    def pop(self) -> int:
        u = self.stack.pop()
        self.hash_history.pop()
        m = u.move
        frm, to, promo, flag = m_from(m), m_to(m), m_promo(m), m_flag(m)
        self.side = -self.side
        us = self.side
        b = self.sq
        piece = PAWN * us if promo else b[to]
        b[frm] = piece
        if flag == FLAG_EP:
            b[to] = EMPTY
            b[to - 16 * us] = u.captured
        else:
            b[to] = u.captured
        if flag == FLAG_CASTLE:
            r = frm & 0x70
            if to & 7 == 6:
                rf, rt = r + 7, r + 5
            else:
                rf, rt = r, r + 3
            b[rf], b[rt] = b[rt], EMPTY
        if abs(piece) == KING:
            self.kings[us] = frm
        self.castling, self.ep, self.halfmove, self.hash = u.castling, u.ep, u.halfmove, u.hash
        if us == BLACK:
            self.fullmove -= 1
        return m

    # ------------------------------------------------------------- queries
    def is_capture(self, m: int) -> bool:
        return self.sq[m_to(m)] != EMPTY or m_flag(m) == FLAG_EP

    def gives_check(self, m: int) -> bool:
        self.push(m)
        c = self.in_check()
        self.pop()
        return c

    def is_checkmate(self) -> bool:
        return self.in_check() and not self.legal_moves()

    def is_stalemate(self) -> bool:
        return not self.in_check() and not self.legal_moves()

    def repetition_count(self) -> int:
        """Occurrences of the current position in this board's history."""
        return self.hash_history.count(self.hash)

    def piece_list(self) -> List[Tuple[int, int]]:
        """[(piece_code, square64), ...] for all pieces."""
        return [(self.sq[s], to64(s)) for s in range(128)
                if not (s & 0x88) and self.sq[s]]

    def parse_uci(self, text: str) -> int:
        for m in self.legal_moves():
            if move_uci(m) == text:
                return m
        raise ValueError(f"illegal or malformed move {text!r} in {self.fen()}")

    def __str__(self) -> str:
        lines = []
        for rank in range(7, -1, -1):
            row = []
            for file in range(8):
                p = self.sq[sq(file, rank)]
                ch = "." if p == EMPTY else PIECE_CHARS[abs(p)]
                row.append(ch.upper() if p > 0 else ch)
            lines.append(" ".join(row))
        return "\n".join(lines)


def board_from_pieces(pieces: List[Tuple[int, int]], side: int) -> Board:
    """Build a position (no castling, no e.p.) from [(piece_code, square64)]."""
    b = Board.__new__(Board)
    b.sq = [EMPTY] * 128
    b.kings = {WHITE: -1, BLACK: -1}
    for p, s64 in pieces:
        s = from64(s64)
        b.sq[s] = p
        if abs(p) == KING:
            b.kings[1 if p > 0 else -1] = s
    b.side = side
    b.castling = 0
    b.ep = -1
    b.halfmove = 0
    b.fullmove = 1
    b.stack = []
    b.hash = b.compute_hash()
    b.hash_history = [b.hash]
    return b


def perft(board: Board, depth: int) -> int:
    if depth == 0:
        return 1
    moves = board.legal_moves()
    if depth == 1:
        return len(moves)
    n = 0
    for m in moves:
        board.push(m)
        n += perft(board, depth - 1)
        board.pop()
    return n
