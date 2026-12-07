"""Board symmetries used by the certificate *builder* (untrusted side).

The 8 square maps below are part of the certificate format specification
(docs/proposal.md, Part II).  The verifier re-implements the same table on
python-chess boards independently.

Validity (value-preserving): a symmetry may be applied only when the position
has no castling rights.  With pawns on the board only the identity and the
left-right mirror (t=1) are valid, because pawns move in a fixed direction.
"""

from __future__ import annotations

from typing import Callable, List, Tuple

from ..core.board import Board, PAWN, to64

# (file, rank) -> (file, rank); index = transform id
MAPS: List[Callable[[int, int], Tuple[int, int]]] = [
    lambda f, r: (f, r),            # 0 identity
    lambda f, r: (7 - f, r),        # 1 mirror a<->h
    lambda f, r: (f, 7 - r),        # 2 mirror rank 1<->8
    lambda f, r: (7 - f, 7 - r),    # 3 rotate 180
    lambda f, r: (r, f),            # 4 transpose a1-h8
    lambda f, r: (7 - r, 7 - f),    # 5 transpose a8-h1
    lambda f, r: (r, 7 - f),        # 6 rotate 90
    lambda f, r: (7 - r, f),        # 7 rotate 270
]


def map64(s: int, t: int) -> int:
    f, r = MAPS[t](s & 7, s >> 3)
    return r * 8 + f


def allowed(b: Board) -> List[int]:
    if b.castling:
        return [0]
    if any(abs(p) == PAWN for p, _ in b.piece_list()):
        return [0, 1]
    return list(range(8))


def signature(b: Board, t: int = 0) -> tuple:
    """Hashable description of the image of ``b`` under transform t."""
    pcs = tuple(sorted((p, map64(s, t)) for p, s in b.piece_list()))
    ep = map64(to64(b.ep), t) if b.ep != -1 else -1
    return (pcs, b.side, b.castling, ep)


def canonical(b: Board, use_symmetry: bool) -> tuple:
    if not use_symmetry:
        return signature(b, 0)
    return min(signature(b, t) for t in allowed(b))


def find_transform(rep: Board, child: Board) -> int:
    """t such that T_t(rep) == child, or -1."""
    target = signature(child, 0)
    for t in allowed(child):
        if signature(rep, t) == target:
            return t
    return -1
