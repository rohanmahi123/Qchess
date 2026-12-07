"""Move selection for playing games, and game-over detection.

Order of preference (strongest evidence first):
  1. tablebase  -- exact DTM-optimal move when the material is covered by an
                   already-built native table (or <= 4 pieces, built on demand
                   in a few seconds; pawns on one side only);
  2. proof      -- a forced mate found by df-pn within a small node budget
                   (a verified certificate exists for it);
  3. search     -- heuristic alpha-beta (an opinion, not a proof).
The `source` field always says which one produced the move.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from ..core.board import Board, KING, KNIGHT, BISHOP, PAWN, move_uci
from ..core.notation import san, line_to_san
from ..search.alphabeta import Searcher
from ..solve.tablebase import describe, plies


@dataclass
class EngineMove:
    move: int
    uci: str
    san: str
    source: str            # tablebase | proof | search
    detail: str
    pv: List[str] = field(default_factory=list)
    seconds: float = 0.0


def _material_ok(board: Board) -> Optional[str]:
    pl = board.piece_list()
    if len(pl) > 5 or board.castling or board.ep != -1:
        return None
    wp = any(p == PAWN for p, _ in pl)
    bp = any(p == -PAWN for p, _ in pl)
    if wp and bp:
        return None
    from ..solve.tablebase import material_name
    return material_name(sorted((p for p, _ in pl), reverse=True))


def tablebase_move(board: Board, build_limit: int = 4) -> Optional[EngineMove]:
    name = _material_ok(board)
    if name is None:
        return None
    try:
        from ..solve.native import NativeRegistry, DEFAULT_DIR
        if len(board.piece_list()) > build_limit and not (DEFAULT_DIR / f"{name}.tbv").exists():
            return None  # 5-piece tables are too slow to build mid-game
        reg = NativeRegistry()
        best = reg.best_moves(board.copy())  # a failed probe must not disturb the game
    except Exception:  # noqa: BLE001  (no compiler, unsupported material, ...)
        return None
    if not best:
        return None
    m, v = best[0]
    return EngineMove(m, move_uci(m), san(board, m), "tablebase", f"exact: {describe(v)}")


def proof_move(board: Board, max_moves: int = 3, node_limit: int = 3_000) -> Optional[EngineMove]:
    """Cheap check for a provable short mate (budget ~0.5 s in Python)."""
    from ..solve.prover import Dfpn
    for n in range(1, max_moves + 1):
        d = Dfpn(node_limit)
        r = d.prove_mate(board.copy(), n)
        if r.proven:
            ent = d.proven.get(board.hash)
            m = ent[1]
            return EngineMove(m, move_uci(m), san(board, m), "proof",
                              f"forced mate in {n} (proved by df-pn, certificate "
                              f"{len(r.certificate.nodes)} positions)")
    return None


def choose_move(board: Board, think_seconds: float = 3.0, use_tablebase: bool = True,
                use_proof: bool = True) -> EngineMove:
    t0 = time.perf_counter()
    board = board.copy()
    if board.is_attacked(board.kings[-board.side], board.side):
        raise ValueError("illegal position: the side not to move is in check")
    em = None
    if use_tablebase:
        em = tablebase_move(board)
    if em is None and use_proof:
        em = proof_move(board)
    if em is None:
        s = Searcher()
        r = s.search(board, max_depth=64, time_limit=think_seconds)
        m = r.best_move if r.best_move is not None else board.legal_moves()[0]
        score = (f"mate in {r.mate_in()}" if r.is_mate_score
                 else f"{r.score / 100:+.2f} pawns")
        em = EngineMove(m, move_uci(m), san(board, m), "search",
                        f"heuristic {score}, depth {r.stats.depth_reached}, "
                        f"{r.stats.nodes + r.stats.qnodes} nodes",
                        line_to_san(board, r.pv[:6]).split() if r.pv else [])
    em.seconds = time.perf_counter() - t0
    return em


def game_status(board: Board) -> Optional[str]:
    """None while the game goes on; otherwise a result description."""
    if not board.legal_moves():
        if board.in_check():
            return ("0-1" if board.side == 1 else "1-0") + " checkmate"
        return "1/2-1/2 stalemate"
    if board.repetition_count() >= 3:
        return "1/2-1/2 threefold repetition"
    if board.halfmove >= 100:
        return "1/2-1/2 fifty-move rule"
    others = [p for p, _ in board.piece_list() if abs(p) != KING]
    if not others or (len(others) == 1 and abs(others[0]) in (KNIGHT, BISHOP)):
        return "1/2-1/2 insufficient material"
    return None
