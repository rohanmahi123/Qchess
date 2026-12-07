"""Analyse a position: find a proof (WIN / LOSS / DRAW for the side to move),
build its certificate, and verify it independently.  If nothing can be
proved within the budget, return a clearly labelled heuristic opinion.

Order of methods (each is untrusted; the verifier decides):
  1. retrograde tablebase  (<= 5 pieces, pawns for one side; exact WDL)
  2. df-pn mate proof      ("side to move mates within n moves")      -> WIN
  3. df-pn loss proof      ("side to move is mated within n moves")   -> LOSS
  4. local retrograde      (whole reachable graph, cycles exact)      -> WIN/LOSS/DRAW
  5. alpha-beta            heuristic only                             -> UNPROVEN
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..core.board import Board, WHITE, move_uci
from ..core.notation import san
from . import codec, dag as D, retro, verifier
from .search import counting, dfpn

BUDGETS = {
    "quick":  {"mate_moves": 4, "dfpn_nodes": 60_000, "retro_cap": 0, "think": 1.0, "max_proof_nodes": 20_000},
    "normal": {"mate_moves": 6, "dfpn_nodes": 300_000, "retro_cap": 400_000, "think": 3.0, "max_proof_nodes": 150_000},
    "deep":   {"mate_moves": 10, "dfpn_nodes": 2_000_000, "retro_cap": 2_000_000, "think": 10.0, "max_proof_nodes": 3_000_000},
}


@dataclass
class Analysis:
    fen: str
    result: str                       # WIN / LOSS / DRAW (for side to move) or UNPROVEN
    proven: bool
    method: str
    best_move: Optional[str] = None
    best_san: Optional[str] = None
    plies_to_mate: Optional[int] = None
    search_depth: Optional[int] = None
    positions_examined: int = 0       # Board.push calls during search
    move_generations: int = 0         # Board.legal_moves calls during search
    search_seconds: float = 0.0
    build_seconds: float = 0.0
    certificate: Optional[bytes] = None
    report: Optional[verifier.Report] = None
    sizes: Dict[str, Optional[int]] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict:
        rep = self.report
        return {
            "fen": self.fen, "result": self.result, "proven": self.proven, "method": self.method,
            "best_move": self.best_move, "best_san": self.best_san,
            "plies_to_mate": self.plies_to_mate, "search_depth": self.search_depth,
            "positions_examined": self.positions_examined, "move_generations": self.move_generations,
            "search_seconds": round(self.search_seconds, 4), "build_seconds": round(self.build_seconds, 4),
            "sizes": self.sizes, "note": self.note,
            "verified": rep.ok if rep else None,
            "verifier_claim": rep.claim if rep else None,
            "verifier_result": rep.result if rep else None,
            "verify_seconds": round(rep.seconds, 4) if rep else None,
            "verify_errors": rep.errors if rep else [],
            "fifty_move_safe": rep.fifty_move_safe if rep else None,
            "sha256": rep.sha256 if rep else None,
        }


def tb_win_moves(reg):
    def f(x: Board):
        bm = reg.best_moves(x)
        return [m for m, v in bm if v == bm[0][1]]
    return f


def tb_nonloss_moves(reg):
    def f(x: Board):
        return [m for m, v in reg.best_moves(x) if v >= 0]
    return f


def _tablebase(b: Board):
    from ..play.player import _material_ok
    from ..solve.native import NativeRegistry, DEFAULT_DIR
    name = _material_ok(b)
    if name is None:
        return None
    if len(b.piece_list()) > 4 and not (DEFAULT_DIR / f"{name}.tbv").exists():
        return None
    try:
        reg = NativeRegistry()
        reg.probe(b)
    except Exception:  # noqa: BLE001
        return None
    return reg


def _finish(a: Analysis, root: Board, dags: List[D.ProofDAG], claim: str) -> Analysis:
    t = time.perf_counter()
    data = codec.encode(claim, dags)
    a.certificate = data
    a.build_seconds += time.perf_counter() - t
    a.report = verifier.verify_bytes(data, keep_tree=True)
    tree = dags[0].tree_size() if claim == "win" else None
    a.sizes = {"dag_nodes": sum(len(g.nodes) for g in dags), "dag_edges": sum(g.edges() for g in dags),
               "unfolded_tree_nodes": tree,
               "payload_bytes": a.report.bytes_payload, "certificate_bytes": len(data)}
    if a.report.ok and claim == "win":
        a.plies_to_mate = a.report.sections[0].root_height
    return a


def analyze(board: Board, budget: str = "normal") -> Analysis:
    cfg = BUDGETS[budget]
    b = board.copy()
    stm = "w" if b.side == WHITE else "b"
    opp = "b" if stm == "w" else "w"
    a = Analysis(b.fen(), "UNPROVEN", False, "none")
    if not b.legal_moves():
        a.result = ("LOSS (checkmated)" if b.in_check() else "DRAW (stalemate)")
        a.proven, a.method = True, "terminal position (rules)"
        return a

    # 1. tablebase
    reg = _tablebase(b)
    if reg is not None:
        from ..solve.tablebase import plies
        with counting() as c:
            t0 = time.perf_counter()
            v = reg.probe(b)
            best = reg.best_moves(b)[0][0]
            a.search_seconds = time.perf_counter() - t0
        a.method = "retrograde tablebase (C generator) -> certificate"
        a.best_move, a.best_san = move_uci(best), san(b, best)
        t0 = time.perf_counter()
        a.result = "WIN" if v > 0 else "LOSS" if v < 0 else "DRAW"
        try:
            with counting() as c2:
                if v != 0:
                    winner = stm if v > 0 else opp
                    dags = [D.build(b, winner, "win", tb_win_moves(reg), True,
                                    rank=lambda x: plies(reg.probe(x)), max_nodes=cfg["max_proof_nodes"])]
                else:
                    dags = [D.build(b, p, "nonloss", tb_nonloss_moves(reg), True,
                                    max_nodes=cfg["max_proof_nodes"]) for p in "wb"]
                a.build_seconds = time.perf_counter() - t0
                a = _finish(a, b, dags, "win" if v != 0 else "draw")
        except RuntimeError as e:
            a.build_seconds = time.perf_counter() - t0
            a.note = (f"EXACT per tablebase but NOT certified: {e} (budget '{budget}'); "
                      f"try a larger budget")
            a.positions_examined, a.move_generations = c.pushes, c.movegens
            return a
        a.positions_examined, a.move_generations = c.pushes + c2.pushes, c.movegens + c2.movegens
        a.note = "tablebase is precomputed; counts are the moves made while extracting the proof"
        a.proven = bool(a.report and a.report.ok)
        return a

    # 2./3. df-pn mate and loss proofs, iterative deepening on n
    with counting() as c:
        t0 = time.perf_counter()
        found = None
        for n in range(1, cfg["mate_moves"] + 1):
            r = dfpn(b, 2 * n - 1, True, cfg["dfpn_nodes"])
            if r.proven:
                found = ("WIN", stm, r, 2 * n - 1)
                break
            r = dfpn(b, 2 * n, False, cfg["dfpn_nodes"])
            if r.proven:
                found = ("LOSS", opp, r, 2 * n)
                break
        a.search_seconds = time.perf_counter() - t0
    a.positions_examined, a.move_generations = c.pushes, c.movegens
    if found:
        res, winner, r, k = found
        a.result, a.method, a.search_depth = res, f"df-pn ({'mate' if res == 'WIN' else 'loss'} proof, <= {k} plies)", k
        t0 = time.perf_counter()
        g = D.build(b, winner, "win", r.policy_fn(), True, rank=r.rank_fn())
        a.build_seconds = time.perf_counter() - t0
        if res == "WIN":
            mv = r.policy_fn()(b)
            a.best_move, a.best_san = move_uci(mv), san(b, mv)
        a = _finish(a, b, [g], "win")
        a.proven = a.report.ok
        if res == "LOSS":
            _heuristic_move(a, b, 0.5)
        return a

    # 4. local retrograde
    if cfg["retro_cap"]:
        with counting() as c:
            t0 = time.perf_counter()
            try:
                sol = retro.solve(b, cap=cfg["retro_cap"], time_limit=120)
            except retro.TooLarge as e:
                sol = None
                a.note = f"local retrograde gave up: {e}"
            a.search_seconds += time.perf_counter() - t0
        a.positions_examined += c.pushes
        a.move_generations += c.movegens
        if sol is not None:
            v, d = sol.probe(b)
            a.method = f"local retrograde ({sol.positions} reachable positions, cycles exact)"
            t0 = time.perf_counter()
            if v != retro.DRAW:
                winner = stm if v == retro.WIN else opp
                g = D.build(b, winner, "win", sol.win_moves, True, rank=sol.rank,
                            max_nodes=cfg["max_proof_nodes"])
                a.result = "WIN" if v == retro.WIN else "LOSS"
                a.build_seconds = time.perf_counter() - t0
                a = _finish(a, b, [g], "win")
            else:
                gw = D.build(b, "w", "nonloss", sol.nonloss_moves, True, max_nodes=cfg["max_proof_nodes"])
                gb = D.build(b, "b", "nonloss", sol.nonloss_moves, True, max_nodes=cfg["max_proof_nodes"])
                a.result = "DRAW"
                a.build_seconds = time.perf_counter() - t0
                mv = sol.nonloss_policy(b)
                a = _finish(a, b, [gw, gb], "draw")
            if v == retro.WIN:
                mv = sol.win_policy(b)
            elif v == retro.LOSS:
                mv = max(((d2, m) for m, v2, d2 in sol._children(b)), key=lambda x: x[0])[1]
            a.best_move, a.best_san = move_uci(mv), san(b, mv)
            a.proven = a.report.ok
            return a

    # 5. heuristic
    a.method = "alpha-beta (heuristic, NOT a proof)"
    _heuristic_move(a, b, cfg["think"])
    return a


def _heuristic_move(a: Analysis, b: Board, seconds: float) -> None:
    from ..search.alphabeta import Searcher
    with counting() as c:
        r = Searcher().search(b, max_depth=64, time_limit=seconds)
    if a.best_move is None and r.best_move is not None:
        a.best_move, a.best_san = move_uci(r.best_move), san(b, r.best_move)
    if not a.proven:
        a.search_depth = r.stats.depth_reached
        a.positions_examined += c.pushes
        a.move_generations += c.movegens
        a.search_seconds += r.stats.elapsed
        a.note = (a.note + "; " if a.note else "") + (
            f"heuristic score {r.score / 100:+.2f} pawns at depth {r.stats.depth_reached}"
            if not r.is_mate_score else f"heuristic mate score (unproven) {r.mate_in()}")
