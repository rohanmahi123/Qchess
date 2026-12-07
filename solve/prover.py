"""Proof search and certificate generation.

* ``prove_mate``: depth-bounded proof-number search (Allis 1994) for
  "side to move forces checkmate within n moves".  A bounded mate proof is
  sound under any repetition / move-count rule (the game ends before they
  matter), which is why it is the natural first proof object.
* ``win_certificate_from_tb`` / ``nonloss_certificate_from_tb``: extract
  checkable certificates from a retrograde-solved table.

Search heuristics (move ordering, proof-number initialisation -- or a
quantum subroutine in later phases) only change how fast a proof is found,
never whether an emitted certificate is valid: validity is decided by
``certificate.verify``.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..core.board import Board, WHITE, move_uci
from .certificate import Certificate
from .tablebase import TablebaseRegistry, DRAW, negate_step, plies

INF = float("inf")


class _Node:
    __slots__ = ("move", "parent", "children", "pn", "dn", "is_or", "plies_left", "expanded")

    def __init__(self, move, parent, is_or, plies_left):
        self.move = move
        self.parent = parent
        self.children: List["_Node"] = []
        self.pn = 1.0
        self.dn = 1.0
        self.is_or = is_or
        self.plies_left = plies_left
        self.expanded = False


@dataclass
class ProofResult:
    proven: bool
    disproven: bool
    nodes: int
    seconds: float
    certificate: Optional[Certificate] = None
    main_line: List[str] = field(default_factory=list)


def _board_at(root: Board, node: _Node) -> Board:
    path = []
    while node.parent is not None:
        path.append(node.move)
        node = node.parent
    b = root.copy()
    for m in reversed(path):
        b.push(m)
    return b


def prove_mate(root_board: Board, max_moves: int, node_limit: int = 2_000_000,
               time_limit: Optional[float] = None) -> ProofResult:
    """Prove (or refute) that the side to move mates in <= max_moves moves."""
    t0 = time.perf_counter()
    root = _Node(None, None, True, 2 * max_moves - 1)
    count = 1

    def evaluate_leaf(n: _Node, b: Board) -> None:
        moves = b.legal_moves()
        if not moves:
            mated = b.in_check()
            # mated side is the side to move; AND node = defender to move
            win = mated and not n.is_or
            n.pn, n.dn = (0.0, INF) if win else (INF, 0.0)
            n.expanded = True
        elif n.plies_left <= 0:
            n.pn, n.dn = INF, 0.0
            n.expanded = True
        elif n.is_or:
            n.pn, n.dn = 1.0, float(len(moves))
        else:
            n.pn, n.dn = float(len(moves)), 1.0

    evaluate_leaf(root, root_board.copy())

    def update(n: _Node) -> None:
        while n is not None:
            if n.is_or:
                pn = min(c.pn for c in n.children)
                dn = sum(c.dn for c in n.children)
            else:
                pn = sum(c.pn for c in n.children)
                dn = min(c.dn for c in n.children)
            if pn == n.pn and dn == n.dn:
                break
            n.pn, n.dn = pn, dn
            n = n.parent

    while root.pn not in (0.0, INF) and root.dn not in (0.0, INF):
        if count >= node_limit or (time_limit and time.perf_counter() - t0 > time_limit):
            break
        n = root
        while n.expanded:
            n = min(n.children, key=(lambda c: c.pn) if n.is_or else (lambda c: c.dn))
        b = _board_at(root_board, n)
        n.expanded = True
        for m in b.legal_moves():
            c = _Node(m, n, not n.is_or, n.plies_left - 1)
            b.push(m)
            evaluate_leaf(c, b)
            b.pop()
            n.children.append(c)
            count += 1
        update(n)
        if n.parent is None and not n.children:
            break

    proven = root.pn == 0.0
    res = ProofResult(proven, root.dn == 0.0, count, time.perf_counter() - t0)
    if proven:
        res.certificate = _mate_certificate(root_board, root, max_moves)
        line, n = [], root
        while n.children:  # one illustrative line: proving move / first reply
            n = next(c for c in n.children if c.pn == 0.0) if n.is_or else n.children[0]
            line.append(move_uci(n.move))
        res.main_line = line
    return res


def _mate_certificate(root_board: Board, root: _Node, max_moves: int) -> Certificate:
    nodes: Dict[str, dict] = {}
    player = "w" if root_board.side == WHITE else "b"
    b = root_board.copy()

    def put(key, rank, move):
        # min-rank merge is sound: each stored entry is a genuinely proven
        # occurrence whose children are stored with rank <= its rank - 1.
        old = nodes.get(key)
        if old is None or rank < old["rank"]:
            nodes[key] = {"rank": rank, "move": move}

    def walk(n: _Node):
        key = b.epd()
        if n.is_or:
            if not n.children:  # cannot happen in a proven OR node except root-mate
                return
            c = next(c for c in n.children if c.pn == 0.0)
            put(key, n.plies_left, move_uci(c.move))
            b.push(c.move)
            if c.children:
                walk(c)
            elif not b.is_checkmate():
                raise AssertionError("proved leaf is not mate")
            b.pop()
        else:
            put(key, n.plies_left, None)
            for c in n.children:
                b.push(c.move)
                walk(c)
                b.pop()

    walk(root)
    return Certificate("win", player, root_board.epd() + f" {root_board.halfmove} {root_board.fullmove}",
                       nodes, {"generator": "qchess.solve.prover.prove_mate",
                               "claim_text": f"{player} mates within {max_moves} moves"})


# ------------------------------------------------------ tablebase extraction
def win_certificate_from_tb(reg: TablebaseRegistry, board: Board) -> Certificate:
    v = reg.probe(board)
    if v <= 0:
        raise ValueError("side to move does not win this position")
    player = "w" if board.side == WHITE else "b"
    nodes: Dict[str, dict] = {}
    queue = deque([board.copy()])
    while queue:
        b = queue.popleft()
        key = b.epd()
        if key in nodes:
            continue
        val = reg.probe(b)
        mover_is_player = (b.side == WHITE) == (player == "w")
        if mover_is_player:
            m, mv_val = reg.best_moves(b)[0]
            assert mv_val == val
            nodes[key] = {"rank": plies(val), "move": move_uci(m)}
            b.push(m)
            if not b.is_checkmate():
                queue.append(b.copy())
            b.pop()
        else:
            nodes[key] = {"rank": plies(val), "move": None}
            for m in b.legal_moves():
                b.push(m)
                queue.append(b.copy())
                b.pop()
    return Certificate("win", player, board.epd() + " 0 1", nodes,
                       {"generator": "qchess.solve.prover.win_certificate_from_tb",
                        "claim_text": f"{player} forces mate; tablebase DTM {plies(v)} plies"})


def nonloss_certificate_from_tb(reg: TablebaseRegistry, board: Board, player: str) -> Certificate:
    """Invariant set of positions in which `player` (w/b) is not losing."""
    pside = WHITE if player == "w" else -WHITE
    v = reg.probe(board)
    v_player = v if board.side == pside else -v
    if v_player < 0:
        raise ValueError(f"{player} loses this position; no non-loss certificate exists")
    nodes: Dict[str, dict] = {}
    queue = deque([board.copy()])
    while queue:
        b = queue.popleft()
        key = b.epd()
        if key in nodes:
            continue
        moves = b.legal_moves()
        if b.side == pside:
            if not moves:
                nodes[key] = {"move": None}
                continue
            m, mv_val = reg.best_moves(b)[0]
            assert mv_val >= DRAW, "invariant violated: player position is lost"
            nodes[key] = {"move": move_uci(m)}
            b.push(m)
            if b.legal_moves() and not _dead(b):
                queue.append(b.copy())
            b.pop()
        else:
            nodes[key] = {"move": None}
            for m in moves:
                b.push(m)
                if not _dead(b):
                    queue.append(b.copy())
                b.pop()
    return Certificate("nonloss", player, board.epd() + " 0 1", nodes,
                       {"generator": "qchess.solve.prover.nonloss_certificate_from_tb"})


def _dead(b: Board) -> bool:
    from ..core.board import KING, KNIGHT, BISHOP
    others = [p for p, _ in b.piece_list() if abs(p) != KING]
    return len(others) == 0 or (len(others) == 1 and abs(others[0]) in (KNIGHT, BISHOP))


# ------------------------------------------------------------------- df-pn
@dataclass
class DfpnResult:
    proven: bool
    disproven: bool
    nodes: int            # MID expansions (move generations)
    tt_entries: int
    seconds: float
    certificate: Optional[Certificate] = None


class Dfpn:
    """Depth-first proof-number search (Nagai 2002) for bounded mate proofs,
    with a transposition table keyed by (position hash, plies left).

    Soundness with transpositions: a "mate within k plies" value depends
    only on the position and k, never on the path, so the graph-history-
    interaction problem cannot arise.  Monotonicity is exploited: a proof
    with k plies is a proof for every k' >= k, a disproof with k plies is a
    disproof for every k' <= k.
    """

    INF = 10 ** 9

    def __init__(self, node_limit: int = 5_000_000):
        self.tt: Dict[tuple, tuple] = {}      # (hash, k) -> (pn, dn)
        self.proven: Dict[int, tuple] = {}    # hash -> (min k, move or None, epd)
        self.disproven: Dict[int, int] = {}   # hash -> max k disproved
        self.nodes = 0
        self.node_limit = node_limit

    def _lookup(self, h: int, k: int, is_or: bool):
        p = self.proven.get(h)
        if p is not None and p[0] <= k:
            return 0, self.INF
        d = self.disproven.get(h)
        if d is not None and d >= k:
            return self.INF, 0
        return self.tt.get((h, k), (1, 1))

    def _store(self, b: Board, k: int, pn: int, dn: int, move=None):
        h = b.hash
        if pn == 0:
            old = self.proven.get(h)
            if old is None or k < old[0]:
                self.proven[h] = (k, move, b.epd())
        elif dn == 0:
            if self.disproven.get(h, -1) < k:
                self.disproven[h] = k
        else:
            self.tt[(h, k)] = (pn, dn)

    def _mid(self, b: Board, k: int, is_or: bool, th_pn: int, th_dn: int) -> None:
        self.nodes += 1
        moves = b.legal_moves()
        if not moves:
            win = (not is_or) and b.in_check()
            self._store(b, k, 0 if win else self.INF, self.INF if win else 0)
            return
        if k <= 0:
            self._store(b, k, self.INF, 0)
            return
        kids = []
        for m in moves:
            b.push(m)
            kids.append((m, b.hash))
            b.pop()
        while True:
            vals = [self._lookup(h, k - 1, not is_or) for _, h in kids]
            if is_or:
                pn = min(v[0] for v in vals)
                dn = min(self.INF, sum(v[1] for v in vals))
            else:
                pn = min(self.INF, sum(v[0] for v in vals))
                dn = min(v[1] for v in vals)
            if pn >= th_pn or dn >= th_dn or self.nodes >= self.node_limit:
                move = None
                if pn == 0 and is_or:
                    move = kids[min(range(len(kids)), key=lambda i: vals[i][0])][0]
                self._store(b, k, pn, dn, move)
                return
            # choose the most-proving child and its second-best sibling
            key = (lambda i: vals[i][0]) if is_or else (lambda i: vals[i][1])
            order = sorted(range(len(kids)), key=key)
            best = order[0]
            second = key(order[1]) if len(order) > 1 else self.INF
            bp, bd = vals[best]
            if is_or:
                c_pn, c_dn = min(th_pn, second + 1), th_dn - dn + bd
            else:
                c_pn, c_dn = th_pn - pn + bp, min(th_dn, second + 1)
            b.push(kids[best][0])
            self._mid(b, k - 1, not is_or, c_pn, c_dn)
            b.pop()

    def prove_mate(self, board: Board, max_moves: int) -> DfpnResult:
        t0 = time.perf_counter()
        b = board.copy()
        k = 2 * max_moves - 1
        self._mid(b, k, True, self.INF, self.INF)
        pn, dn = self._lookup(b.hash, k, True)
        res = DfpnResult(pn == 0, dn == 0, self.nodes, len(self.tt) + len(self.proven)
                         + len(self.disproven), time.perf_counter() - t0)
        if res.proven:
            res.certificate = self._certificate(board, k, max_moves)
        return res

    def _certificate(self, root: Board, k_root: int, max_moves: int) -> Certificate:
        """Extract a ranked DAG certificate from the proven table."""
        player_white = root.side == WHITE
        nodes: Dict[str, dict] = {}
        stack = [root.copy()]
        while stack:
            b = stack.pop()
            key = b.epd()
            if key in nodes:
                continue
            ent = self.proven.get(b.hash)
            if ent is None:
                raise AssertionError(f"unproven node in proof: {b.fen()}")
            k, move, _ = ent
            if (b.side == WHITE) == player_white:
                nodes[key] = {"rank": k, "move": move_uci(move)}
                b.push(move)
                if not b.is_checkmate():
                    stack.append(b.copy())
            else:
                nodes[key] = {"rank": k, "move": None}
                for m in b.legal_moves():
                    b.push(m)
                    stack.append(b.copy())
                    b.pop()
        player = "w" if player_white else "b"
        return Certificate("win", player, root.epd() + f" {root.halfmove} {root.fullmove}", nodes,
                           {"generator": "qchess.solve.prover.Dfpn",
                            "claim_text": f"{player} mates within {max_moves} moves"})


def dfpn_prove_mate(board: Board, max_moves: int, node_limit: int = 5_000_000) -> DfpnResult:
    return Dfpn(node_limit).prove_mate(board, max_moves)
