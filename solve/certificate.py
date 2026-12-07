"""Proof certificates and an independent verifier.

A certificate lets anyone check a game-theoretic claim WITHOUT trusting the
engine, search, heuristics or (quantum or classical) hardware that found it.
The verifier only needs a chess rules implementation; by default it uses
python-chess, which was developed independently of ``qchess.core``, so a
bug in our move generator cannot silently validate a false proof.

Two certificate kinds cover every possible game value:

WIN certificate ("player P can force checkmate from root"):
    nodes: EPD -> {"rank": r, "move": uci | None}
    For every node N:
      * P to move: N.move is legal and leads either to checkmate, or to a
        node M with rank(M) < rank(N).
      * opponent to move: N is checkmate (done), or N is not stalemate and
        EVERY legal reply leads to a node M with rank(M) < rank(N).
    Ranks are non-negative integers that strictly decrease along every play
    consistent with the strategy, so every such play is finite and can only
    end in checkmate of the opponent.  (A well-founded "attractor" proof;
    repetitions are impossible because ranks decrease.)
    Moreover mate occurs within rank(root) plies, so if
    rank(root) + halfmove_clock(root) < 100 the 50/75-move rules cannot
    intervene and the claim holds under the full FIDE laws.

NON-LOSS certificate ("player P can avoid ever being checkmated"):
    nodes: EPD -> {"move": uci | None}, a finite set S closed under play:
      * P to move: P is stalemated (draw), or N.move is legal and leads to
        a terminal non-loss (opponent mated/stalemated, dead position) or to
        a node in S.  P to move AND checkmated is a verification failure.
      * opponent to move: N has no legal moves (mate or stalemate: fine), or
        EVERY legal reply leads to a node in S or a dead position.
    Any play consistent with the strategy stays in S forever or ends in a
    non-loss terminal; since S is finite, infinite play repeats a position
    infinitely often, which under FIDE (fivefold repetition, 75-move rule)
    is a draw.  This is a *safety-game invariant*.

WIN-STRATEGY certificate (compressed form of WIN, Phase 2):
    nodes: EPD -> {"move": uci} for P-to-move positions only.  No ranks and
    no defender positions are stored; the verifier regenerates every
    defender reply itself, explores the induced strategy graph from the
    root, and accepts iff that graph is finite, ACYCLIC and every sink is
    the opponent checkmated.  Acyclicity replaces the explicit ranking
    function (the verifier computes the ranks as longest-path heights).

A DRAW proof of a position = NON-LOSS for White + NON-LOSS for Black.
A LOSS for the side to move = WIN certificate for the other side.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

FORMAT = "qchess-cert/1"


# ------------------------------------------------------------- rules oracle
class RulesOracle:
    """Minimal interface the verifier needs."""
    name = "abstract"

    def load(self, epd: str): ...
    def side_to_move(self, pos) -> str: ...
    def legal_moves(self, pos) -> List[str]: ...
    def play(self, pos, uci: str): ...
    def key(self, pos) -> str: ...
    def is_checkmate(self, pos) -> bool: ...
    def is_stalemate(self, pos) -> bool: ...
    def is_dead(self, pos) -> bool: ...


class PythonChessOracle(RulesOracle):
    """Independent rules implementation (python-chess)."""

    def __init__(self):
        import chess
        self.chess = chess
        self.name = f"python-chess {chess.__version__}"

    def load(self, epd):
        b = self.chess.Board(epd + " 0 1") if len(epd.split()) == 4 else self.chess.Board(epd)
        return b

    def side_to_move(self, pos):
        return "w" if pos.turn else "b"

    def legal_moves(self, pos):
        return [m.uci() for m in pos.legal_moves]

    def play(self, pos, uci):
        nb = pos.copy(stack=False)
        nb.push(self.chess.Move.from_uci(uci))
        return nb

    def key(self, pos):
        # EPD with e.p. square only when a legal e.p. capture exists
        return pos.epd(en_passant="legal")

    def is_checkmate(self, pos):
        return pos.is_checkmate()

    def is_stalemate(self, pos):
        return pos.is_stalemate()

    def is_dead(self, pos):
        # Conservative: only bare kings, or K + single minor vs K.
        pm = pos.piece_map()
        others = [p for p in pm.values() if p.piece_type != self.chess.KING]
        return len(others) == 0 or (len(others) == 1 and
                                    others[0].piece_type in (self.chess.KNIGHT, self.chess.BISHOP))


class QChessOracle(RulesOracle):
    """Our own rules engine (used only when python-chess is unavailable or
    for cross-checking)."""

    def __init__(self):
        from ..core import board as B
        self.B = B
        self.name = "qchess.core"

    def load(self, epd):
        return self.B.Board(epd if len(epd.split()) > 4 else epd + " 0 1")

    def side_to_move(self, pos):
        return "w" if pos.side == self.B.WHITE else "b"

    def legal_moves(self, pos):
        return [self.B.move_uci(m) for m in pos.legal_moves()]

    def play(self, pos, uci):
        nb = pos.copy()
        nb.push(nb.parse_uci(uci))
        return nb

    def key(self, pos):
        return pos.epd()

    def is_checkmate(self, pos):
        return pos.is_checkmate()

    def is_stalemate(self, pos):
        return pos.is_stalemate()

    def is_dead(self, pos):
        others = [p for p, _ in pos.piece_list() if abs(p) != self.B.KING]
        return len(others) == 0 or (len(others) == 1 and abs(others[0]) in (self.B.KNIGHT, self.B.BISHOP))


def default_oracle() -> RulesOracle:
    try:
        return PythonChessOracle()
    except ImportError:
        return QChessOracle()


# --------------------------------------------------------------- data type
@dataclass
class Certificate:
    kind: str                 # "win" | "nonloss"
    player: str               # "w" | "b"
    root: str                 # EPD
    nodes: Dict[str, dict]
    meta: Dict[str, object] = field(default_factory=dict)

    def to_json(self) -> str:
        body = {"format": FORMAT, "kind": self.kind, "player": self.player,
                "root": self.root, "nodes": self.nodes, "meta": self.meta}
        return json.dumps(body, sort_keys=True, indent=1)

    @staticmethod
    def from_json(text: str) -> "Certificate":
        d = json.loads(text)
        if d.get("format") != FORMAT:
            raise ValueError(f"unknown certificate format {d.get('format')!r}")
        return Certificate(d["kind"], d["player"], d["root"], d["nodes"], d.get("meta", {}))

    def to_strategy(self) -> "Certificate":
        """Compress a WIN certificate to strategy-only form."""
        if self.kind != "win":
            raise ValueError("only win certificates can be compressed")
        nodes = {k: {"move": v["move"]} for k, v in self.nodes.items() if v.get("move")}
        return Certificate("win-strategy", self.player, self.root, nodes, dict(self.meta))

    def digest(self) -> str:
        """SHA-256 of the claim and proof content (excluding metadata)."""
        body = json.dumps({"kind": self.kind, "player": self.player, "root": self.root,
                           "nodes": self.nodes}, sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()


@dataclass
class VerificationReport:
    ok: bool
    kind: str
    player: str
    root: str
    nodes_checked: int
    edges_checked: int
    oracle: str
    seconds: float
    root_rank: Optional[int] = None
    fide_50_move_safe: Optional[bool] = None
    errors: List[str] = field(default_factory=list)
    digest: str = ""

    def summary(self) -> str:
        status = "VALID" if self.ok else "INVALID"
        s = (f"[{status}] {self.kind} certificate for {'White' if self.player == 'w' else 'Black'}"
             f" | root {self.root} | {self.nodes_checked} nodes, {self.edges_checked} edges"
             f" | rules oracle: {self.oracle} | {self.seconds:.2f}s")
        if self.root_rank is not None:
            s += f" | mate within {self.root_rank} plies; 50-move-safe={self.fide_50_move_safe}"
        if self.errors:
            s += "\n  first errors: " + "; ".join(self.errors[:5])
        return s


# ---------------------------------------------------------------- verifier
def verify(cert: Certificate, oracle: Optional[RulesOracle] = None,
           max_errors: int = 20) -> VerificationReport:
    oracle = oracle or default_oracle()
    if cert.kind == "win-strategy":
        return _verify_strategy(cert, oracle, max_errors)
    t0 = time.perf_counter()
    errors: List[str] = []
    edges = 0
    P = cert.player
    if cert.kind not in ("win", "nonloss") or P not in ("w", "b"):
        errors.append("malformed claim")
    # Normalise node keys through the oracle so key conventions cannot be abused.
    nodes: Dict[str, dict] = {}
    positions = {}
    for k, v in cert.nodes.items():
        try:
            pos = oracle.load(k)
        except Exception as e:  # noqa: BLE001
            errors.append(f"unparseable node {k!r}: {e}")
            continue
        nk = oracle.key(pos)
        if nk in nodes:
            errors.append(f"duplicate node {nk}")
        nodes[nk] = v
        positions[nk] = pos
    root_pos = oracle.load(cert.root)
    root_key = oracle.key(root_pos)
    if root_key not in nodes:
        errors.append("root is not a node of the certificate")

    def rank(k):
        r = nodes[k].get("rank")
        return r if isinstance(r, int) and r >= 0 else None

    for k, spec in nodes.items():
        if len(errors) >= max_errors:
            break
        pos = positions[k]
        mover = oracle.side_to_move(pos)
        legal = oracle.legal_moves(pos)
        if cert.kind == "win":
            r = rank(k)
            if r is None:
                errors.append(f"{k}: missing/invalid rank")
                continue
            if mover == P:
                mv = spec.get("move")
                if mv not in legal:
                    errors.append(f"{k}: move {mv!r} is not legal")
                    continue
                child = oracle.play(pos, mv)
                edges += 1
                if oracle.is_checkmate(child):
                    continue
                ck = oracle.key(child)
                if ck not in nodes or rank(ck) is None or rank(ck) >= r:
                    errors.append(f"{k}: after {mv} reaches {ck} which is not a lower-rank node")
            else:
                if oracle.is_checkmate(pos):
                    continue
                if not legal:
                    errors.append(f"{k}: opponent stalemated (draw, not a win)")
                    continue
                for mv in legal:
                    child = oracle.play(pos, mv)
                    edges += 1
                    ck = oracle.key(child)
                    if ck not in nodes or rank(ck) is None or rank(ck) >= r:
                        errors.append(f"{k}: reply {mv} escapes to {ck}")
                        break
        else:  # nonloss
            if mover == P:
                if not legal:
                    if oracle.is_checkmate(pos):
                        errors.append(f"{k}: player is checkmated")
                    continue
                mv = spec.get("move")
                if mv not in legal:
                    errors.append(f"{k}: move {mv!r} is not legal")
                    continue
                child = oracle.play(pos, mv)
                edges += 1
                if (oracle.is_checkmate(child) or oracle.is_stalemate(child)
                        or oracle.is_dead(child)):
                    continue
                if oracle.key(child) not in nodes:
                    errors.append(f"{k}: after {mv} leaves the invariant set")
            else:
                for mv in legal:
                    child = oracle.play(pos, mv)
                    edges += 1
                    if oracle.is_dead(child):
                        continue
                    if oracle.key(child) not in nodes:
                        errors.append(f"{k}: reply {mv} leaves the invariant set")
                        break

    root_rank = rank(root_key) if (cert.kind == "win" and root_key in nodes) else None
    safe = None
    if root_rank is not None:
        hm = int(cert.root.split()[4]) if len(cert.root.split()) > 4 else 0
        safe = root_rank + hm < 100
    return VerificationReport(ok=not errors, kind=cert.kind, player=P, root=root_key,
                              nodes_checked=len(nodes), edges_checked=edges,
                              oracle=oracle.name, seconds=time.perf_counter() - t0,
                              root_rank=root_rank, fide_50_move_safe=safe,
                              errors=errors, digest=cert.digest())


def _verify_strategy(cert: Certificate, oracle: RulesOracle, max_errors: int) -> VerificationReport:
    """Explore the strategy graph from the root (iterative DFS, white/grey/
    black colouring); reject on missing/illegal moves, stalemate, dead
    positions, or any cycle; height = longest path to mate in plies."""
    t0 = time.perf_counter()
    P = cert.player
    errors: List[str] = []
    strategy: Dict[str, str] = {}
    for k, v in cert.nodes.items():
        try:
            strategy[oracle.key(oracle.load(k))] = v.get("move")
        except Exception as e:  # noqa: BLE001
            errors.append(f"unparseable node {k!r}: {e}")
    GREY, BLACK = 1, 2
    color: Dict[str, int] = {}
    height: Dict[str, int] = {}
    edges = 0
    root = oracle.load(cert.root)
    root_key = oracle.key(root)

    def children(key, pos):
        """Return list of (key, pos) successors, or None after recording an error."""
        nonlocal edges
        if oracle.side_to_move(pos) == P:
            mv = strategy.get(key)
            legal = oracle.legal_moves(pos)
            if mv not in legal:
                errors.append(f"{key}: no legal strategy move ({mv!r})")
                return None
            c = oracle.play(pos, mv)
            edges += 1
            if oracle.is_checkmate(c):
                return []
            succ = [c]
        else:
            if oracle.is_checkmate(pos):
                return []
            legal = oracle.legal_moves(pos)
            if not legal:
                errors.append(f"{key}: opponent stalemated")
                return None
            succ = [oracle.play(pos, mv) for mv in legal]
            edges += len(legal)
        out = []
        for c in succ:
            if oracle.is_dead(c) or oracle.is_stalemate(c):
                errors.append(f"{key}: play reaches a drawn terminal")
                return None
            out.append((oracle.key(c), c))
        return out

    stack = []
    kids = children(root_key, root)
    if kids is not None:
        color[root_key] = GREY
        stack.append((root_key, kids, 0, 0))
    while stack and len(errors) < max_errors:
        key, kids, i, h = stack.pop()
        if i < len(kids):
            ck, cpos = kids[i]
            stack.append((key, kids, i + 1, h))
            st = color.get(ck)
            if st == GREY:
                errors.append(f"cycle through {ck}")
            elif st == BLACK:
                stack[-1] = (key, kids, i + 1, max(h, height[ck]))
            else:
                ckids = children(ck, cpos)
                if ckids is not None:
                    color[ck] = GREY
                    stack.append((ck, ckids, 0, 0))
        else:
            color[key] = BLACK
            height[key] = h + 1 if kids or oracle.side_to_move(oracle.load(key)) == P else 0
            if stack:
                pk, pk_kids, pi, ph = stack[-1]
                stack[-1] = (pk, pk_kids, pi, max(ph, height[key]))
    root_rank = height.get(root_key) if not errors else None
    hm = int(cert.root.split()[4]) if len(cert.root.split()) > 4 else 0
    return VerificationReport(ok=not errors and root_key in height, kind=cert.kind, player=P,
                              root=root_key, nodes_checked=len(color), edges_checked=edges,
                              oracle=oracle.name, seconds=time.perf_counter() - t0,
                              root_rank=root_rank,
                              fide_50_move_safe=(root_rank + hm < 100) if root_rank is not None else None,
                              errors=errors, digest=cert.digest())
