"""SAN and minimal PGN support (export of games, principal variations and
proof lines; import of SAN move lists)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from .board import (Board, KING, PAWN, PIECE_CHARS, FLAG_CASTLE, m_from, m_to,
                    m_promo, m_flag, sq_name)


def san(board: Board, m: int) -> str:
    frm, to = m_from(m), m_to(m)
    piece = abs(board.sq[frm])
    if m_flag(m) == FLAG_CASTLE:
        s = "O-O" if (to & 7) == 6 else "O-O-O"
    else:
        capture = board.is_capture(m)
        if piece == PAWN:
            s = (sq_name(frm)[0] + "x" if capture else "") + sq_name(to)
            if m_promo(m):
                s += "=" + PIECE_CHARS[m_promo(m)].upper()
        else:
            s = PIECE_CHARS[piece].upper()
            rivals = [o for o in board.legal_moves()
                      if o != m and m_to(o) == to and abs(board.sq[m_from(o)]) == piece]
            if rivals:
                same_file = any((m_from(o) & 7) == (frm & 7) for o in rivals)
                same_rank = any((m_from(o) >> 4) == (frm >> 4) for o in rivals)
                if not same_file:
                    s += sq_name(frm)[0]
                elif not same_rank:
                    s += sq_name(frm)[1]
                else:
                    s += sq_name(frm)
            s += ("x" if capture else "") + sq_name(to)
    board.push(m)
    if board.in_check():
        s += "#" if not board.legal_moves() else "+"
    board.pop()
    return s


def parse_san(board: Board, text: str) -> int:
    clean = re.sub(r"[+#!?]", "", text).replace("0", "O")
    for m in board.legal_moves():
        if re.sub(r"[+#]", "", san(board, m)) == clean:
            return m
    raise ValueError(f"cannot parse SAN {text!r} in {board.fen()}")


def line_to_san(board: Board, moves: List[int]) -> str:
    b = board.copy()
    out = []
    for m in moves:
        prefix = ""
        if b.side == 1:
            prefix = f"{b.fullmove}. "
        elif not out:
            prefix = f"{b.fullmove}... "
        out.append(prefix + san(b, m))
        b.push(m)
    return " ".join(out)


def to_pgn(moves: List[int], start_fen: Optional[str] = None,
           headers: Optional[Dict[str, str]] = None, result: str = "*") -> str:
    b = Board(start_fen) if start_fen else Board()
    hdr = {"Event": "QChess research", "Site": "?", "Date": "????.??.??",
           "Round": "-", "White": "?", "Black": "?", "Result": result}
    if start_fen:
        hdr["SetUp"], hdr["FEN"] = "1", start_fen
    hdr.update(headers or {})
    head = "\n".join(f'[{k} "{v}"]' for k, v in hdr.items())
    return f"{head}\n\n{line_to_san(b, moves)} {result}\n"


def parse_pgn_moves(pgn: str) -> List[str]:
    """Extract SAN tokens from PGN movetext (no variations/comments support)."""
    body = "\n".join(l for l in pgn.splitlines() if not l.startswith("["))
    body = re.sub(r"\{[^}]*\}", " ", body)
    toks = []
    for t in body.split():
        if re.fullmatch(r"\d+\.(\.\.)?", t) or t in ("1-0", "0-1", "1/2-1/2", "*"):
            continue
        t = re.sub(r"^\d+\.+", "", t)
        if t:
            toks.append(t)
    return toks
