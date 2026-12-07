"""UCI protocol adapter: lets any chess GUI (Cute Chess, Arena, Banksia,
En Croissant, ...) use QChess as an engine.

GUI engine command:   /path/to/QChess/.venv/bin/python -m qchess uci
(or the wrapper script  /path/to/QChess/qchess-uci  created by `qchess uci --install`)
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

from ..core.board import Board, STARTING_FEN
from .player import choose_move


def _time_budget(tokens, white_to_move: bool) -> float:
    def val(key):
        return int(tokens[tokens.index(key) + 1]) if key in tokens else None
    if "movetime" in tokens:
        return max(0.05, val("movetime") / 1000 * 0.95)
    left = val("wtime" if white_to_move else "btime")
    inc = val("winc" if white_to_move else "binc") or 0
    if left is not None:
        # spend ~1/30 of the remaining time plus most of the increment (ms -> s)
        return max(0.05, min(left / 30 + inc * 0.8, left * 0.5) / 1000)
    return 3.0


def install_wrapper() -> Path:
    root = Path(__file__).resolve().parents[2]
    path = root / "qchess-uci"
    path.write_text(f"#!/bin/sh\nexec \"{sys.executable}\" -m qchess uci \"$@\"\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def loop(inp=sys.stdin, out=sys.stdout) -> None:
    board = Board()

    def send(s):
        out.write(s + "\n")
        out.flush()

    use_tb = True
    for line in inp:
        tokens = line.strip().split()
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "uci":
            send("id name QChess 0.4")
            send("id author QChess research prototype")
            send("option name UseTablebases type check default true")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "setoption" and "UseTablebases" in tokens:
            use_tb = tokens[-1].lower() == "true"
        elif cmd == "ucinewgame":
            board = Board()
        elif cmd == "position":
            if tokens[1] == "startpos":
                board = Board(STARTING_FEN)
                rest = tokens[2:]
            else:
                end = tokens.index("moves") if "moves" in tokens else len(tokens)
                board = Board(" ".join(tokens[2:end]))
                rest = tokens[end:]
            if rest and rest[0] == "moves":
                for mv in rest[1:]:
                    board.push(board.parse_uci(mv))
        elif cmd == "go":
            if not board.legal_moves():
                send("bestmove 0000")
                continue
            if "depth" in tokens:
                budget = 30.0
            else:
                budget = _time_budget(tokens, board.side == 1)
            try:
                em = choose_move(board, budget, use_tablebase=use_tb)
            except ValueError as e:
                send(f"info string error: {e}")
                send("bestmove 0000")
                continue
            send(f"info string source={em.source} {em.detail}")
            send(f"bestmove {em.uci}")
        elif cmd == "quit":
            return


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--install" in argv:
        p = install_wrapper()
        print(f"wrote {p}\nUse this path as the engine command in your chess GUI.")
        return 0
    loop()
    return 0
