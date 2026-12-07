"""Play against QChess in the terminal.

    python -m qchess play [--color white|black] [--time 3] [--fen FEN]

Enter moves in SAN (e4, Nf3, O-O, exd5, e8=Q) or UCI (e2e4, e7e8q).
Commands: help, board, moves, undo, hint, fen, pgn, prove N, resign, quit.
"""

from __future__ import annotations

import sys
from typing import List

from ..core.board import Board, WHITE, STARTING_FEN, move_uci
from ..core.notation import parse_san, san, to_pgn
from .player import choose_move, game_status

GLYPH = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
         "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}


def render(board: Board, flip: bool, last: str = "", unicode: bool = True) -> str:
    rows = str(board).splitlines()  # rank 8 first, 'K' / 'k' / '.'
    lines = []
    ranks = range(8) if not flip else range(7, -1, -1)
    for r in ranks:
        cells = rows[r].split()
        if flip:
            cells = cells[::-1]
        txt = " ".join((GLYPH.get(c, "·") if unicode else c) for c in cells)
        lines.append(f" {8 - r} │ {txt}")
    files = "a b c d e f g h" if not flip else "h g f e d c b a"
    lines.append("   └" + "─" * 16)
    lines.append(f"     {files}")
    if last:
        lines.append(f"   last move: {last}")
    return "\n".join(lines)


def parse_move(board: Board, text: str) -> int:
    text = text.strip()
    try:
        return board.parse_uci(text.lower())
    except ValueError:
        return parse_san(board, text)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="qchess play")
    ap.add_argument("--color", choices=["white", "black"], default="white")
    ap.add_argument("--time", type=float, default=3.0, help="engine thinking seconds per move")
    ap.add_argument("--fen", default=STARTING_FEN)
    ap.add_argument("--ascii", action="store_true", help="letters instead of chess glyphs")
    a = ap.parse_args(argv)

    board = Board(a.fen)
    if board.is_attacked(board.kings[-board.side], board.side):
        print("illegal position: the side not to move is in check")
        return 2
    human = WHITE if a.color == "white" else -WHITE
    flip = human != WHITE
    history: List[int] = []
    last = ""
    print(__doc__)
    while True:
        print()
        print(render(board, flip, last, not a.ascii))
        status = game_status(board)
        if status:
            print(f"\nGame over: {status}")
            print(to_pgn(history, a.fen if a.fen != STARTING_FEN else None,
                         result=status.split()[0]))
            return 0
        if board.side != human:
            print("\nQChess is thinking...")
            em = choose_move(board, a.time)
            last = f"{em.san}  [{em.source}: {em.detail}; {em.seconds:.1f}s]"
            if em.pv:
                last += f"\n   expected line: {' '.join(em.pv)}"
            board.push(em.move)
            history.append(em.move)
            continue
        try:
            text = input("\nyour move> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        cmd, *rest = text.split()
        cmd_l = cmd.lower()
        if cmd_l in ("quit", "exit", "resign"):
            print("Bye." if cmd_l != "resign" else "You resigned.")
            return 0
        if cmd_l == "help":
            print(__doc__)
        elif cmd_l == "board":
            continue
        elif cmd_l == "moves":
            print(" ".join(sorted(san(board, m) for m in board.legal_moves())))
        elif cmd_l == "fen":
            print(board.fen())
        elif cmd_l == "pgn":
            print(to_pgn(history, a.fen if a.fen != STARTING_FEN else None))
        elif cmd_l == "undo":
            # take back the engine's reply and your move
            for _ in range(2):
                if history:
                    board.pop()
                    history.pop()
            last = ""
        elif cmd_l == "hint":
            em = choose_move(board, a.time)
            print(f"hint: {em.san}  [{em.source}: {em.detail}]")
        elif cmd_l == "prove":
            from ..solve.prover import dfpn_prove_mate
            from ..solve.certificate import verify
            n = int(rest[0]) if rest else 3
            r = dfpn_prove_mate(board, n, node_limit=200_000)
            if r.proven:
                print("PROVEN: " + verify(r.certificate).summary())
            elif r.disproven:
                print(f"No forced mate in {n} for the side to move (exhaustively disproved).")
            else:
                print("Undecided within the node budget.")
        else:
            try:
                m = parse_move(board, text)
            except ValueError:
                print(f"Not a legal move: {text!r}. Type 'moves' to list legal moves.")
                continue
            last = san(board, m)
            board.push(m)
            history.append(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
