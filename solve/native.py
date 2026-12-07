"""Python bindings for the native retrograde generator (qchess/native/tbgen.c).

The C program writes one int16 value per index.  This module mirrors its
indexing exactly (``canonical_index``) so tables can be probed from Python,
and exposes ``NativeRegistry`` with the same interface as
``TablebaseRegistry`` (``get``, ``probe``, ``best_moves``), so certificate
extraction (``qchess.solve.prover``) works unchanged on native tables.

The native generator is NOT trusted: tables are cross-checked against the
pure-Python reference generator, against proof search, against published
maxima and (optionally) against Syzygy WDL tables; and every claim derived
from them is exported as a certificate checked by the independent verifier.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.board import Board, WHITE, board_from_pieces
from .tablebase import DRAW, V_SCALE, material_name, negate_step, parse_material, plies

INVALID = -32768
SRC = Path(__file__).resolve().parent.parent / "native" / "tbgen.c"
DEFAULT_DIR = Path(os.environ.get("QCHESS_TB_DIR", Path(__file__).resolve().parents[2] / "tables"))

_TRI = [0, 1, 2, 3, 9, 10, 11, 18, 19, 27]
_REG_PL = {s: i for i, s in enumerate(_TRI)}
_LIST_P = [s for s in range(64) if (s & 7) < 4]
_REG_P = {s: i for i, s in enumerate(_LIST_P)}


def _transforms() -> List[List[int]]:
    out = []
    for f_ in (lambda f, r: r * 8 + f, lambda f, r: r * 8 + (7 - f),
               lambda f, r: (7 - r) * 8 + f, lambda f, r: (7 - r) * 8 + (7 - f),
               lambda f, r: f * 8 + r, lambda f, r: f * 8 + (7 - r),
               lambda f, r: (7 - f) * 8 + r, lambda f, r: (7 - f) * 8 + (7 - r)):
        out.append([f_(s & 7, s >> 3) for s in range(64)])
    return out


_T = _transforms()


def compile_tbgen(build_dir: Optional[Path] = None) -> Path:
    build_dir = Path(build_dir or Path(__file__).resolve().parents[2] / "build")
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "tbgen"
    if not exe.exists() or exe.stat().st_mtime < SRC.stat().st_mtime:
        cc = os.environ.get("CC", "cc")
        subprocess.run([cc, "-O3", "-std=c11", "-Wall", "-o", str(exe), str(SRC)], check=True)
    return exe


class NativeTable:
    def __init__(self, directory: Path, name: str):
        meta = json.loads((directory / f"{name}.json").read_text())
        self.meta = meta
        self.name = meta["material"]
        self.codes = tuple(meta["codes"])
        self.n = meta["n"]
        self.pawns = meta["pawns"]
        self.values = np.fromfile(directory / f"{name}.tbv", dtype="<i2")
        assert len(self.values) == meta["index_size"], "table size mismatch"
        self.stats = meta

    def canonical_index(self, squares: Sequence[int], black_to_move: bool) -> int:
        reg = _REG_P if self.pawns else _REG_PL
        best = None
        codes = self.codes
        for T in (_T[:2] if self.pawns else _T):
            s2 = [T[s] for s in squares]
            rk = reg.get(s2[0])
            if rk is None:
                continue
            # sort squares inside runs of identical codes
            i = 1
            while i < self.n:
                j = i
                while j < self.n and codes[j] == codes[i - 1]:
                    j += 1
                if j > i:
                    s2[i - 1:j] = sorted(s2[i - 1:j])
                i = j + 1 if j > i else i + 1
            idx = rk
            for s in s2[1:]:
                idx = idx * 64 + s
            idx = idx * 2 + (1 if black_to_move else 0)
            if best is None or idx < best:
                best = idx
        return best

    def squares_of(self, board: Board) -> List[int]:
        pl = sorted(board.piece_list(), key=lambda x: (-x[0], x[1]))
        if tuple(p for p, _ in pl) != self.codes:
            raise KeyError(f"board material does not match {self.name}")
        return [s for _, s in pl]

    def probe(self, board: Board) -> int:
        v = int(self.values[self.canonical_index(self.squares_of(board), board.side != WHITE)])
        if v == INVALID:
            raise KeyError(f"position not valid in {self.name}: {board.fen()}")
        return v

    def decode(self, idx: int) -> Board:
        side = -WHITE if idx & 1 else WHITE
        idx >>= 1
        sq = [0] * self.n
        for i in range(self.n - 1, 0, -1):
            sq[i] = idx & 63
            idx >>= 6
        sq[0] = (_LIST_P if self.pawns else _TRI)[idx]
        return board_from_pieces(list(zip(self.codes, sq)), side)

    def valid_indices(self) -> np.ndarray:
        return np.nonzero(self.values != INVALID)[0]

    def longest_win(self) -> Tuple[Board, int]:
        v = self.values.astype(np.int32)
        wins = np.where((v > 0) & (v != INVALID), V_SCALE - v, -1)
        i = int(np.argmax(wins))
        return self.decode(i), int(self.values[i])


class NativeRegistry:
    """Drop-in replacement for TablebaseRegistry backed by tbgen."""

    def __init__(self, directory: Optional[Path] = None, verbose: bool = False):
        self.dir = Path(directory or DEFAULT_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tables: Dict[str, NativeTable] = {}
        self.verbose = verbose

    def get(self, material) -> NativeTable:
        name = material if isinstance(material, str) else material_name(material)
        name = material_name(parse_material(name))  # normalise
        t = self.tables.get(name)
        if t is None:
            if not (self.dir / f"{name}.tbv").exists():
                exe = compile_tbgen()
                subprocess.run([str(exe), name, str(self.dir)], check=True,
                               stderr=None if self.verbose else subprocess.DEVNULL)
            t = self.tables[name] = NativeTable(self.dir, name)
        return t

    def probe(self, board: Board) -> int:
        if board.castling or board.ep != -1:
            raise ValueError("tablebases cover positions without castling rights or e.p.")
        codes = tuple(sorted((p for p, _ in board.piece_list()), reverse=True))
        return self.get(codes).probe(board)

    def best_moves(self, board: Board) -> List[Tuple[int, int]]:
        out = []
        for m in board.legal_moves():
            board.push(m)
            v = negate_step(self.probe(board))
            board.pop()
            out.append((m, v))
        out.sort(key=lambda x: -x[1])
        return out


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="build native tables")
    ap.add_argument("materials", nargs="+")
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    a = ap.parse_args(argv)
    reg = NativeRegistry(Path(a.dir), verbose=True)
    for m in a.materials:
        t = reg.get(m)
        print(json.dumps({k: t.meta[k] for k in ("material", "positions", "wins", "losses",
                                                  "draws", "max_dtm_plies", "t_init", "t_propagate")}))


if __name__ == "__main__":
    main()
