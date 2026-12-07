"""Minimal UCI client for comparing against Stockfish (or any UCI engine)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Optional


def find_stockfish() -> Optional[str]:
    return os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish")


@dataclass
class UciResult:
    bestmove: str
    depth: int
    nodes: int
    nps: int
    score_cp: Optional[int]
    score_mate: Optional[int]
    seconds: float


class UciEngine:
    def __init__(self, path: str, threads: int = 1, hash_mb: int = 64):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        self._send("uci")
        self.name = "unknown"
        for line in self._until("uciok"):
            if line.startswith("id name"):
                self.name = line[8:].strip()
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("isready")
        list(self._until("readyok"))

    def _send(self, cmd: str) -> None:
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def _until(self, token: str):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine terminated")
            line = line.strip()
            yield line
            if line.startswith(token):
                return

    def go(self, fen: str, depth: Optional[int] = None, mate: Optional[int] = None,
           movetime_ms: Optional[int] = None) -> UciResult:
        self._send("ucinewgame")
        self._send(f"position fen {fen}")
        cmd = "go"
        if depth:
            cmd += f" depth {depth}"
        if mate:
            cmd += f" mate {mate}"
        if movetime_ms:
            cmd += f" movetime {movetime_ms}"
        t0 = time.perf_counter()
        self._send(cmd)
        last = {}
        best = ""
        for line in self._until("bestmove"):
            if line.startswith("info") and " pv " in line:
                toks = line.split()
                for key in ("depth", "nodes", "nps"):
                    if key in toks:
                        last[key] = int(toks[toks.index(key) + 1])
                if "score" in toks:
                    i = toks.index("score")
                    last["kind"], last["val"] = toks[i + 1], int(toks[i + 2])
            if line.startswith("bestmove"):
                best = line.split()[1]
        return UciResult(best, last.get("depth", 0), last.get("nodes", 0), last.get("nps", 0),
                         last["val"] if last.get("kind") == "cp" else None,
                         last["val"] if last.get("kind") == "mate" else None,
                         time.perf_counter() - t0)

    def close(self) -> None:
        try:
            self._send("quit")
            self.p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.p.kill()
