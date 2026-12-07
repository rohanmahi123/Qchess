"""Local browser GUI: play against QChess on a clickable board.

    python -m qchess gui [--port 8765] [--no-browser]

Runs only on 127.0.0.1 (your machine); nothing is sent anywhere.
"""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

from ..core.board import Board, WHITE, STARTING_FEN, move_uci
from ..core.notation import san, to_pgn
from .player import choose_move, game_status

PAGE = Path(__file__).with_name("board.html")


class Game:
    def __init__(self):
        self.lock = threading.Lock()
        self.new("white", STARTING_FEN, 3.0)

    def new(self, color: str, fen: str, think: float) -> None:
        board = Board(fen)  # raises ValueError on a malformed FEN
        if board.is_attacked(board.kings[-board.side], board.side):
            raise ValueError("illegal position: the side not to move is in check")
        self.start_fen = fen
        self.board = board
        self.human = WHITE if color == "white" else -WHITE
        self.think = think
        self.moves: List[int] = []
        self.sans: List[str] = []
        self.info: Optional[dict] = None
        self.message = ""

    def push(self, m: int) -> None:
        self.sans.append(san(self.board, m))
        self.board.push(m)
        self.moves.append(m)

    def state(self) -> dict:
        b = self.board
        status = game_status(b)
        last = move_uci(self.moves[-1]) if self.moves else None
        return {"fen": b.fen(), "turn": "w" if b.side == WHITE else "b",
                "human": "w" if self.human == WHITE else "b",
                "legal": [] if status else [move_uci(m) for m in b.legal_moves()],
                "in_check": b.in_check(), "status": status, "last": last,
                "history": self.sans, "info": self.info, "message": self.message,
                "think": self.think,
                "pgn": to_pgn(self.moves, None if self.start_fen == STARTING_FEN else self.start_fen,
                              result=status.split()[0] if status else "*")}


GAME = Game()
ANALYSIS: dict = {}   # last analysis: {"a": Analysis}


def _node_view(sec_i: int, node_id: int) -> dict:
    a = ANALYSIS["a"]
    sec = a.report.sections[sec_i]
    tree = sec.tree
    v = tree[node_id]
    edges = []
    for e in v.edges:
        item = {"uci": e.uci, "san": e.san, "target": e.target, "terminal": e.terminal,
                "mirror": e.transform != 0}
        if e.target is not None:
            t = tree[e.target]
            item.update(height=t.height, target_fen=t.fen, target_player=t.player_to_move,
                        target_moves=len(t.edges), target_legal=t.n_legal)
        edges.append(item)
    return {"section": sec_i, "id": node_id, "fen": v.fen, "player_to_move": v.player_to_move,
            "proving_player": sec.player, "kind": sec.kind, "n_legal": v.n_legal,
            "covered": len(v.edges), "height": v.height, "edges": edges}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            with GAME.lock:
                self._json(GAME.state())
        elif self.path.startswith("/api/proof/node"):
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            if "a" not in ANALYSIS or ANALYSIS["a"].report is None:
                return self._json({"error": "no proof"}, 404)
            try:
                self._json(_node_view(int(q.get("s", ["0"])[0]), int(q.get("id", ["0"])[0])))
            except (IndexError, ValueError) as e:
                self._json({"error": str(e)}, 400)
        elif self.path == "/api/proof/download":
            a = ANALYSIS.get("a")
            if not a or not a.certificate:
                return self._send(404, b"no certificate", "text/plain")
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", 'attachment; filename="proof.qpc"')
            self.send_header("Content-Length", str(len(a.certificate)))
            self.end_headers()
            self.wfile.write(a.certificate)
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        with GAME.lock:
            g = GAME
            g.message = ""
            try:
                if self.path == "/api/new":
                    g.new(data.get("color", "white"), data.get("fen") or STARTING_FEN,
                          float(data.get("think", g.think)))
                elif self.path == "/api/move":
                    if g.board.side != g.human or game_status(g.board):
                        return self._json({"error": "not your turn"}, 409)
                    g.push(g.board.parse_uci(data["uci"]))
                    g.info = None
                elif self.path == "/api/engine":
                    if g.board.side != g.human and not game_status(g.board):
                        em = choose_move(g.board, g.think)
                        g.info = {"san": em.san, "source": em.source, "detail": em.detail,
                                  "seconds": round(em.seconds, 2), "pv": em.pv}
                        g.push(em.move)
                elif self.path == "/api/undo":
                    for _ in range(2 if g.board.side == g.human else 1):
                        if g.moves:
                            g.board.pop()
                            g.moves.pop()
                            g.sans.pop()
                    g.info = None
                elif self.path == "/api/hint":
                    em = choose_move(g.board, g.think)
                    g.message = f"Hint: {em.san} ({em.source}: {em.detail})"
                elif self.path == "/api/prove":
                    from ..solve.certificate import verify
                    from ..solve.prover import dfpn_prove_mate
                    k = int(data.get("n", 3))
                    r = dfpn_prove_mate(g.board, k, node_limit=150_000)
                    side = "White" if g.board.side == WHITE else "Black"
                    if r.proven:
                        rep = verify(r.certificate)
                        g.message = (f"PROVEN: {side} mates in at most {k}. Certificate of "
                                     f"{rep.nodes_checked} positions verified independently by "
                                     f"{rep.oracle} ({'VALID' if rep.ok else 'INVALID'}).")
                    elif r.disproven:
                        g.message = f"Disproved: {side} has NO forced mate in {k} (every defence checked)."
                    else:
                        g.message = f"Undecided: no proof or disproof of mate in {k} within the node budget."
                elif self.path == "/api/analyze":
                    from ..pcc.solver import analyze
                    board = Board(data["fen"]) if data.get("fen") else g.board
                    if board.is_attacked(board.kings[-board.side], board.side):
                        raise ValueError("illegal position: the side not to move is in check")
                    a = analyze(board, data.get("budget", "normal"))
                    ANALYSIS["a"] = a
                    out = a.to_dict()
                    out["sections"] = ([{"player": s.player, "kind": s.kind, "nodes": s.nodes,
                                         "edges": s.edges, "root_height": s.root_height}
                                        for s in a.report.sections] if a.report and a.report.ok else [])
                    return self._json(out)
                elif self.path == "/api/think":
                    g.think = float(data.get("think", g.think))
                else:
                    return self._json({"error": "unknown endpoint"}, 404)
            except (ValueError, KeyError) as e:
                return self._json({"error": str(e)}, 400)
            self._json(g.state())


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="qchess gui")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"QChess GUI running at {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
