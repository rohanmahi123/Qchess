"""Compact binary certificate format QPC1 (encoder side, untrusted).

Layout of the payload (all integers unsigned LEB128 varints unless noted):

    "QPC1"            magic (4 bytes)
    version           1 byte  (= 1)
    claim             1 byte  0 = WIN, 1 = NONLOSS, 2 = DRAW
    player            1 byte  0 = White, 1 = Black  (ignored for DRAW)
    len, root FEN     UTF-8
    section(s)        WIN/NONLOSS: one section; DRAW: two, each preceded by a
                      player byte (White's non-loss proof, then Black's)
    sha256            32 bytes over everything above

    section  := n_nodes, node*
    node     := 0x00 move_index ref           (proving player to move)
              | 0x01 n_legal ref*n_legal      (opponent to move; refs in
                                               sorted-UCI order of legal moves)
    ref      := 0                    the move ends the game (mate/stalemate/dead)
              | (id << 3 | t) + 1    node ``id`` seen through symmetry ``t``

The file is the zlib-compressed payload.  Positions, ranks, and moves of the
opponent are never stored: the verifier regenerates them from the root.
The checksum detects accidental corruption only; soundness never depends on
it (a forged checksum still has to pass every semantic check).
"""

from __future__ import annotations

import hashlib
import zlib
from typing import Iterable, List

from .dag import ProofDAG

MAGIC = b"QPC1"
VERSION = 1
CLAIMS = {"win": 0, "nonloss": 1, "draw": 2}


def varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative varint")
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _section(dag: ProofDAG) -> bytes:
    out = bytearray(varint(len(dag.nodes)))
    for n in dag.nodes:
        if n.player_to_move:
            out.append(0)
            out += varint(n.move_index)
            out += varint(n.refs[0])
        else:
            out.append(1)
            out += varint(len(n.refs))
            for r in n.refs:
                out += varint(r)
    return bytes(out)


def _header(claim: str, player: str, root_fen: str) -> bytes:
    fen = root_fen.encode()
    return (MAGIC + bytes([VERSION, CLAIMS[claim], 0 if player == "w" else 1])
            + varint(len(fen)) + fen)


def payload(claim: str, player: str, root_fen: str, dags: Iterable[ProofDAG]) -> bytes:
    body = bytearray(_header(claim, player, root_fen))
    dags = list(dags)
    if claim == "draw":
        if [d.player for d in dags] != ["w", "b"] or any(d.kind != "nonloss" for d in dags):
            raise ValueError("draw = White non-loss + Black non-loss")
        for d in dags:
            body.append(0 if d.player == "w" else 1)
            body += _section(d)
    else:
        (d,) = dags
        body += _section(d)
    return bytes(body) + hashlib.sha256(bytes(body)).digest()


def encode(claim: str, dags: List[ProofDAG]) -> bytes:
    d0 = dags[0]
    return zlib.compress(payload(claim, d0.player, d0.root_fen, dags), 9)


def encode_win(dag: ProofDAG) -> bytes:
    return encode("win", [dag])


def encode_draw(white: ProofDAG, black: ProofDAG) -> bytes:
    return encode("draw", [white, black])


# ------------------------------------------------- untrusted editing helpers
# Used by tests and the tamper benchmark to build *adversarial* certificates
# (structurally edited, with a recomputed checksum).  Not used by the verifier.

def _read_varint(buf: bytes, i: int):
    shift = n = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def decode_payload(payload: bytes) -> dict:
    body = payload[:-32]
    claim, player = body[5], body[6]
    ln, i = _read_varint(body, 7)
    fen = body[i:i + ln].decode()
    i += ln
    sections = []
    for _ in range(2 if claim == 2 else 1):
        sp = None
        if claim == 2:
            sp, i = body[i], i + 1
        n, i = _read_varint(body, i)
        nodes = []
        for _ in range(n):
            tag, i = body[i], i + 1
            if tag == 0:
                idx, i = _read_varint(body, i)
                ref, i = _read_varint(body, i)
                nodes.append([0, idx, [ref]])
            else:
                cnt, i = _read_varint(body, i)
                refs = []
                for _ in range(cnt):
                    r, i = _read_varint(body, i)
                    refs.append(r)
                nodes.append([1, cnt, refs])
        sections.append({"player": sp, "nodes": nodes})
    return {"claim": claim, "player": player, "fen": fen, "sections": sections}


def encode_payload(d: dict, compress: bool = True) -> bytes:
    fen = d["fen"].encode()
    body = bytearray(MAGIC + bytes([VERSION, d["claim"], d["player"]]) + varint(len(fen)) + fen)
    for sec in d["sections"]:
        if d["claim"] == 2:
            body.append(sec["player"])
        body += varint(len(sec["nodes"]))
        for tag, x, refs in sec["nodes"]:
            body.append(tag)
            body += varint(x)
            for r in refs:
                body += varint(r)
    out = bytes(body) + hashlib.sha256(bytes(body)).digest()
    return zlib.compress(out, 9) if compress else out
