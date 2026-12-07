"""Benchmarks for proof-carrying chess 2.0.

    python -m qchess.bench.pcc_bench [--quick] [--out results]

Writes results/pcc_benchmarks.json and results/pcc_benchmarks.md.  Every
position set is generated from fixed seeds or listed literally, so the
numbers can be reproduced on another machine (absolute times will differ).

Units are stated per column.  "positions expanded" = Board.legal_moves
calls, "moves tried" = Board.push calls; both are counted identically for
every algorithm by the same instrumentation (qchess.pcc.search.counting).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import random
import sys
import time
import zlib
from typing import Dict, List

import numpy as np

from ..core.board import Board, WHITE, move_uci
from ..solve.certificate import Certificate, verify as verify_v1
from ..solve.native import NativeRegistry
from ..solve.tablebase import plies
from ..pcc import codec, dag as D, retro, verifier as V
from ..pcc.search import ALGORITHMS, dfpn, run_measured
from ..pcc.solver import tb_nonloss_moves, tb_win_moves
from ..quantum.resources import Assumptions

MATE_SET = [
    ("scholar_m1", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", 1),
    ("backrank_m1", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1),
    ("middlegame_m2", "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", 2),
]


# ------------------------------------------------------------ position sets
def tb_positions(reg: NativeRegistry, material: str, targets: List[int], seed: int,
                 white_to_move: bool = True) -> List[tuple]:
    t = reg.get(material)
    v = t.values.astype(np.int32)
    rng = random.Random(seed)
    out = []
    parity = 0 if white_to_move else 1
    for target in targets:
        idx = np.nonzero((v == 10000 - target) & ((np.arange(len(v)) & 1) == parity))[0]
        if len(idx) == 0:
            continue
        b = t.decode(int(rng.choice(list(idx))))
        out.append((f"{material}_dtm{target}", b.fen(), (target + 1) // 2))
    return out


def random_game_mates(n: int, seed: int, max_moves: int = 3) -> List[tuple]:
    """Positions from seeded random games in which df-pn proves a short mate."""
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < 1500:
        tries += 1
        b = Board()
        for ply in range(rng.randrange(16, 70)):
            ms = b.legal_moves()
            if not ms:
                break
            caps = [m for m in ms if b.is_capture(m) or b.gives_check(m)]
            b.push(rng.choice(caps if caps and rng.random() < 0.5 else ms))
        if not b.legal_moves():
            continue
        for k in range(1, max_moves + 1):
            if dfpn(b, 2 * k - 1, node_limit=2_000).proven:
                if k >= 2:  # keep positions whose shortest forced mate is 2..max_moves
                    out.append((f"random_s{seed}_{len(out)}_m{k}", b.fen(), k))
                break
    return out


# ------------------------------------------------------------------ section A
def bench_algorithms(positions, node_limit: int) -> List[Dict]:
    rows = []
    for name, fen, n in positions:
        b = Board(fen)
        k = 2 * n - 1
        for algo, fn in ALGORITHMS.items():
            r = run_measured(lambda: fn(b, k, node_limit), False)
            mem = run_measured(lambda: fn(b, k, node_limit), True).peak_kib
            row = {"position": name, "claim": f"mate in <= {n}", "algorithm": algo,
                   "proven": r.proven, "seconds": round(r.seconds, 4),
                   "positions_expanded": r.movegens, "moves_tried": r.pushes,
                   "stored_nodes": r.stored_nodes, "peak_memory_kib": round(mem, 1),
                   "certificate": "none (heuristic)" if algo == "alpha-beta" else None}
            if r.policy:
                g = D.build(b, "w" if b.side == WHITE else "b", "win", r.policy_fn(), True, rank=r.rank_fn())
                data = codec.encode_win(g)
                rep = V.verify_bytes(data)
                row.update(certificate_nodes=len(g.nodes), certificate_bytes=len(data),
                           verified=rep.ok, verified_plies=rep.sections[0].root_height if rep.ok else None,
                           verify_seconds=round(rep.seconds, 4))
            rows.append(row)
            print(f"   {name:22s} {algo:10s} proven={r.proven} {r.seconds:7.3f}s "
                  f"exp={r.movegens}", flush=True)
    return rows


# ------------------------------------------------------------------ section B
def v1_json(g: D.ProofDAG) -> str:
    """The same proof in the Phase-1 JSON format (EPD keys, ranks, defenders)."""
    h = g.heights()
    nodes = {}
    for i, n in enumerate(g.nodes):
        epd = " ".join(n.fen.split()[:4])
        nodes[epd] = {"rank": h[i], "move": n.moves[0] if n.player_to_move else None}
    cert = Certificate("win", g.player, g.root_fen, nodes, {})
    return cert.to_json()


def compression_row(name: str, b: Board, winner: str, policy, rank) -> Dict:
    g0 = D.build(b, winner, "win", policy, use_symmetry=False, rank=rank)
    g1 = D.build(b, winner, "win", policy, use_symmetry=True, rank=rank)
    j = v1_json(g0)
    pay0 = codec.payload("win", winner, g0.root_fen, [g0])
    data1 = codec.encode_win(g1)
    t = time.perf_counter()
    rep1 = verify_v1(Certificate.from_json(j))
    v1_secs = time.perf_counter() - t
    rep2 = V.verify_bytes(data1)
    tree = g0.tree_size()
    return {"position": name, "unfolded_tree_nodes": tree, "dag_nodes": len(g0.nodes),
            "dag_nodes_symmetry": len(g1.nodes), "prover_nodes": g0.player_nodes(),
            "v1_json_bytes": len(j), "v1_json_gzip_bytes": len(gzip.compress(j.encode())),
            "qpc_payload_bytes_nosym": len(pay0), "qpc_bytes": len(data1),
            "ratio_tree_to_dag": round(tree / len(g1.nodes), 2) if tree else None,
            "ratio_v1json_to_qpc": round(len(j) / len(data1), 1),
            "bytes_per_node": round(len(data1) / len(g1.nodes), 2),
            "verify_v1_seconds": round(v1_secs, 4), "verify_v1_ok": rep1.ok,
            "verify_qpc_seconds": round(rep2.seconds, 4), "verify_qpc_ok": rep2.ok,
            "plies_v1": rep1.root_rank, "plies_qpc": rep2.sections[0].root_height}


def bench_compression(reg, mate_positions, tb_wins) -> List[Dict]:
    rows = []
    for name, fen, n in mate_positions:
        b = Board(fen)
        r = dfpn(b, 2 * n - 1)
        if r.proven:
            rows.append(compression_row(name + " (df-pn)", b, "w" if b.side == WHITE else "b",
                                        r.policy_fn(), r.rank_fn()))
    for name, fen, _ in tb_wins:
        b = Board(fen)
        rows.append(compression_row(name + " (tablebase)", b, "w" if b.side == WHITE else "b",
                                    tb_win_moves(reg), lambda x: plies(reg.probe(x))))
        print(f"   compression {name}: {rows[-1]['dag_nodes']} -> {rows[-1]['dag_nodes_symmetry']} nodes",
              flush=True)
    return rows


# ------------------------------------------------------------------ section C
def bench_wdl_validation(reg, quick: bool) -> List[Dict]:
    """Two independent exact solvers on the same positions: the C generator
    (un-move retrograde over symmetry classes) and local forward-graph
    retrograde in Python (qchess.pcc.retro)."""
    rows = []
    roots = [("KQvK", "8/8/8/8/8/2k5/8/K6Q w - - 0 1"), ("KRvK", "8/8/8/4k3/8/8/8/R3K3 w - - 0 1")]
    if not quick:
        roots.append(("KPvK", "8/8/4k3/8/8/8/4P3/4K3 w - - 0 1"))
    for name, fen in roots:
        b = Board(fen)
        sol = retro.solve(b, cap=3_000_000)
        rng = random.Random(7)
        agree = disagree = 0
        by_class = {"win": 0, "loss": 0, "draw": 0}
        # every reachable position would take long to re-probe; walk randomly
        for _ in range(3000 if not quick else 800):
            bb = b.copy()
            for _ in range(rng.randrange(0, 40)):
                ms = bb.legal_moves()
                if not ms or D.is_dead(bb):
                    break
                bb.push(rng.choice(ms))
            if not bb.legal_moves() or D.is_dead(bb):
                continue
            v, d = sol.probe(bb)
            try:
                tv = reg.probe(bb)
            except Exception:  # noqa: BLE001
                continue
            ok = (v > 0) == (tv > 0) and (v < 0) == (tv < 0) and (v == 0 or d == plies(tv))
            agree += ok
            disagree += not ok
            by_class["win" if v > 0 else "loss" if v < 0 else "draw"] += 1
        rows.append({"root_material": name, "reachable_positions": sol.positions,
                     "local_retro_seconds": round(sol.seconds, 1), "sampled_positions": agree + disagree,
                     "wdl_and_dtm_agree": agree, "disagree": disagree, "classes": by_class})
        print(f"   WDL {name}: {agree}/{agree + disagree} agree", flush=True)
    syz = os.environ.get("QCHESS_SYZYGY")
    rows.append({"syzygy": "compared" if syz else
                 "not run: no Syzygy tables installed (set QCHESS_SYZYGY; see qchess.solve.syzygy_check)"})
    return rows


def bench_certified_wdl(reg, quick: bool) -> List[Dict]:
    """Certificates for sampled WIN / LOSS / DRAW positions; verified rate."""
    rows = []
    rng = random.Random(11)
    specs = [("KQvK", 30), ("KRvK", 20), ("KPvK", 20)] if not quick else [("KQvK", 10), ("KPvK", 8)]
    for mat, count in specs:
        t = reg.get(mat)
        vals = t.values.astype(np.int32)
        valid = np.nonzero(vals != -32768)[0]
        stats = {"WIN": [0, 0], "LOSS": [0, 0], "DRAW": [0, 0]}
        nodes, secs = [], []
        for _ in range(count):
            b = t.decode(int(rng.choice(list(valid))))
            if not b.legal_moves() or D.is_dead(b):
                continue
            v = reg.probe(b)
            stm = "w" if b.side == WHITE else "b"
            opp = "b" if stm == "w" else "w"
            try:
                if v != 0:
                    g = D.build(b, stm if v > 0 else opp, "win", tb_win_moves(reg), True,
                                rank=lambda x: plies(reg.probe(x)), max_nodes=60_000)
                    data, cls = codec.encode_win(g), ("WIN" if v > 0 else "LOSS")
                    n_ = len(g.nodes)
                else:
                    gs = [D.build(b, p, "nonloss", tb_nonloss_moves(reg), True, max_nodes=60_000) for p in "wb"]
                    data, cls = codec.encode_draw(*gs), "DRAW"
                    n_ = sum(len(x.nodes) for x in gs)
            except RuntimeError:
                continue
            rep = V.verify_bytes(data)
            stats[cls][0] += 1
            stats[cls][1] += rep.ok and rep.result == cls
            nodes.append(n_)
            secs.append(rep.seconds)
        rows.append({"material": mat, "certified": {k: f"{v[1]}/{v[0]}" for k, v in stats.items()},
                     "median_nodes": int(np.median(nodes)) if nodes else None,
                     "max_nodes": max(nodes) if nodes else None,
                     "median_verify_seconds": round(float(np.median(secs)), 4) if secs else None})
        print(f"   certified {mat}: {rows[-1]['certified']}", flush=True)
    return rows


# ------------------------------------------------------------------ section D
def bench_tampering(reg, quick: bool) -> List[Dict]:
    rng = random.Random(5)
    certs = []
    b = Board("8/8/8/8/8/2k5/8/K6Q b - - 0 1")
    r = dfpn(b, 16, root_or=False)
    certs.append(("KQvK loss (win cert)", codec.encode_win(D.build(b, "w", "win", r.policy_fn(), True,
                                                                     rank=r.rank_fn()))))
    bd = Board("8/8/4k3/8/8/8/4P3/4K3 w - - 0 1")
    certs.append(("KPvK draw", codec.encode_draw(*[D.build(bd, p, "nonloss", tb_nonloss_moves(reg), True)
                                                   for p in "wb"])))
    rows = []
    trials = 150 if quick else 500
    for name, data in certs:
        raw = zlib.decompress(data)
        # 1. random bit flips in the payload (integrity layer)
        rej = 0
        for _ in range(trials):
            x = bytearray(raw)
            x[rng.randrange(len(x))] ^= 1 << rng.randrange(8)
            rej += not V.verify_bytes(zlib.compress(bytes(x))).ok
        # 2. adversarial structural edits with a recomputed checksum (semantic layer)
        kinds = {"change_move": [0, 0], "drop_branch": [0, 0], "redirect_ref": [0, 0],
                 "fake_terminal": [0, 0], "bad_ref": [0, 0], "swap_claim": [0, 0]}
        for _ in range(trials):
            d = codec.decode_payload(raw)
            sec = rng.choice(d["sections"])
            nodes = sec["nodes"]
            kind = rng.choice(list(kinds))
            n = rng.choice(nodes)
            if kind == "change_move":
                cand = [x for x in nodes if x[0] == 0]
                if not cand:
                    continue
                n = rng.choice(cand)
                n[1] = n[1] + rng.randrange(1, 6)
            elif kind == "drop_branch":
                cand = [x for x in nodes if x[0] == 1 and len(x[2]) > 1]
                if not cand:
                    continue
                n = rng.choice(cand)
                n[2].pop(rng.randrange(len(n[2])))
                n[1] -= 1
            elif kind == "redirect_ref":
                j = rng.randrange(len(n[2]))
                n[2][j] = D.ref_encode(rng.randrange(len(nodes)), rng.choice([0, 0, 1]))
            elif kind == "fake_terminal":
                j = rng.randrange(len(n[2]))
                if n[2][j] == 0:
                    continue
                n[2][j] = 0
            elif kind == "bad_ref":
                n[2][rng.randrange(len(n[2]))] = D.ref_encode(len(nodes) + rng.randrange(1, 99), 0)
            elif kind == "swap_claim":
                if d["claim"] == 2:
                    d = {"claim": 0, "player": rng.choice([0, 1]), "fen": d["fen"],
                         "sections": [{"player": None, "nodes": sec["nodes"]}]}
                else:
                    d["player"] ^= 1
            rep = V.verify_bytes(codec.encode_payload(d))
            kinds[kind][0] += 1
            kinds[kind][1] += not rep.ok
        rows.append({"certificate": name, "bitflips": f"{rej}/{trials} rejected",
                     **{k: f"{v[1]}/{v[0]} rejected" for k, v in kinds.items()}})
        print(f"   tamper {name}: {rows[-1]}", flush=True)
    # 3. false claims: attach a valid proof to a root where the claim is FALSE
    d0 = codec.decode_payload(zlib.decompress(certs[0][1]))
    t = reg.get("KQvK")
    vals = t.values.astype(np.int32)
    tested = rejected = 0
    for _ in range(200 if not quick else 60):
        i = rng.randrange(len(vals))
        if vals[i] == -32768:
            continue
        bb = t.decode(i)
        v = reg.probe(bb)
        white_wins = (v > 0) == (bb.side == WHITE) and v != 0
        if white_wins and plies(v) <= 16:
            continue  # claim might be true: not a false-claim test
        d = dict(d0, fen=bb.fen())
        tested += 1
        rejected += not V.verify_bytes(codec.encode_payload(d)).ok
    rows.append({"false_claims": f"{rejected}/{tested} rejected",
                 "note": "proof of 'White mates within 16 plies' re-attached to KQvK positions where "
                         "that claim is false according to the tablebase"})
    return rows


# ------------------------------------------------------------------ section E
def bench_draw_policies(reg, quick: bool) -> List[Dict]:
    rows = []
    t = reg.get("KPvK")
    vals = t.values.astype(np.int32)
    rng = random.Random(9)
    draws = [i for i in np.nonzero(vals == 0)[0][::997]]
    for i in rng.sample(draws, 4 if quick else 8):
        b = t.decode(int(i))
        if not b.legal_moves() or D.is_dead(b):
            continue
        row = {"position": b.fen()}
        for reuse in (False, True):
            t0 = time.perf_counter()
            gs = [D.build(b, p, "nonloss", tb_nonloss_moves(reg), True, reuse=reuse) for p in "wb"]
            data = codec.encode_draw(*gs)
            rep = V.verify_bytes(data)
            tag = "reuse" if reuse else "first_move"
            row[f"{tag}_nodes"] = sum(len(g.nodes) for g in gs)
            row[f"{tag}_bytes"] = len(data)
            row[f"{tag}_verified"] = rep.ok
            row[f"{tag}_build_seconds"] = round(time.perf_counter() - t0, 2)
        row["node_reduction"] = round(row["first_move_nodes"] / row["reuse_nodes"], 2)
        rows.append(row)
        print(f"   draw policy {row['position']}: {row['first_move_nodes']} -> {row['reuse_nodes']}", flush=True)
    return rows


# ------------------------------------------------------------------ section F
def knuth_tree_estimate(b: Board, plies_: int, probes: int, seed: int) -> float:
    """Knuth (1975) unbiased estimator of the number of leaves of the full-width
    game tree to depth plies_ (games that end earlier count as leaves)."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(probes):
        bb = b.copy()
        w = 1.0
        for _ in range(plies_):
            ms = bb.legal_moves()
            if not ms:
                break
            w *= len(ms)
            bb.push(rng.choice(ms))
        total += w
    return total / probes


def bench_quantum(rows_alg: List[Dict], positions) -> List[Dict]:
    a = Assumptions()
    delta = 1e-3
    reps = math.ceil(math.log(1 / delta) / (2 * (1 / 6) ** 2))  # Hoeffding, success 2/3 per run
    out = []
    fen_of = {n: (f, k) for n, f, k in positions}
    for r in rows_alg:
        if r["algorithm"] != "df-pn" or not r["proven"]:
            continue
        fen, n = fen_of[r["position"]]
        k = 2 * n - 1
        b = Board(fen)
        N = knuth_tree_estimate(b, k, 2000, 1)
        q = math.sqrt(N)                     # formula evaluation, optimistic constant 1
        idx_bits = k * 8
        qubits = idx_bits + (k + 1) * (a.logical_qubits_per_board + a.ancilla_per_board)
        oracle_t = 2 * k * a.t_gates_per_ply_oracle
        total_t = q * oracle_t * reps
        cert = r.get("certificate_nodes") or 1
        out.append({
            "position": r["position"], "plies": k,
            "classical_dfpn_positions_expanded": r["positions_expanded"],
            "classical_dfpn_seconds_python": r["seconds"],
            "certificate_nodes": cert,
            "max_speedup_of_any_certifying_method(dfpn_expanded/certificate_nodes)":
                round(r["positions_expanded"] / cert, 2),
            "full_tree_leaves_N(Knuth est.)": float(f"{N:.3g}"),
            "quantum_queries_sqrtN": float(f"{q:.3g}"),
            "logical_qubits": qubits, "physical_qubits": qubits * a.physical_per_logical_qubit,
            "oracle_T_count": oracle_t, "repetitions_for_delta_1e-3": reps,
            "total_T_gates": float(f"{total_t:.3g}"),
            "T_depth_assuming_no_parallelism": float(f"{total_t:.3g}"),
            "quantum_seconds_at_1us_per_T": float(f"{total_t * a.logical_t_gate_seconds:.3g}"),
            "quantum_output": "1 bit (win / not win); certificate still requires >= certificate_nodes "
                              "classical verification steps",
        })
    return out


def to_markdown(results: Dict) -> str:
    lines = ["# Proof-carrying chess 2.0 benchmarks", "",
             "Generated by `python -m qchess.bench.pcc_bench`. Environment: "
             f"`{json.dumps(results['env'])}`", ""]
    for title, rows in results.items():
        if title == "env" or not rows:
            continue
        lines += [f"## {title}", ""]
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    import chess
    reg = NativeRegistry()
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "python-chess": chess.__version__, "quick": a.quick}
    tb_mates = (tb_positions(reg, "KQvKR", [5, 9] if a.quick else [5, 9, 11, 13], 21)
                + tb_positions(reg, "KRvK", [7] if a.quick else [7, 11, 15], 22)
                + tb_positions(reg, "KBNvK", [] if a.quick else [9], 23))
    rand_mates = random_game_mates(2 if a.quick else 5, 2024)
    mate_positions = MATE_SET + rand_mates + tb_mates
    tb_wins = (tb_positions(reg, "KQvK", [11, 19], 31) + tb_positions(reg, "KRvK", [15, 31], 32)
               + ([] if a.quick else tb_positions(reg, "KBNvK", [21, 41], 33)))
    results: Dict = {"env": env}
    steps = [
        ("A. Mate-proof algorithms (same instrumentation for all)",
         lambda: bench_algorithms(mate_positions, 200_000 if a.quick else 600_000)),
        ("B. Certificate compression (tree -> DAG -> symmetry -> QPC1 binary)",
         lambda: bench_compression(reg, MATE_SET + rand_mates + tb_mates[:3], tb_wins)),
        ("C1. Exact WDL: C retrograde vs Python local retrograde (independent)",
         lambda: bench_wdl_validation(reg, a.quick)),
        ("C2. Certified WIN/LOSS/DRAW on sampled tablebase positions",
         lambda: bench_certified_wdl(reg, a.quick)),
        ("D. Verifier vs corrupted and adversarial certificates", lambda: bench_tampering(reg, a.quick)),
        ("E. Draw invariants: first non-losing move vs node-reuse policy",
         lambda: bench_draw_policies(reg, a.quick)),
    ]
    for name, fn in steps:
        t = time.perf_counter()
        print(f"[pcc-bench] {name}", flush=True)
        results[name] = fn()
        print(f"            {time.perf_counter() - t:.1f}s", flush=True)
    results["F. Quantum vs classical proof search (resource model; assumptions in quantum/resources.py)"] = \
        bench_quantum(results[steps[0][0]], mate_positions)
    with open(os.path.join(a.out, "pcc_benchmarks.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    with open(os.path.join(a.out, "pcc_benchmarks.md"), "w") as f:
        f.write(to_markdown(results))
    print(f"wrote {a.out}/pcc_benchmarks.json and {a.out}/pcc_benchmarks.md")


if __name__ == "__main__":
    main()
