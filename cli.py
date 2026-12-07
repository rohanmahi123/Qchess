"""Command-line interface.

    python -m qchess perft  [--fen FEN] --depth N
    python -m qchess search [--fen FEN] [--depth N] [--time S]
    python -m qchess prove-mate --fen FEN --moves N [--out cert.json]
    python -m qchess tb --material KQvK [--fen FEN] [--cert win|nonloss-w|nonloss-b --out F]
    python -m qchess verify cert.json [--oracle python-chess|qchess]
    python -m qchess grover --fen FEN            (find a mating move with Grover)
    python -m qchess qcount --fen FEN [--predicate mate1|check|tbwin] [--bits 7]
    python -m qchess qmax   --fen FEN            (Durr-Hoyer: best move by tablebase value)
    python -m qchess qeval  --fen FEN --moves 2  (spectral quantum game-tree evaluation)

Proof-carrying analysis (v2 certificates, independent verifier):
    python -m qchess prove   --fen FEN [--budget normal] [--out proof.qpc]
    python -m qchess verify  proof.qpc
    python -m qchess explain proof.qpc [--node N]

Playing against the engine:
    python -m qchess gui    [--port 8765]        (clickable board in your browser)
    python -m qchess play   [--color black] [--time 3]   (terminal)
    python -m qchess uci    [--install]          (engine for Cute Chess / Arena / ...)
"""

from __future__ import annotations

import argparse
import json
import sys

from .core.board import Board, perft, move_uci, STARTING_FEN
from .core.notation import line_to_san


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    from .pcc.cli import maybe_dispatch
    rc = maybe_dispatch(argv)
    if rc is not None:
        return rc
    if argv and argv[0] in ("play", "uci", "gui"):
        from .play import terminal, uci, web
        return {"play": terminal.main, "uci": uci.main, "gui": web.main}[argv[0]](argv[1:])
    ap = argparse.ArgumentParser(prog="qchess", epilog="also: gui | play | uci  (play against the engine)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("perft")
    p.add_argument("--fen", default=STARTING_FEN)
    p.add_argument("--depth", type=int, default=3)

    p = sub.add_parser("search")
    p.add_argument("--fen", default=STARTING_FEN)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--time", type=float, default=None)

    p = sub.add_parser("prove-mate")
    p.add_argument("--fen", required=True)
    p.add_argument("--moves", type=int, required=True)
    p.add_argument("--out")

    p = sub.add_parser("tb")
    p.add_argument("--material", required=True)
    p.add_argument("--fen")
    p.add_argument("--cert", choices=["win", "nonloss-w", "nonloss-b"])
    p.add_argument("--out")

    p = sub.add_parser("verify")
    p.add_argument("path")
    p.add_argument("--oracle", choices=["python-chess", "qchess"], default="python-chess")

    p = sub.add_parser("grover")
    p.add_argument("--fen", required=True)

    p = sub.add_parser("qcount")
    p.add_argument("--fen", required=True)
    p.add_argument("--predicate", choices=["mate1", "check", "tbwin"], default="check")
    p.add_argument("--bits", type=int, default=7)

    p = sub.add_parser("qmax")
    p.add_argument("--fen", required=True)

    p = sub.add_parser("qeval")
    p.add_argument("--fen", required=True)
    p.add_argument("--moves", type=int, default=2)

    a = ap.parse_args(argv)

    if a.cmd == "perft":
        b = Board(a.fen)
        for d in range(1, a.depth + 1):
            print(d, perft(b, d))
    elif a.cmd == "search":
        from .search.alphabeta import Searcher
        b = Board(a.fen)
        r = Searcher().search(b, a.depth, a.time)
        score = f"mate {r.mate_in()}" if r.is_mate_score else f"{r.score} cp"
        print(f"bestmove {move_uci(r.best_move)}  score {score} (heuristic)  depth {r.stats.depth_reached}"
              f"  nodes {r.stats.nodes + r.stats.qnodes}  nps {r.stats.nps:.0f}")
        print("pv", line_to_san(b, r.pv))
    elif a.cmd == "prove-mate":
        from .solve.prover import prove_mate
        from .solve.certificate import verify
        b = Board(a.fen)
        r = prove_mate(b, a.moves)
        print(f"proven={r.proven} disproven={r.disproven} nodes={r.nodes} t={r.seconds:.2f}s")
        if r.proven:
            print(verify(r.certificate).summary())
            if a.out:
                open(a.out, "w").write(r.certificate.to_json())
                print("certificate written to", a.out)
    elif a.cmd == "tb":
        from .solve.tablebase import TablebaseRegistry, describe
        from .solve.prover import win_certificate_from_tb, nonloss_certificate_from_tb
        from .solve.certificate import verify
        reg = TablebaseRegistry(verbose=True)
        tb = reg.get(a.material)
        lb, v = tb.longest_win()
        print(f"longest win: {lb.fen()}  {describe(v)}")
        if a.fen:
            b = Board(a.fen)
            print("value:", describe(reg.probe(b)))
            for m, val in reg.best_moves(b)[:5]:
                print(f"  {move_uci(m)}: {describe(val)}")
            if a.cert:
                cert = (win_certificate_from_tb(reg, b) if a.cert == "win"
                        else nonloss_certificate_from_tb(reg, b, a.cert[-1]))
                print(verify(cert).summary())
                if a.out:
                    open(a.out, "w").write(cert.to_json())
    elif a.cmd == "verify":
        from .solve.certificate import Certificate, verify, PythonChessOracle, QChessOracle
        cert = Certificate.from_json(open(a.path).read())
        oracle = PythonChessOracle() if a.oracle == "python-chess" else QChessOracle()
        rep = verify(cert, oracle)
        print(rep.summary())
        print("sha256:", rep.digest)
        return 0 if rep.ok else 1
    elif a.cmd == "grover":
        from .quantum.grover import chess_marked_moves, mates_in_one, run_grover
        b = Board(a.fen)
        moves, marked = chess_marked_moves(b, mates_in_one)
        r = run_grover(marked)
        print(json.dumps({"N": r.N, "M": r.M, "qubits": r.qubits, "iterations": r.iterations,
                          "success_probability": round(r.success_probability, 4),
                          "marked_moves": [move_uci(m) for m, k in zip(moves, marked) if k],
                          "resources": r.resources}, indent=1))
    elif a.cmd == "qcount":
        from .quantum.grover import mates_in_one
        from .quantum.phase_estimation import quantum_count
        b = Board(a.fen)
        moves = b.legal_moves()
        if a.predicate == "mate1":
            marked = [mates_in_one(b, m) for m in moves]
        elif a.predicate == "check":
            marked = [b.gives_check(m) for m in moves]
        else:
            from .solve.native import NativeRegistry
            reg = NativeRegistry()
            marked = [v > 0 for _, v in reg.best_moves(b)]
        r = quantum_count(marked, a.bits)
        print(json.dumps(r.__dict__, indent=1, default=float))
    elif a.cmd == "qmax":
        import numpy as np
        from .quantum.min_finding import durr_hoyer_max
        from .solve.native import NativeRegistry
        from .solve.tablebase import describe
        b = Board(a.fen)
        bm = NativeRegistry().best_moves(b)
        rng = np.random.default_rng(0)
        order = list(rng.permutation(len(bm)))
        vals = [bm[i][1] for i in order]
        r = durr_hoyer_max(vals, rng)
        m, v = bm[order[r.index]]
        print(f"quantum max-finding picked {move_uci(m)} ({describe(v)}); optimal={r.is_true_max}; "
              f"oracle queries={r.oracle_queries}, classical checks={r.classical_checks}, "
              f"classical scan would need {len(bm)} evaluations")
    elif a.cmd == "qeval":
        from .quantum import formula_eval as fe
        b = Board(a.fen)
        g = fe.graph_from_chess(b, a.moves)
        for label, w, beta in (("root-start, unweighted", None, 0.0),
                               ("output N^-1/4, unweighted", g.leaves ** -0.25, 0.0),
                               ("output N^-1/8, subtree beta=1/8", g.leaves ** -0.125, 0.125)):
            pr = fe.profile(g, w, beta)
            print(f"[{label}] mate in <= {a.moves}: spectral={pr.root_wins_spectral} "
                  f"classical={g.root_wins} | N={g.leaves} leaves, {pr.vertices} vertices | "
                  f"kernel weight={pr.kernel_weight:.4f} gap={pr.gap:.4f}")
        cr = fe.classical_reads(g)
        print(f"classical short-circuit reads: natural order {cr['natural']}, "
              f"minimal proof/disproof tree {cr['minimal']} leaves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
