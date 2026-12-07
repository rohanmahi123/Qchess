"""Reproducible benchmark suite.

    python -m qchess.bench.run_benchmarks [--quick] [--out results]

Writes results/benchmarks.json (raw) and results/benchmarks.md (tables).

Measurement discipline (docs/proposal.md section 7):
  * Every table states its unit.  Quantities with different units are never
    put in the same column (e.g. Grover *oracle queries* vs classical
    *predicate evaluations* are comparable; Grover queries vs classical
    *seconds* are not).
  * Engine-to-engine comparisons with Stockfish are restricted to
    correctness (same mate distance / best move) and to each engine's own
    throughput; node counts of different engines measure different work.
  * Quantum wall-clock times are simulator times and are labelled as such.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import sys
import time
from typing import Dict, List

import numpy as np

from ..core.board import Board, perft, move_uci, board_from_pieces, STARTING_FEN
from ..core.notation import line_to_san
from ..search.alphabeta import Searcher
from ..solve.certificate import verify, QChessOracle
from ..solve.prover import prove_mate, win_certificate_from_tb, nonloss_certificate_from_tb
from ..solve.tablebase import TablebaseRegistry, plies
from ..quantum import game_tree, qaoa, resources
from ..quantum.grover import run_grover, bbht_search, classical_expected_queries, chess_marked_moves, mates_in_one
from .uci import find_stockfish, UciEngine

PERFT_SET = [
    ("start", STARTING_FEN, 4),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3),
    ("pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4),
]
SEARCH_SET = [
    ("start", STARTING_FEN),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("mate2", "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1"),
]
MATE_SET = [
    ("scholar_m1", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", 1),
    ("backrank_m1", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1),
    ("middlegame_m2", "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", 2),
]


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def bench_perft(quick: bool) -> List[Dict]:
    out = []
    for name, fen, d in PERFT_SET:
        d = d - 1 if quick else d
        b = Board(fen)
        t = time.perf_counter()
        n = perft(b, d)
        dt = time.perf_counter() - t
        out.append({"position": name, "depth": d, "leaf_nodes": n, "seconds": dt,
                    "leaf_nodes_per_second": n / dt})
    return out


def bench_search(quick: bool, sf) -> List[Dict]:
    out = []
    depth = 3 if quick else 4
    for name, fen in SEARCH_SET:
        s = Searcher()
        r = s.search(Board(fen), max_depth=depth)
        row = {"position": name, "depth": r.stats.depth_reached, "nodes": r.stats.nodes,
               "qnodes": r.stats.qnodes, "seconds": r.stats.elapsed, "nps": r.stats.nps,
               "tt_entries": len(s.tt), "bestmove": move_uci(r.best_move) if r.best_move else None,
               "score_cp_or_mate": (f"mate {r.mate_in()}" if r.is_mate_score else r.score)}
        if sf:
            u = sf.go(fen, depth=depth)
            row.update({"stockfish_bestmove_same_depth": u.bestmove, "stockfish_nodes": u.nodes,
                        "stockfish_nps": u.nps, "stockfish_seconds": u.seconds})
        out.append(row)
    return out


def bench_tablebases(reg: TablebaseRegistry, quick: bool) -> List[Dict]:
    literature = {"KQvK": 10, "KRvK": 16}  # longest mate (moves), well-established values
    out = []
    for name in (["KQvK"] if quick else ["KQvK", "KRvK"]):
        t = time.perf_counter()
        tb = reg.get(name)
        dt = time.perf_counter() - t
        _, v = tb.longest_win()
        moves = (plies(v) + 1) // 2
        out.append({"material": name, **{k: tb.stats[k] for k in ("positions", "edges", "wins",
                    "losses", "draws")}, "build_seconds_incl_subtables": dt,
                    "longest_mate_moves": moves, "literature_longest_mate_moves": literature.get(name),
                    "agrees_with_literature": literature.get(name) == moves,
                    "process_max_rss_mb": rss_mb()})
    return out


def bench_proofs(reg: TablebaseRegistry, quick: bool) -> List[Dict]:
    out = []
    cases = list(MATE_SET)
    tb = reg.get("KQvK")
    rng = random.Random(11)
    for target in ([3, 5] if quick else [3, 5, 7]):
        i = rng.choice([i for i, v in enumerate(tb.values)
                        if v > 0 and plies(v) == target and tb.positions[i][0] == 1])
        side, sq = tb.positions[i]
        cases.append((f"KQvK_dtm{target}", board_from_pieces(list(zip(tb.codes, sq)), side).fen(),
                      (target + 1) // 2))
    for name, fen, n in cases:
        b = Board(fen)
        full = perft(b.copy(), 2 * n - 1) if 2 * n - 1 <= 3 else None
        r = prove_mate(b, n)
        rep_pc = verify(r.certificate) if r.proven else None
        rep_qc = verify(r.certificate, QChessOracle()) if r.proven else None
        out.append({"problem": name, "claim": f"side to move mates in <= {n}",
                    "proven": r.proven, "pns_nodes": r.nodes, "pns_seconds": r.seconds,
                    "full_width_leaves": full,
                    "sqrt_full_width": math.sqrt(full) if full else None,
                    "certificate_nodes": len(r.certificate.nodes) if r.proven else None,
                    "verified_python_chess": rep_pc.ok if rep_pc else None,
                    "verified_qchess": rep_qc.ok if rep_qc else None,
                    "verify_seconds": rep_pc.seconds if rep_pc else None,
                    "line": line_to_san(b, [b.parse_uci(m) for m in r.main_line[:1]]) if r.proven else None})
    # tablebase-derived certificates (win + draw)
    lw, v = tb.longest_win()
    c = win_certificate_from_tb(reg, lw)
    rep = verify(c)
    out.append({"problem": "KQvK_longest", "claim": f"white mates (DTM {plies(v)} plies)",
                "proven": rep.ok, "certificate_nodes": len(c.nodes), "verified_python_chess": rep.ok,
                "verify_seconds": rep.seconds, "certificate_sha256": rep.digest})
    d = Board("8/8/8/8/8/3k4/3Q4/7K b - - 0 1")
    reps = [verify(nonloss_certificate_from_tb(reg, d, p)) for p in ("w", "b")]
    out.append({"problem": "KQvK_draw", "claim": "draw (two non-loss certificates)",
                "proven": all(r.ok for r in reps),
                "certificate_nodes": sum(r.nodes_checked for r in reps),
                "verified_python_chess": all(r.ok for r in reps),
                "verify_seconds": sum(r.seconds for r in reps)})
    return out


def bench_grover(reg: TablebaseRegistry) -> List[Dict]:
    rng = np.random.default_rng(5)
    out = []
    problems = []
    for name, fen, _ in MATE_SET[:2]:
        b = Board(fen)
        mv, mk = chess_marked_moves(b, mates_in_one)
        problems.append((f"{name}: find a mating move", mk))
    # tablebase oracle: the unique DTM-optimal move, in the sampled KQvK/KRvK
    # position with the most legal moves among those with exactly one.
    srng = random.Random(9)
    for name in ("KQvK", "KRvK"):
        tb = reg.get(name)
        cands = [i for i, v in enumerate(tb.values) if v > 0 and tb.positions[i][0] == 1]
        best_case = None
        for i in srng.sample(cands, 1500):
            side, sq = tb.positions[i]
            b = board_from_pieces(list(zip(tb.codes, sq)), side)
            bm = reg.best_moves(b)
            mk = [v == bm[0][1] for _, v in bm]
            if sum(mk) == 1 and (best_case is None or len(mk) > len(best_case[1])):
                best_case = (b.fen(), mk)
        problems.append((f"{name} {best_case[0]}: find the unique DTM-optimal move", best_case[1]))
    for label, mk in problems:
        g = run_grover(mk)
        runs = [bbht_search(mk, rng) for _ in range(200)]
        out.append({"problem": label, "N_candidates": len(mk), "M_marked": sum(mk),
                    "qubits": g.qubits, "grover_iterations(known M)": g.iterations,
                    "circuit_depth_logical": g.resources["depth_logical"],
                    "success_probability(known M)": g.success_probability,
                    "bbht_mean_oracle_queries(unknown M)": float(np.mean([r.quantum_oracle_queries for r in runs])),
                    "bbht_mean_classical_checks": float(np.mean([r.classical_checks for r in runs])),
                    "bbht_mean_total(queries+checks)": float(np.mean([r.quantum_oracle_queries + r.classical_checks for r in runs])),
                    "bbht_success_rate": float(np.mean([r.found is not None for r in runs])),
                    "classical_expected_predicate_evals(random order)": classical_expected_queries(len(mk), sum(mk))})
    return out


def bench_game_tree(quick: bool) -> List[Dict]:
    shapes = [(2, 10), (3, 6), (4, 6)] if quick else [(2, 12), (3, 8), (4, 6), (8, 4)]
    return [game_tree.compare(b, d, trials=10 if quick else 20) for b, d in shapes]


def bench_qaoa(quick: bool) -> List[Dict]:
    rng = np.random.default_rng(0)
    out = []
    for piece, k in [("knight", 4), ("queen", 4)]:
        e = qaoa.attack_graph(k, piece)
        n = k * k
        c = qaoa.cost_vector(n, e)
        uni = np.ones(2 ** n)
        base = {"problem": f"max non-attacking {piece}s on {k}x{k} (MIS)", "qubits": n,
                "optimum": c.max(), "greedy": qaoa.greedy_mis(n, e),
                "uniform_random_P_opt": float((c == c.max()).mean()),
                "random_sample+repair_mean_size": qaoa.sampled_quality(uni, n, e, 1000, rng)}
        for p in ([1, 2] if quick else [1, 2, 3]):
            r = qaoa.optimise(c, n, len(e), p=p)
            probs = np.abs(qaoa.qaoa_state(c, n, r.gammas, r.betas)) ** 2
            out.append({**base, "p": p, "approx_ratio_<C>/Cmax": r.approx_ratio,
                        "P_opt": r.prob_optimal,
                        "qaoa_sample+repair_mean_size": qaoa.sampled_quality(probs, n, e, 1000, rng),
                        "objective_evaluations": r.evaluations, **r.resources})
    return out


def bench_native_tables(quick: bool) -> List[Dict]:
    import gzip
    import subprocess
    from ..solve.native import NativeRegistry, compile_tbgen
    known = {"KQvK": 10, "KRvK": 16, "KQvKR": 35, "KBNvK": 33, "KBBvK": 19, "KRvKN": 40,
             "KRvKB": 29, "KQvKQ": 13}
    mats = ["KQvK", "KRvK", "KPvK", "KQvKR", "KBNvK"] if quick else \
        ["KQvK", "KRvK", "KPvK", "KQvKR", "KBNvK", "KBBvK", "KRvKN", "KRvKB", "KQvKQ", "KRPvK", "KPvKQ"]
    import tempfile
    exe = compile_tbgen()
    out = []
    with tempfile.TemporaryDirectory() as d:  # fresh build => honest timings
        for m in mats:
            t = time.perf_counter()
            subprocess.run([str(exe), m, d], check=True, stderr=subprocess.DEVNULL)
            wall = time.perf_counter() - t
            meta = json.load(open(os.path.join(d, f"{m}.json")))
            mx = (meta["max_dtm_plies"] + 1) // 2
            out.append({"material": m, "index_size": meta["index_size"], "positions": meta["positions"],
                        "wins": meta["wins"], "losses": meta["losses"], "draws": meta["draws"],
                        "longest_mate_moves": mx, "literature": known.get(m),
                        "agrees": (known[m] == mx) if m in known else None,
                        "wall_seconds_incl_subtables": wall,
                        "table_bytes": meta["index_size"] * 2})
    return out


def bench_phase2_proofs(quick: bool) -> List[Dict]:
    from ..solve.native import NativeRegistry
    from ..solve.prover import dfpn_prove_mate
    reg = NativeRegistry()
    t = reg.get("KQvKR")
    v = t.values.astype(np.int32)
    rng = random.Random(21)
    out = []
    for target in ([5, 9, 11] if quick else [5, 9, 11, 13, 15]):
        idxs = np.nonzero((v == 10000 - target) & ((np.arange(len(v)) & 1) == 0))[0]
        b = t.decode(int(rng.choice(list(idxs))))
        n = (target + 1) // 2
        r1 = prove_mate(b, n, node_limit=400_000, time_limit=120)
        r2 = dfpn_prove_mate(b, n, node_limit=400_000)
        rep = verify(r2.certificate) if r2.proven else None
        out.append({"problem": f"KQvKR {b.fen()}", "tablebase_dtm_plies": target,
                    "claim": f"mate in <= {n}",
                    "pns_proven": r1.proven, "pns_nodes": r1.nodes, "pns_seconds": r1.seconds,
                    "dfpn_proven": r2.proven, "dfpn_expansions": r2.nodes, "dfpn_tt_entries": r2.tt_entries,
                    "dfpn_seconds": r2.seconds,
                    "certificate_nodes": len(r2.certificate.nodes) if r2.proven else None,
                    "verified": rep.ok if rep else None})
    return out


def bench_certificate_compression(quick: bool) -> List[Dict]:
    import gzip
    from ..solve.native import NativeRegistry
    reg = NativeRegistry()
    out = []
    for m in (["KBNvK"] if quick else ["KBNvK", "KRvKN"]):
        b, v = reg.get(m).longest_win()
        full = win_certificate_from_tb(reg, b)
        strat = full.to_strategy()
        r_full, r_strat = verify(full), verify(strat)
        out.append({"material": m, "root": b.fen(), "dtm_plies": plies(v),
                    "full_nodes": len(full.nodes), "full_gzip_bytes": len(gzip.compress(full.to_json().encode())),
                    "strategy_nodes": len(strat.nodes),
                    "strategy_gzip_bytes": len(gzip.compress(strat.to_json().encode())),
                    "full_verified": r_full.ok, "strategy_verified": r_strat.ok,
                    "strategy_recomputed_dtm": r_strat.root_rank,
                    "verify_seconds_full": r_full.seconds, "verify_seconds_strategy": r_strat.seconds})
    return out


def bench_quantum_counting() -> List[Dict]:
    from ..solve.native import NativeRegistry
    from ..quantum.phase_estimation import quantum_count
    reg = NativeRegistry()
    t = reg.get("KQvKR")
    rng = random.Random(13)
    v = t.values.astype(np.int32)
    idx = np.nonzero((v > 0) & (v != -32768) & ((np.arange(len(v)) & 1) == 0))[0]
    best = None
    for i in rng.sample(list(idx), 400):
        b = t.decode(int(i))
        mk = [x > 0 for _, x in reg.best_moves(b)]
        if 0 < sum(mk) < len(mk) and (best is None or len(mk) > len(best[1])):
            best = (b.fen(), mk)
    out = []
    for bits in (4, 6, 8):
        r = quantum_count(best[1], bits)
        out.append({"problem": f"count winning moves in {best[0]}", "N_moves": r.N_candidates,
                    "M_true": r.M_true, "precision_qubits": bits, "total_qubits": r.total_qubits,
                    "oracle_queries": r.oracle_queries, "estimate": r.estimate_most_likely,
                    "P(exact after rounding)": r.prob_exact_after_rounding,
                    "error_at_81pct": r.error_at_81pct,
                    "classical_sampling_error_at_81pct(same queries)": r.classical_sampling_error_at_81pct,
                    "classical_exact_count_queries": r.classical_queries_exact})
    return out


def bench_amplitude_estimation() -> List[Dict]:
    from ..quantum.phase_estimation import amplitude_estimation_curve
    return amplitude_estimation_curve(0.3, [2, 4, 6, 8, 10, 12])


def bench_max_finding() -> List[Dict]:
    from ..solve.native import NativeRegistry
    from ..quantum.min_finding import durr_hoyer_max
    rng = np.random.default_rng(3)
    reg = NativeRegistry()
    t = reg.get("KQvKR")
    srng = random.Random(5)
    v = t.values.astype(np.int32)
    idx = np.nonzero((v > 0) & ((np.arange(len(v)) & 1) == 0))[0]
    cases = []
    bb = max((t.decode(int(i)) for i in srng.sample(list(idx), 200)),
             key=lambda b: len(b.legal_moves()))
    cases.append((f"best move (tablebase value) in {bb.fen()}", [x for _, x in reg.best_moves(bb)]))
    for N in (64, 256, 1024):
        cases.append((f"synthetic distinct values N={N}", list(np.random.default_rng(N).permutation(N))))
    out = []
    for label, vals in cases:
        vals = [vals[i] for i in np.random.default_rng(0).permutation(len(vals))]
        rs = [durr_hoyer_max(vals, rng) for _ in range(100)]
        q = float(np.mean([r.oracle_queries for r in rs]))
        c = float(np.mean([r.classical_checks for r in rs]))
        out.append({"problem": label, "N": len(vals), "success_rate": float(np.mean([r.is_true_max for r in rs])),
                    "mean_oracle_queries": q, "mean_classical_checks": c, "mean_total": q + c,
                    "classical_evaluations": len(vals),
                    "durr_hoyer_bound_22.5sqrtN": 22.5 * math.sqrt(len(vals))})
    return out


def bench_formula_eval(quick: bool) -> List[Dict]:
    from ..quantum import formula_eval as fe
    shapes = [(2, 4), (2, 6), (2, 8), (2, 10), (4, 3), (4, 4), (4, 5)]
    if quick:
        shapes = [(2, 4), (2, 6), (2, 8), (4, 3), (4, 4)]
    out = []
    for alpha in (None, -0.25):
        rows = fe.scaling_experiment(shapes, trees_per_shape=8, w_alpha=alpha)
        Ns = [r["N_leaves"] for r in rows]
        fit = {"quantum_total": fe.fit_exponent(Ns, [r["quantum_total_cost"] for r in rows]),
               "classical_random": fe.fit_exponent(Ns, [r["classical_random_reads"] for r in rows]),
               "classical_perfect": fe.fit_exponent(Ns, [r["classical_perfect_reads"] for r in rows])}
        for r in rows:
            r["fitted_exponents_for_construction"] = {k: round(x, 3) for k, x in fit.items()}
            out.append(r)
    return out


def bench_formula_eval_chess() -> List[Dict]:
    from ..solve.native import NativeRegistry
    from ..quantum import formula_eval as fe
    reg = NativeRegistry()
    t = reg.get("KRvK")
    v = t.values.astype(np.int32)
    rng = random.Random(3)
    boards = []
    for target, k in ((3, 4), (5, 2), (7, 2), (9, 2)):
        idx = np.nonzero((v == 10000 - target) & ((np.arange(len(v)) & 1) == 0))[0]
        for i in rng.sample(list(idx), 30):
            b = t.decode(int(i))
            if fe.graph_from_chess(b, 2).n < 2500:
                boards.append(b)
                k -= 1
            if k == 0:
                break
    out = []
    for alpha in (None, -0.25):
        r = fe.chess_experiment(boards, 2, alpha)
        u = r["uniform"]
        for row in r["rows"]:
            row.update({"construction": "root-start" if alpha is None else "output edge N^-1/4",
                        "batch_precision_bits": u.precision_bits, "batch_evolution_time": u.evolution_time,
                        "batch_amplification_rounds": u.amplification_rounds,
                        "batch_quantum_total_cost": u.total_cost, "batch_qubits": u.qubits})
            out.append(row)
    return out


def bench_weighting_unbalanced(quick: bool) -> List[Dict]:
    from ..quantum import formula_eval as fe
    sizes = [64, 256, 1024] if quick else [64, 128, 256, 512, 1024]
    out = []
    for seed in (0, 1):
        rows = fe.weighting_scan(fe.unbalanced_batches(sizes, 8, seed=seed),
                                 fe.DEFAULT_CONFIGS + [("output N^-1/8, unweighted", -0.125, 0.0),
                                                       ("output N^-1/8, subtree beta=1/8", -0.125, 0.125)])
        by: Dict[str, List[Dict]] = {}
        for r in rows:
            by.setdefault(r["construction"], []).append(r)
        for label, rs in by.items():
            Ns = [r["N"] for r in rs]
            out.append({"seed": seed, "construction": label,
                        "all_correct": all(r["correct"] == r["instances"] for r in rs),
                        "exponent_quantum_total": fe.fit_exponent(Ns, [r["quantum_total_cost"] for r in rs]),
                        "exponent_query_proxy": fe.fit_exponent(Ns, [r["query_cost_lower_proxy"] for r in rs]),
                        "exponent_classical_random": fe.fit_exponent(Ns, [r["classical_random_mean"] for r in rs]),
                        "exponent_classical_minimal": fe.fit_exponent(Ns, [r["classical_minimal_mean"] for r in rs]),
                        "cost_at_largest_N": rs[-1]["quantum_total_cost"],
                        "query_proxy_at_largest_N": rs[-1]["query_cost_lower_proxy"],
                        "classical_random_at_largest_N": rs[-1]["classical_random_mean"]})
    return out


def bench_weighting_chess() -> List[Dict]:
    from ..quantum import formula_eval as fe
    cb = fe.chess_batches()
    names = list(cb)
    rows = fe.weighting_scan({i: cb[m] for i, m in enumerate(names)}, fe.CHESS_CONFIGS)
    for r in rows:
        r["material"] = names[r.pop("N")]
    return rows


def bench_stockfish_mates(sf) -> List[Dict]:
    out = []
    for name, fen, n in MATE_SET:
        u = sf.go(fen, mate=n)
        r = prove_mate(Board(fen), n)
        out.append({"problem": name, "stockfish_bestmove": u.bestmove, "stockfish_mate": u.score_mate,
                    "stockfish_nodes": u.nodes, "qchess_proven": r.proven,
                    "qchess_first_move": r.main_line[0] if r.main_line else None,
                    "note": "Stockfish reports a mate score; QChess emits a verified certificate"})
    return out


def to_markdown(results: Dict) -> str:
    lines = [f"# QChess benchmark results\n", f"Environment: `{json.dumps(results['env'])}`\n"]
    for section, rows in results.items():
        if section == "env" or not isinstance(rows, list) or not rows:
            continue
        lines.append(f"\n## {section}\n")
        keys = [k for k in rows[0].keys() if k != "note"]
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            cells = []
            for k in keys:
                v = r.get(k)
                if isinstance(v, float):
                    v = f"{v:.4g}"
                cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        notes = {r.get("note") for r in rows if r.get("note")}
        for n in notes:
            lines.append(f"\n> {n}")
    lines.append("\n## resource model (assumption-driven, see qchess/quantum/resources.py)\n")
    lines.append("```json\n" + json.dumps(results["resource_model"], indent=1, default=str) + "\n```")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    import chess
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "machine": platform.machine(), "numpy": np.__version__, "python-chess": chess.__version__,
           "quick": args.quick, "simulator": "qchess.quantum.circuit (statevector, CPU)"}
    sf_path = find_stockfish()
    sf = UciEngine(sf_path) if sf_path else None
    env["stockfish"] = sf.name if sf else "not found (set STOCKFISH_PATH)"
    reg = TablebaseRegistry()
    results: Dict = {"env": env}
    steps = [("perft (unit: leaf nodes)", lambda: bench_perft(args.quick)),
             ("alpha-beta search (unit: nodes; heuristic, not proof)", lambda: bench_search(args.quick, sf)),
             ("retrograde tablebases (exact)", lambda: bench_tablebases(reg, args.quick)),
             ("proofs and certificates (unit: positions)", lambda: bench_proofs(reg, args.quick)),
             ("Grover on chess predicates (unit: oracle queries vs predicate evaluations)", lambda: bench_grover(reg)),
             ("AND-OR tree evaluation (unit: leaf queries)", lambda: bench_game_tree(args.quick)),
             ("QAOA on chessboard MIS (simulated, noiseless)", lambda: bench_qaoa(args.quick)),
             ("Phase 2: native retrograde tables (C, single thread)", lambda: bench_native_tables(args.quick)),
             ("Phase 2: df-pn vs PNS on KQvKR mates (unit: node expansions)", lambda: bench_phase2_proofs(args.quick)),
             ("Phase 2: certificate compression", lambda: bench_certificate_compression(args.quick)),
             ("Quantum counting via QPE (unit: oracle queries)", bench_quantum_counting),
             ("Amplitude estimation vs sampling, p=0.3 (unit: A-applications)", bench_amplitude_estimation),
             ("Durr-Hoyer maximum finding (unit: oracle queries + checks)", bench_max_finding),
             ("Spectral game-tree evaluation, balanced trees (unit: evolution time vs leaf reads)", lambda: bench_formula_eval(args.quick)),
             ("Spectral game-tree evaluation, chess mate-in-2 trees", bench_formula_eval_chess),
             ("Subtree-size weighting, random unbalanced trees (fitted exponents)", lambda: bench_weighting_unbalanced(args.quick)),
             ("Subtree-size weighting, chess mate-in-2 batches (uniform cost per material)", bench_weighting_chess)]
    if sf:
        steps.append(("stockfish mate cross-check", lambda: bench_stockfish_mates(sf)))
    for name, fn in steps:
        t = time.perf_counter()
        print(f"[bench] {name} ...", flush=True)
        results[name] = fn()
        print(f"        done in {time.perf_counter() - t:.1f}s", flush=True)
    results["resource_model"] = {"break_even_single_ply_oracle": resources.break_even(),
                                 "grover_over_10_ply_sequences": resources.grover_over_sequences(10),
                                 "solve_chess_bounds": resources.solve_chess_bounds()}
    if sf:
        sf.close()
    with open(os.path.join(args.out, "benchmarks.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    with open(os.path.join(args.out, "benchmarks.md"), "w") as f:
        f.write(to_markdown(results))
    print(f"wrote {args.out}/benchmarks.json and {args.out}/benchmarks.md")


if __name__ == "__main__":
    main()
