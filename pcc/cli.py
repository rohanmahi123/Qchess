"""Command-line entry points for proof-carrying analysis.

    python -m qchess prove   --fen FEN [--budget quick|normal|deep] [--out proof.qpc]
    python -m qchess verify  proof.qpc            (independent verifier)
    python -m qchess explain proof.qpc [--node N] [--section S]
"""

from __future__ import annotations

import argparse
import sys

from ..core.board import Board


def prove(argv) -> int:
    from .solver import analyze
    ap = argparse.ArgumentParser(prog="qchess prove")
    ap.add_argument("--fen", required=True)
    ap.add_argument("--budget", choices=["quick", "normal", "deep"], default="normal")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = analyze(Board(a.fen), a.budget)
    d = res.to_dict()
    print(f"position     {d['fen']}")
    print(f"result       {d['result']}  ({'PROVEN and independently verified' if d['proven'] else 'NOT proven'})")
    print(f"method       {d['method']}")
    print(f"best move    {d['best_san'] or '-'}")
    print(f"search       {d['search_seconds']} s, {d['move_generations']} positions expanded, "
          f"{d['positions_examined']} moves tried")
    if d["sizes"]:
        s = d["sizes"]
        tree = s["unfolded_tree_nodes"]
        print(f"proof        {s['dag_nodes']} DAG nodes, {s['dag_edges']} moves; as a tree: "
              f"{tree if tree is not None else 'infinite (cyclic invariant)'}; "
              f"{s['certificate_bytes']} bytes")
    if res.report:
        print(res.report.summary())
    if d["note"]:
        print(f"note         {d['note']}")
    if a.out and res.certificate:
        with open(a.out, "wb") as f:
            f.write(res.certificate)
        print(f"certificate written to {a.out}  (check it with: python -m qchess verify {a.out})")
    return 0 if res.proven else 2


def verify(path: str) -> int:
    from .verifier import verify_file
    rep = verify_file(path)
    print(rep.summary())
    return 0 if rep.ok else 1


def explain(argv) -> int:
    from .verifier import verify_file
    ap = argparse.ArgumentParser(prog="qchess explain")
    ap.add_argument("path")
    ap.add_argument("--node", type=int, default=0)
    ap.add_argument("--section", type=int, default=0)
    a = ap.parse_args(argv)
    rep = verify_file(a.path, keep_tree=True)
    print(rep.summary())
    if not rep.ok:
        return 1
    sec = rep.sections[a.section]
    v = sec.tree[a.node]
    mover = "White" if v.fen.split()[1] == "w" else "Black"
    print(f"\nnode #{a.node}: {v.fen}  ({mover} to move)")
    if v.player_to_move:
        e = v.edges[0]
        print(f"  the proving side plays {e.san}")
    else:
        word = "move" if v.n_legal == 1 else "moves"
        print(f"  {mover} has {v.n_legal} legal {word}; the proof answers all {len(v.edges)} of them:")
    for e in v.edges:
        if e.terminal:
            print(f"    {e.san:8s} -> {e.terminal}")
        else:
            t = sec.tree[e.target]
            bound = f"mate within {t.height} more plies" if t.height else "stays inside the invariant"
            sym = " (as its mirror image)" if e.transform else ""
            print(f"    {e.san:8s} -> node #{e.target}{sym}: {bound}")
    return 0


def maybe_dispatch(argv) -> int | None:
    if not argv:
        return None
    if argv[0] == "prove":
        return prove(argv[1:])
    if argv[0] == "explain":
        return explain(argv[1:])
    if argv[0] == "verify" and len(argv) > 1 and argv[1].endswith(".qpc"):
        return verify(argv[1])
    return None


if __name__ == "__main__":
    sys.exit(prove(sys.argv[1:]))
