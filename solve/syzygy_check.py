"""Cross-check native tables against Syzygy WDL tables (external ground truth).

    QCHESS_SYZYGY=/path/to/syzygy python -m qchess.solve.syzygy_check KQvKR KBNvK --samples 20000

Syzygy tables are probed through python-chess (independent code, independent
generator by R. de Man).  Our tables use DTM without the 50-move rule, while
Syzygy WDL distinguishes "cursed" wins/"blessed" losses (decided only by the
50-move rule).  Comparison mapping:

    Syzygy  2 (win) or  1 (cursed win)   <->  ours: win
    Syzygy  0 (draw)                     <->  ours: draw
    Syzygy -2 (loss) or -1 (blessed loss) <->  ours: loss

Cursed/blessed counts are reported separately: they are exactly the positions
whose FIDE outcome differs from the game-theoretic value under rules model M0.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Dict, Optional


from .native import NativeRegistry


def syzygy_dir() -> Optional[str]:
    d = os.environ.get("QCHESS_SYZYGY")
    return d if d and os.path.isdir(d) else None


def compare(reg: NativeRegistry, material: str, tb_dir: str, samples: int = 10000,
            seed: int = 0) -> Dict[str, object]:
    import chess
    import chess.syzygy
    table = reg.get(material)
    valid = table.valid_indices()
    rng = random.Random(seed)
    picks = valid if samples <= 0 or samples >= len(valid) else rng.sample(list(valid), samples)
    mism, cursed, blessed, checked = [], 0, 0, 0
    with chess.syzygy.open_tablebase(tb_dir) as tb:
        for idx in picks:
            b = table.decode(int(idx))
            ours = int(table.values[idx])
            ours_wdl = 0 if ours == 0 else (1 if ours > 0 else -1)
            pc = chess.Board(b.fen())
            w = tb.probe_wdl(pc)
            cursed += w == 1
            blessed += w == -1
            theirs = 0 if w == 0 else (1 if w > 0 else -1)
            checked += 1
            if theirs != ours_wdl:
                mism.append((b.fen(), ours, w))
    return {"material": material, "checked": checked, "mismatches": len(mism),
            "cursed_wins": cursed, "blessed_losses": blessed, "examples": mism[:5],
            "exhaustive": samples <= 0 or samples >= len(valid)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("materials", nargs="+")
    ap.add_argument("--samples", type=int, default=20000, help="0 = every position")
    ap.add_argument("--syzygy", default=syzygy_dir())
    a = ap.parse_args(argv)
    if not a.syzygy:
        print("no Syzygy directory: set QCHESS_SYZYGY or pass --syzygy")
        return 2
    reg = NativeRegistry(verbose=True)
    bad = 0
    for m in a.materials:
        r = compare(reg, m, a.syzygy, a.samples)
        print(r)
        bad += r["mismatches"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
