"""CORR2 CONF1 confirmatory analysis (corr2.md "CONF1", pre-registered 2026-12-06 02:09).

  python conf.py EPISODES_DIR MEASURES_DIR -> json on stdout: C1 (clean chunks), P1 bounds, C2 (if branches)
"""
import json
import sys
from pathlib import Path

from corr2.load import episode
from corr2.run import load_measures

import posthoc as P


def main(ep_dir, m_dir):
    S = []
    for f in sorted(ep_dir.glob("*.npz")):
        e = episode(f)
        e.meta["_path"] = str(f)
        S.append(e)
    ms = {e.stem: load_measures(m_dir / f"{e.stem}.npz", e) for e in S}
    out = {"model": S[0].meta["model"], "n_episodes": len(S), "success": sum(e.success for e in S),
           "c1": P.c1(S, ms), "p1_bounds": P.p1(S, ms)}
    if any(len(e.br_c) for e in S):
        out["c2"] = P.c2(S)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
