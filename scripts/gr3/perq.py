"""GR4 with per-question switches (CPU): pass 1 and pass 2 place one switch per question and call the last of them,
instead of one switch on the min over questions. Reads gr4.py --stage 1 rows (stage1.json) and gr4.py --stage 3
question margins of the coarse renders and of the window renders, and writes OUT/perq.json in gr4.py's summary
format (OUT/rows.json per rollout). Windows that were not rendered go to OUT/missing.json (dense.py --steps) and stop
the run.

    python scripts/gr3/perq.py --stage1 S1/stage1.json --coarse Q_COARSE/qmargins.json --win Q_WIN/qmargins.json \
        [MORE_WIN/qmargins.json] --out OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gr3 import twopass
from gr3.gr4 import summarize, windows


def pick(q, steps, kind):
    at = {t: i for i, t in enumerate(q["steps"])}
    return np.array([q[kind][at[t]] for t in steps])  # [len(steps), U]; KeyError: step not rendered


def merge(qs):
    """qmargins of several renders of the same rollouts -> one, by step (a step rendered twice keeps its first read)."""
    out = {}
    for q in qs:
        for name, v in q.items():
            o = out.setdefault(name, {k: [] for k in v})
            new = [i for i, t in enumerate(v["steps"]) if t not in o["steps"]]
            for k in v:
                o[k] += [v[k][i] for i in new]
    return out


def pass1(row, cq):
    """Stage-1 row with t1 from per-question switches on its coarse renders."""
    c = twopass.coarse(row["T"])  # the pass-1 steps only: the coarse renders also hold s - 1 and s
    return {**row, "t1": twopass.switch_q(c, pick(cq, c, "full"))}


def perq(row, wq):
    """pass1 row, question margins of its window renders -> row with gr4.stage2's fields."""
    out = {**row, "w": [], "y_w": [], "full_w": [], "crop_w": [], "full": None, "crop": None}
    if out["t1"] is None:
        return out
    w = twopass.window(out["t1"], row["T"])
    out |= {"w": w.tolist(), "y_w": pick(wq, w, "y").tolist()}
    for kind in ("full", "crop"):
        m = pick(wq, w, kind)
        out[f"{kind}_w"], out[kind] = twopass.task_margin(m).tolist(), twopass.switch_q(w, m)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--stage1", "--coarse", "--out"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--win", type=Path, nargs="+", required=True, help="qmargins.json of one or more window renders")
    a = ap.parse_args()
    s1 = json.loads(a.stage1.read_text())
    cq, wq = json.loads(a.coarse.read_text()), merge([json.loads(f.read_text()) for f in a.win])
    a.out.mkdir(parents=True, exist_ok=True)
    p1 = [pass1(row, cq[row["name"]]) for row in s1["rows"]]
    have = {k: set(v["steps"]) for k, v in wq.items()}
    missing = [r for r in p1 if r["t1"] is not None and not set(twopass.window(r["t1"], r["T"]).tolist())
               <= have.get(r["name"], set())]
    if missing:
        (a.out / "missing.json").write_text(json.dumps(windows(missing)))
        raise SystemExit(f"{len(missing)} windows not rendered: {a.out / 'missing.json'}")
    rows = [perq(r, wq.get(r["name"])) for r in p1]
    summ = {**s1["meta"], "switch": "per question",
            **{k: summarize([r for r in rows if r["tail"] == tail]) for k, tail in (("stop", False), ("tails", True))
               if any(r["tail"] == tail for r in rows)}}
    (a.out / "perq.json").write_text(json.dumps(summ, indent=1))
    (a.out / "rows.json").write_text(json.dumps(rows))
    print(json.dumps({k: v for k, v in summ.items() if k in ("stop", "tails")}, indent=1))


if __name__ == "__main__":
    main()
