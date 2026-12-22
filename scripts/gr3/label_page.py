"""G6: blinded labeling page (one static HTML file) and its answer key (kept apart).

Part A: generated (imagined) CORR2 frames, one frame + one goal question, answers Yes / No / Can't tell. Strata: frames
whose executed goal changed since the chunk started, frames where a reader disagrees with execution (--scores, a run.py
scores.npz with CORR2 margins), and random frames. Part B: simulator switch check: 7 consecutive rendered frames around a
held-out transition; the labeler clicks the first frame where the goal holds.
The page shows no reader answer, simulator label, policy, episode or step; items are shuffled; answers download as CSV.

    python scripts/gr3/label_page.py --out DIR --frames FRAMES --corr2 EP_DIR... --n 150 --strips 40 --seed 0 [--scores S]
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from corr2.load import episode, grid, upright
from gr3 import data

PX = 448


def b64(im, px):
    buf = io.BytesIO()
    im.resize((px, px), Image.Resampling.BICUBIC).save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def generated_pool(dirs):
    """Rows in run.py corr2_eval order: (file, chunk, frame, question, executed truth, truth at chunk start)."""
    rows = []
    for f in sorted(p for d in dirs for p in Path(d).glob("*.npz")):
        e = episode(f)
        g = grid(e)
        qs, y = data.units(e.task, e.meta["predicates"], e.pred[e.it[g]])  # [n, U]
        _, y0 = data.units(e.task, e.meta["predicates"], e.pred[np.broadcast_to(e.t0[:, None], e.it.shape)[g]])
        for i, (c, k) in enumerate(zip(*np.nonzero(g))):
            for u, q in enumerate(qs):
                rows.append((str(f), int(c), int(k), q, bool(y[i, u]), bool(y0[i, u])))
    return rows


def sample_generated(rows, n, scores, rng):
    changed = [i for i, r in enumerate(rows) if r[4] != r[5]]
    strata = {"changed": changed}
    if scores is not None:
        m = np.load(scores, allow_pickle=True)["corr2_imag"]
        z = np.load(scores, allow_pickle=True)
        if len(m) != len(rows) or [(Path(r[0]).stem, r[3]) for r in rows] != list(zip(z["corr2_ep"], z["corr2_q"])):
            raise ValueError("scored CORR2 frames do not match the pool (episode, question) order")
        strata["reader_disagrees"] = [i for i, r in enumerate(rows) if (m[i] > 0) != r[4]]
    strata["random"] = list(range(len(rows)))
    per, taken = n // len(strata), set()
    out = []
    for name, pool in strata.items():
        pool = [i for i in pool if i not in taken]
        pick = rng.choice(pool, min(per, len(pool)), replace=False)
        taken |= set(pick.tolist())
        out += [(int(i), name) for i in pick]
    return out


def strips(rs, n, rng):
    """Held-out transitions with 7 consecutive rendered steps c-5..c+1 of one question's first rise."""
    cand = []
    for k, r in enumerate(rs):
        st = list(r.steps)
        for u in range(len(r.questions)):
            rise = np.flatnonzero(~r.y_all[:-1, u] & r.y_all[1:, u]) + 1
            if len(rise) and all(s in st for s in range(rise[0] - 5, rise[0] + 2)):
                cand.append((k, u, int(rise[0])))
    return [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--corr2", nargs="+", required=True)
    for k in ("--n", "--strips", "--seed"):
        ap.add_argument(k, type=int, required=True)
    ap.add_argument("--scores", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = generated_pool(a.corr2)
    items, key = [], []
    eps = {}
    for i, stratum in sample_generated(rows, a.n, a.scores, rng):
        f, c, k, q, y, y0 = rows[i]
        e = eps.setdefault(f, episode(f))
        im = Image.fromarray(upright(np.asarray(Image.open(io.BytesIO(e.jpg["imag"][c, k])).convert("RGB")), e.cam))
        items.append({"kind": "frame", "q": q, "img": b64(im, PX)})
        key.append({"kind": "frame", "stratum": stratum, "episode": Path(f).stem, "chunk": c, "frame": k,
                    "question": q, "executed": y, "at_chunk_start": y0, "pool_index": i})
    rs = [r for r in data.load_dir(a.frames) if r.split == "test"]
    for k, u, rise in strips(rs, a.strips, rng):
        r, pos = rs[k], {int(s): i for i, s in enumerate(rs[k].steps)}
        items.append({"kind": "strip", "q": r.questions[u],
                      "imgs": [b64(r.image(pos[s]), PX // 2) for s in range(rise - 5, rise + 2)]})
        key.append({"kind": "strip", "rollout": r.name, "question": r.questions[u], "sim_first_true_index": 5,
                    "steps": list(range(rise - 5, rise + 2))})
    order = rng.permutation(len(items))
    items = [dict(items[j], id=int(n)) for n, j in enumerate(order)]
    key = [dict(key[j], id=int(n)) for n, j in enumerate(order)]
    (a.out / "key.json").write_text(json.dumps(key, indent=1))
    html = (Path(__file__).with_name("label_page.html").read_text()
            .replace("__ITEMS__", json.dumps(items)))
    (a.out / "index.html").write_text(html)
    print(f"{sum(i['kind'] == 'frame' for i in items)} frames, {sum(i['kind'] == 'strip' for i in items)} strips -> "
          f"{a.out / 'index.html'} ({(a.out / 'index.html').stat().st_size / 2**20:.1f} MB); key in key.json")


if __name__ == "__main__":
    main()
