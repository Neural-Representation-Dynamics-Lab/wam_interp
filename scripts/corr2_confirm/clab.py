"""CLAB (corr2.md): Claude as the blind goal labeler.

  python clab.py build OUT EP_DIR:M_DIR [EP_DIR:M_DIR ...]   -> OUT/sheets/*.png + *.txt, OUT/manifest.json
  python clab.py merge OUT EP_DIR:M_DIR [...]                -> OUT/measures/*.npz (g_* from OUT/labels/*.json)
  python clab.py analyze OUT EP_DIR [EP_DIR ...]             -> frozen run.analyze on OUT/measures, json on stdout

Tiles: per chunk the last frame of imag / real / rt (g_*) and the real t0 frame (g_real0), upright, 2x bicubic, as
run.measure feeds the VLM. Identical (task, frame) pairs share one tile. Labels map to margins +1 / -1.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont

from corr2 import run
from corr2.load import episode, frames, upright
from corr2.run import load_measures
from corr2.vlm import units

UP, COLS, ROWS, BAND, GAP = 2, 4, 2, 30, 8
ABC = "ACDEFHJKLMNPRTUVWXY3479"
KEYS = {"g_imag": ("imag", -1), "g_real": ("real", -1), "g_rt": ("rt", -1), "g_real0": ("real", 0)}


def load(pairs):
    out = []
    for p in pairs:
        e_dir, m_dir = (Path(x) for x in p.split(":"))
        for f in sorted(e_dir.glob("*.npz")):
            e = episode(f)
            out.append((e, load_measures(m_dir / f"{e.stem}.npz", e), f))
    return out


def tiles(e):
    """{(key, chunk): frame [H, W, 3]} for one episode, upright."""
    C, F = e.it.shape
    fr = {s: upright(rearrange(frames(e.jpg[s].ravel(), e.cam), "(c f) h w x -> c f h w x", f=F), e.cam)
          for s in ("imag", "real", "rt")}
    return {(k, c): fr[s][c, i] for k, (s, i) in KEYS.items() for c in range(C)}


def sheet(ids, imgs):
    s = imgs[0].shape[0] * UP
    W, H = COLS * s + (COLS - 1) * GAP, ROWS * (s + BAND) + (ROWS - 1) * GAP
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d, font = ImageDraw.Draw(out), ImageFont.load_default(size=24)
    for j, (t, im) in enumerate(zip(ids, imgs)):
        x, y = (j % COLS) * (s + GAP), (j // COLS) * (s + BAND + GAP)
        d.text((x + 4, y + 2), t, fill=(0, 0, 0), font=font)
        out.paste(Image.fromarray(im).resize((s, s), Image.BICUBIC), (x, y + BAND))
    return out


def build(out, pairs):
    rng = np.random.default_rng(0)
    uniq, refs = {}, []  # uniq: hash -> (frame, questions); refs: (stem, key, chunk, hash)
    for e, _, _ in load(pairs):
        qs = [entry for entry, _ in units(e)]
        for (k, c), im in tiles(e).items():
            h = hashlib.sha256(json.dumps([q[0] for q in qs]).encode() + im.tobytes()).hexdigest()[:16]
            uniq.setdefault(h, (im, qs))
            refs.append((e.stem, k, c, h))
    hs = list(uniq)
    rng.shuffle(hs)
    names = set()
    while len(names) < len(hs):
        names.add("".join(rng.choice(list(ABC), 3)))
    tid = dict(zip(hs, sorted(names, key=lambda _: rng.random())))
    (out / "sheets").mkdir(parents=True)
    n = COLS * ROWS
    for i in range(0, len(hs), n):
        grp = hs[i:i + n]
        sheet([tid[h] for h in grp], [uniq[h][0] for h in grp]).save(out / "sheets" / f"s{i // n:03d}.png")
        lines = [f"{tid[h]}: " + " | ".join(f"({j + 1}) {q} Answer {' or '.join(a)}." for j, (q, a, _) in
                                             enumerate(uniq[h][1])) for h in grp]
        (out / "sheets" / f"s{i // n:03d}.txt").write_text("\n".join(lines) + "\n")
    q = {tid[h]: [list(x) for x in uniq[h][1]] for h in hs}
    (out / "manifest.json").write_text(json.dumps({"refs": [(s, k, int(c), tid[h]) for s, k, c, h in refs],
                                                   "questions": q}))
    print(f"{len(refs)} frames, {len(hs)} unique tiles, {-(-len(hs) // n)} sheets")


def merge(out, pairs):
    man = json.loads((out / "manifest.json").read_text())
    lab = {}
    for f in sorted((out / "labels").glob("*.json")):
        lab |= json.loads(f.read_text())
    miss = sorted(set(man["questions"]) - set(lab))
    if miss:
        raise ValueError(f"{len(miss)} tiles unlabeled, e.g. {miss[:5]}")
    by = {}
    for s, k, c, t in man["refs"]:
        by.setdefault(s, []).append((k, c, t))
    (out / "measures").mkdir(exist_ok=True)
    for e, m, _ in load(pairs):
        for k, c, t in by[e.stem]:
            qs, ans = man["questions"][t], lab[t]
            if len(ans) != len(qs) or any(a not in q[1] for a, q in zip(ans, qs)):
                raise ValueError(f"tile {t}: answers {ans} do not fit {qs}")
            m[k][c] = [1.0 if a == q[2] else -1.0 for a, q in zip(ans, qs)]
        np.savez(out / "measures" / f"{e.stem}.npz", **m)
    print(f"merged {len(lab)} tiles into {len(by)} episodes")


def analyze(out, dirs):
    eps = [episode(f) for d in dirs for f in sorted(Path(d).glob("*.npz"))]
    ms = {e.stem: load_measures(out / "measures" / f"{e.stem}.npz", e) for e in eps}
    res, _, _ = run.analyze(eps, ms, None, None)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    {"build": build, "merge": merge, "analyze": analyze}[cmd](out, sys.argv[3:])
