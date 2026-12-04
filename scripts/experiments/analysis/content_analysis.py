"""T-A / T-B analysis: future content x encoding instruction (sweep experiment ``content``).

    python content_analysis.py <sweep out dir> <out json> <n_boot>

Units u = (scene, action seed, donor A); each scene has two donors, so for donor A the other one is C.
T_A(chunk) = sum_u <chunk_u - b_u, a_u - b_u> / sum_u |a_u - b_u|^2 (b = native told B, a = native told A; normalized
actions, 32 steps x 7 dims). Cells are named <src>/s<sigma>/content<X>/enc<E> inside each donor's grid.
A-specific effects (the other donor C is the control: its cells conflict with B just as A's do, so a policy that
only hesitates when content and text disagree gives 0):
  content_specific(src, s) = T_A[A grid: content A, enc B] - T_A[C grid: content A(=C), enc B]
  instr_specific(src, s)   = T_A[A grid: content B, enc A] - T_A[C grid: content B, enc A(=C)]
  gen_vs_real(s)           = content_specific(gen, s) - content_specific(real, s)   (same for x0_vs_real)
Scale (pre-registration change 2026-11-25, before any data): effects are raw, in fractions of the native-B-to-native-A
gap. A policy that follows content perfectly scores 1 - T_A(native C) (the other-donor ceiling), not 1; the ceiling is
reported beside every effect and never divided by. SESOI is 0.05 of the gap (about 0.1 of full following when the
ceiling is near 0.5, as in the known-answer test).
Primary (3): content_specific(real, 0.5), instr_specific(real, 0.5), gen_vs_real(0.5); Bonferroni-adjusted
intervals (significance 1 - 0.05/3, equivalence 1 - 0.10/3). Outcomes: CI excludes 0 and equivalence CI inside
+/-SESOI -> trivial; CI excludes 0 -> present; equivalence CI inside +/-SESOI -> absent; else inconclusive.
Secondary (Holm, unadjusted 95% CIs): the same three effects at the other sources / sigmas, instr_specific at
sigma 1.
T-C negative controls (own family): real@<edit>_vs_real(s) = content_specific(real@edit, s) - content_specific(real,
s) for render-only scene edits; each must be "absent" (90% equivalence CI inside +/-SESOI; every test must pass, so
no correction). Verdict: pass if all absent, fail if any present or trivial, else inconclusive. Descriptive: the
edit's chunk displacement sum |c_edit - c|^2 relative to the video-seed floor sum |floor - b|^2. Descriptive only: 2x2 main effects and interaction within A's grid, per-dimension-group and prefix toward,
off-axis residual, stall (future hidden) and video-seed floor.
Intervals: percentile bootstrap over scenes (flat; seeds and donors nested). Inference is conditional on these 10
tasks and their instruction pairs.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SESOI, ALPHA, N_PRIMARY = 0.05, 0.05, 3
PRIMARY = [("content_specific", "real", 0.5), ("instr_specific", "real", 0.5), ("gen_vs_real", "real", 0.5)]
GROUPS = {"xyz": slice(0, 3), "rot": slice(3, 6), "grip": slice(6, 7)}
PREFIX = 10


def load(run):
    """-> list of units: dict(scene, tag, b, a, cells, other (the other donor's grid), floor, hidden)."""
    units = []
    for f in sorted(Path(run, "arrays").glob("*__content.npz")):
        scene = f.name.split("__")[0]
        with np.load(f) as z:
            arr = {k.replace("__", "/"): z[k].astype(np.float64) for k in z.files}
        tags = sorted({k.split("/")[0] for k in arr if re.fullmatch(r"p\d+/native_a", k)})
        if len(tags) != 2:
            raise ValueError(f"{f.name}: need exactly 2 donors for the other-donor control, got {tags}")
        grids = {t: {k[len(t) + 1:]: v for k, v in arr.items() if k.startswith(t + "/")} for t in tags}
        for t, other in zip(tags, tags[::-1]):
            units.append({"scene": scene, "tag": t, "b": arr["native_b"], "a": grids[t]["native_a"],
                          "cells": grids[t], "other": grids[other], "floor": arr["video_seed_floor"],
                          "hidden": arr["future_hidden"]})
    if not units:
        raise SystemExit(f"no content arrays under {run}")
    return units


def cell_names(units):
    names = set.intersection(*(set(u["cells"]) for u in units))
    return sorted(n for n in names if re.fullmatch(r"[\w@]+/s[\d.]+/content[AB]/enc\w+", n))


def projections(units, chunks, sl=(slice(None), slice(None))):
    """Per unit <chunk - b, a - b> over the (steps, dims) slice -> [U]."""
    return np.array([np.sum((c - u["b"])[sl] * (u["a"] - u["b"])[sl]) for u, c in zip(units, chunks)])


def stats(units):
    """Numerators [U, K] for every cell (own grid and other donor's grid) and reference; denominator [U]."""
    den = np.array([np.sum((u["a"] - u["b"]) ** 2) for u in units])
    if not (den > 0).all():
        raise ValueError(f"native A == native B for {[u['scene'] for u, d in zip(units, den) if d <= 0]}")
    cols = {}
    for n in cell_names(units):
        cols[("own", n)] = projections(units, [u["cells"][n] for u in units])
        cols[("other", n)] = projections(units, [u["other"][n] for u in units])
    cols[("ref", "video_seed_floor")] = projections(units, [u["floor"] for u in units])
    cols[("ref", "future_hidden")] = projections(units, [u["hidden"] for u in units])
    cols[("ref", "other_native")] = projections(units, [u["other"]["native_a"] for u in units])
    keys = list(cols)
    return keys, np.stack([cols[k] for k in keys], 1), den


def effects(keys):
    """Effect key -> column tuple: (plus, minus) or (plus, minus, plus2, minus2) for a difference of effects."""
    idx = {k: i for i, k in enumerate(keys)}
    out = {}
    for kind, n in keys:
        m = re.fullmatch(r"([\w@]+)/s([\d.]+)/content([AB])/enc(\w+)", n) if kind == "own" else None
        if not m:
            continue
        src, s, x, e = m.groups()
        if x == "A" and e == "B" and float(s) < 1:
            out[("content_specific", src, float(s))] = (idx[("own", n)], idx[("other", n)])
        if x == "B" and e == "A":
            out[("instr_specific", src, float(s))] = (idx[("own", n)], idx[("other", n)])
    for (kind, src, s), cols in list(out.items()):
        if kind == "content_specific" and src != "real" and ("content_specific", "real", s) in out:
            out[(f"{src}_vs_real", "real", s)] = cols + out[("content_specific", "real", s)]
    return out


def boot_index(units, nb, seed=0):
    rng = np.random.default_rng(seed)
    scenes = defaultdict(list)
    for i, u in enumerate(units):
        scenes[u["scene"]].append(i)
    groups = list(scenes.values())
    return [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(nb)]


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def decide(sig_ci, eq_ci):
    nonzero, inside = sig_ci[0] > 0 or sig_ci[1] < 0, -SESOI < eq_ci[0] and eq_ci[1] < SESOI
    return {(True, True): "trivial", (True, False): "present", (False, True): "absent",
            (False, False): "inconclusive"}[(nonzero, inside)]


def effect_value(cols, num, den):
    """Pooled effect from summed numerators num [..., K] and denominator den [...]."""
    t = num[..., list(cols)] / den[..., None]
    return t[..., 0] - t[..., 1] if len(cols) == 2 else (t[..., 0] - t[..., 1]) - (t[..., 2] - t[..., 3])


def analyze(units, nb):
    keys, num, den = stats(units)
    reps = boot_index(units, nb)
    full_num, full_den = num.sum(0), den.sum()
    rep_num = np.stack([num[ix].sum(0) for ix in reps])            # [nb, K]
    rep_den = np.array([den[ix].sum() for ix in reps])             # [nb]
    oi = keys.index(("ref", "other_native"))
    ceil, ceil_reps = 1 - full_num[oi] / full_den, 1 - rep_num[:, oi] / rep_den
    ceil_ci = np.percentile(ceil_reps, [2.5, 97.5]).tolist()
    rows = {}
    for key, cols in effects(keys).items():
        est, bd = float(effect_value(cols, full_num, full_den)), effect_value(cols, rep_num, rep_den)
        prim, neg = key in PRIMARY, "@" in key[0]
        sig, eq = (ALPHA / N_PRIMARY, 2 * ALPHA / N_PRIMARY) if prim else (ALPHA, 2 * ALPHA)
        sig_ci = np.percentile(bd, [100 * sig / 2, 100 * (1 - sig / 2)]).tolist()
        eq_ci = np.percentile(bd, [100 * eq / 2, 100 * (1 - eq / 2)]).tolist()
        rows[key] = {"effect": key[0], "source": key[1], "sigma": key[2], "est": est,
                     "ci": sig_ci, "ci_level": 1 - sig, "eq_ci": eq_ci, "eq_ci_level": 1 - eq,
                     "p": float(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean()))),
                     "family": "primary" if prim else "negative_control" if neg else "secondary",
                     "decision": decide(sig_ci, eq_ci)}
    missing = [k for k in PRIMARY if k not in rows]
    if missing:
        raise ValueError(f"primary effects missing from the data: {missing}")
    sec = sorted((k for k in rows if rows[k]["family"] == "secondary"), key=str)
    for k, adj in zip(sec, holm([rows[k]["p"] for k in sec])):
        rows[k]["p_holm"] = adj
    toward = {f"{kind}/{n}": float(full_num[i] / full_den) for i, (kind, n) in enumerate(keys)}
    negs = [rows[k] for k in sorted(rows, key=str) if rows[k]["family"] == "negative_control"]
    calls = {r["decision"] for r in negs}
    verdict = None if not negs else "pass" if calls == {"absent"} else "fail" if calls & {"present", "trivial"} \
        else "inconclusive"
    return {"n_units": len(units), "n_scenes": len({u["scene"] for u in units}), "n_boot": nb, "sesoi": SESOI,
            "interval": "percentile bootstrap over scenes (flat); primary Bonferroni-adjusted over 3",
            "scale": "raw: fraction of the native-B-to-native-A gap; other-donor ceiling reported, not divided by",
            "primary": [rows[k] for k in PRIMARY], "secondary": [rows[k] for k in sec],
            "negative_controls": {"verdict": verdict, "tests": negs, "displacement_vs_floor": displacement(units)},
            "toward": toward, "pole_gap_mean_l2": float(np.sqrt(den).mean()),
            "other_donor_ceiling": {"est": ceil, "ci95": ceil_ci},
            "descriptive": describe(units, keys, full_num, full_den)}


def describe(units, keys, num, den):
    """2x2 main effects / interaction (A's grid), dimension-group and prefix toward, off-axis residual."""
    t = {n: num[i] / den for i, (kind, n) in enumerate(keys) if kind == "own"}
    two = {}
    for n in t:
        m = re.fullmatch(r"(\w+/s[\d.]+)/contentA/encA", n)
        if m:
            aa, ab, ba, bb = (t[f"{m.group(1)}/content{x}/enc{e}"] for x, e in ("AA", "AB", "BA", "BB"))
            two[m.group(1)] = {"main_content": (aa + ab - ba - bb) / 2, "main_instr": (aa + ba - ab - bb) / 2,
                               "interaction": aa - ab - ba + bb}
    diag = {}
    for n in ("real/s0.5/contentA/encB", "real/s0.5/contentB/encA", "gen/s0.5/contentA/encB"):
        chunks = [u["cells"][n] for u in units]
        gap = lambda sl: sum(np.sum((u["a"] - u["b"])[sl] ** 2) for u in units)  # noqa: E731
        d = {g: float(projections(units, chunks, (slice(None), sl)).sum() / gap((slice(None), sl)))
             for g, sl in GROUPS.items()}
        d["prefix"] = float(projections(units, chunks, (slice(0, PREFIX), slice(None))).sum()
                            / gap((slice(0, PREFIX), slice(None))))
        resid = sum(np.sum((c - u["b"] - t[n] * (u["a"] - u["b"])) ** 2) for u, c in zip(units, chunks))
        d["off_axis_residual"] = float(resid / den)
        diag[n] = d
    return {"two_by_two": two, "diagnostics": diag}


def displacement(units):
    """Per edit cell: sum |c_edit - c_unedited|^2 / sum |floor - b|^2 (1 = as large as a video-seed change)."""
    floor = sum(np.sum((u["floor"] - u["b"]) ** 2) for u in units)
    out = {}
    for n in cell_names(units):
        m = re.fullmatch(r"real@(\w+)(/s[\d.]+/content[AB]/encB)", n)
        if m:
            out[n] = float(sum(np.sum((u["cells"][n] - u["cells"]["real" + m.group(2)]) ** 2) for u in units) / floor)
    return out


def main():
    run, out, nb = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    res = analyze(load(run), nb)
    out.write_text(json.dumps(res, indent=1))
    for r in res["primary"]:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
