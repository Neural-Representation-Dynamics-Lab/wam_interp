"""VLM gate, goal correspondence and buckets.

ms holds VLM margins: g_{imag,real,rt} [C, U] on each chunk's last frame, g_real0 [C, U] on the real t0 frame
(persistence null, A1), h_{imag,real,rt} [M, H] on label frames hold_ck [M, 2], goal_t [C] = steps labeled.
"""
import numpy as np

from . import stats
from .traj import holding
from .vlm import hold_units, units

BA_MIN, FPR_MAX, MIN_NEG, MIN_FAIL = 0.85, 0.02, 50, 60


def actual(ep, ms):
    """[C, U] actual value of each goal unit at the step its chunk-end label depicts (V10: asserted equal)."""
    if not np.array_equal(ms["goal_t"], ep.it[:, -1]):
        raise ValueError(f"{ep.stem}: goal labels and predicates are not at the same env step")
    return np.stack([ep.pred[ms["goal_t"]][:, cols].all(1) for _, cols in units(ep)], 1)


def gate_pairs(ep, ms):
    """(type, source, VLM labels, truth) on executed (real) and round-trip (rt) frames."""
    truth = actual(ep, ms)
    for u, (entry, _) in enumerate(units(ep)):
        for src in ("real", "rt"):
            yield entry[0], src, ms[f"g_{src}"][:, u] > 0, truth[:, u]
    ts = ep.it[ms["hold_ck"][:, 0], ms["hold_ck"][:, 1]]
    for u, (entry, objs) in enumerate(hold_units(ep)):
        for src in ("real", "rt"):
            yield entry[0], src, ms[f"h_{src}"][:, u] > 0, holding(ep, objs)[ts]


def vlm_gate(eps, ms):
    """G-vlm per type (= question text): balanced accuracy >= BA_MIN and false-positive rate <= FPR_MAX on real and
    on rt frames. With < MIN_NEG negatives the FPR gate is "insufficient": reported, and the type is not dropped."""
    pool = {}
    for e in eps:
        for q, src, lab, truth in gate_pairs(e, ms[e.stem]):
            pool.setdefault(q, {}).setdefault(src, []).append((lab, truth))
    out = {}
    for q, by in pool.items():
        out[q] = {}
        for src, pairs in by.items():
            lab, truth = (np.concatenate(x) for x in zip(*pairs))
            r = {"n": len(truth), "n_pos": int(truth.sum()), "n_neg": int((~truth).sum())}
            if truth.all() or not truth.any():
                r.update(ba=None, fpr=None, fpr_gate=None, ok=False, reason="truth has one class")
            else:
                ba, fpr = stats.balanced(lab, truth)
                gate = "insufficient" if r["n_neg"] < MIN_NEG else fpr <= FPR_MAX
                r.update(ba=ba, fpr=fpr, fpr_gate=gate, ok=ba >= BA_MIN and gate is not False)
            out[q][src] = r
        out[q]["pass"] = all(out[q][s]["ok"] for s in ("real", "rt"))
    return out


def goal(eps, ms, keep):
    """Per kept type: 2x2 of imagined and persistence labels vs actual at chunk end, on all chunks and on chunks
    where the actual unit flips inside the chunk. Plus per-episode agreement, imagined minus persistence."""
    rows, diff, diff_flip = {}, [], []
    for e in eps:
        m, end = ms[e.stem], actual(e, ms[e.stem])
        start = np.stack([e.pred[e.t0][:, cols].all(1) for _, cols in units(e)], 1)  # [C, U] actual at t0
        agree = []
        for u, (entry, _) in enumerate(units(e)):
            if entry[0] not in keep[e.stem]:
                continue
            im, per, flip = m["g_imag"][:, u] > 0, m["g_real0"][:, u] > 0, start[:, u] != end[:, u]
            rows.setdefault(entry[0], []).append((im, per, end[:, u], flip))
            agree.append(np.stack([im == end[:, u], per == end[:, u], flip], 1))  # [C, 3]
        if agree:
            a = np.concatenate(agree)
            diff.append((e, a[:, 0].mean() - a[:, 1].mean()))
            if a[:, 2].any():
                diff_flip.append((e, a[a[:, 2], 0].mean() - a[a[:, 2], 1].mean()))
    types = {}
    for q, r in rows.items():
        im, per, truth, flip = (np.concatenate(x) for x in zip(*r))
        types[q] = {"imag": stats.table(im, truth), "persist": stats.table(per, truth),
                    "imag_flip": stats.table(im[flip], truth[flip]), "persist_flip": stats.table(per[flip], truth[flip])}
    return {"types": types, "agree_imag_minus_persist": _boot(diff), "agree_imag_minus_persist_flip": _boot(diff_flip)}


def _boot(pairs):
    if not pairs:
        return None
    eps, vals = zip(*pairs)
    return stats.boot(vals, [e.cluster for e in eps], [e.task for e in eps])


def truncation(eps):
    """A3: per task, the 95th percentile of successful episodes' lengths."""
    out = {}
    for task in sorted({e.task for e in eps}):
        lens = [e.T for e in eps if e.task == task and e.success]
        if not lens:
            raise ValueError(f"task {task}: no successful episode to set the failure truncation")
        out[task] = float(np.percentile(lens, 95))
    return out


def chunk_goal(ep, ms, keep, src):
    """[C] all kept goal units judged true on src frames at chunk end; and [C] all kept units actually true."""
    us = [u for u, (entry, _) in enumerate(units(ep)) if entry[0] in keep]
    return (ms[f"g_{src}"][:, us] > 0).all(1), actual(ep, ms)[:, us].all(1)


def bucket_rows(eps, ms, keep, cut):
    """Per episode: A3 primary rates (non-terminal chunks, imagined / real-frame all-true while actual false), the
    timing-tolerant rates (actual also false at the next chunk end) and the secondary any-chunk labels, after
    truncating failures at the task cut. Episodes with no kept unit skipped."""
    out, skipped = [], []
    for e in eps:
        k = keep[e.stem]
        if not any(entry[0] in k for entry, _ in units(e)):
            skipped.append(e.stem)
            continue
        im, act = chunk_goal(e, ms[e.stem], k, "imag")
        real, _ = chunk_goal(e, ms[e.stem], k, "real")
        inside = e.success | (e.it[:, -1] <= cut[e.task])  # [C]
        prim = inside & (np.arange(len(e.t0)) < len(e.t0) - 1)
        late = ~act & np.r_[~act[1:], True]  # [C] actual false at this and the next chunk end (used on prim only)
        rate = lambda x: float(x[prim].mean()) if prim.any() else None
        out.append({"ep": e, "n_chunks": int(prim.sum()), "rate_imag": rate(im & ~act), "rate_real": rate(real & ~act),
                    "rate_imag_tol": rate(im & late), "rate_real_tol": rate(real & late),
                    "any_imag": bool(im[inside].any()), "any_real": bool(real[inside].any())})
    return out, skipped


def counts(rows, label):
    """Four counts: goal label (1/0) x env success (1/0)."""
    c = {f"goal{g}_success{s}": 0 for g in (1, 0) for s in (1, 0)}
    for r in rows:
        c[f"goal{int(r[label])}_success{int(r['ep'].success)}"] += 1
    return c
