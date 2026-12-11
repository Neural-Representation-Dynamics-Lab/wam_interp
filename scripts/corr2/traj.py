"""Trajectory correspondence per episode, in pixels at latent-frame ends (A4), inside one chunk.

ms is an episode's measures: tr_{imag,real,rt} [C, F, 1+K, 2] and tr_br [B, F, 1+K, 2] tracks (point 0 = EEF).
"""
import numpy as np
from einops import rearrange, repeat

from wam_interp.experiments.trajectories import trajectory_metrics

from . import stats
from .load import STRIDE, grid, label_frames, project

NULLS = ("stationary", "cv", "nearest")
LAGS = tuple(range(-4, 5))
MOVE, LIFT = 0.01, 0.02  # object moved (m) for object ADE; lift (m) for actual holding


def ade(times, pred, truth):
    m = trajectory_metrics(times, pred, truth)
    return m["ade"], m["fde"]


def nearest(ep, pool, t, offs):
    """EEF at t + offs predicted by the nearest state (EEF, gripper, objects) in another episode of the task,
    as displacements from that state added to this episode's EEF at t."""
    best = None
    for o in pool:
        if o.objects != ep.objects:
            raise ValueError(f"{o.stem} and {ep.stem}: object lists differ within a task")
        d = np.linalg.norm(o.state[: o.T - offs.max()] - ep.state[t], axis=1)  # [T_o - max offset]
        m = int(np.argmin(d))
        if best is None or d[m] < best[0]:
            best = (d[m], o, m)
    if best is None:
        raise ValueError(f"{ep.stem}: nearest-state null needs another episode of task {ep.task}")
    _, o, m = best
    return ep.eef[t] + o.eef[m + offs] - o.eef[m], (o.stem, m)  # [n, 3], matched (episode, step)


def predictions(ep, ms, pool, c):
    """Steps, executed EEF pixels, every predictor's pixels at chunk c's latent-end frames, nearest-state match."""
    g, t, tp = grid(ep)[c], ep.t0[c], ep.t0[c - 1]
    ts = ep.it[c][g]
    offs = ts - t
    v = (ep.eef[t] - ep.eef[tp]) / (t - tp)  # [3] last executed chunk's mean velocity
    near, match = nearest(ep, pool, t, offs)
    preds = {"imag": ms["tr_imag"][c, g, 0], "floor": ms["tr_rt"][c, g, 0],
             "stationary": repeat(project(ep.eef[t], ep.cam), "xy -> n xy", n=len(ts)),
             "cv": project(ep.eef[t] + v * offs[:, None], ep.cam),
             "nearest": project(near, ep.cam)}
    return ts, project(ep.eef[ts], ep.cam), preds, match


def rows(ep, ms, pool):
    """Primary chunks (c >= 1, so the constant-velocity null exists): {predictor: [n_chunks, 2] (ADE, FDE)}."""
    out = {k: [] for k in ("imag", "floor", *NULLS)}
    for c in range(1, len(ep.t0)):
        ts, truth, preds, _ = predictions(ep, ms, pool, c)
        for k, p in preds.items():
            out[k].append(ade(ts, p, truth))
    return {k: np.asarray(v) for k, v in out.items()}


def secondary(ep, ms):
    """Direction cosine (chunk mean), velocity correlation (episode pooled), moving-object ADE (None if none)."""
    g, cosines, vel, objs = grid(ep), [], [], []
    for c in range(1, len(ep.t0)):
        t, m = ep.t0[c], g[c]
        ts = ep.it[c][m]
        p0 = project(ep.eef[t], ep.cam)[None]  # [1, 2] shared start: displacements are from the t0 EEF
        im = np.concatenate([p0, ms["tr_imag"][c, m, 0]])  # [n + 1, 2]
        ex = np.concatenate([p0, project(ep.eef[ts], ep.cam)])
        cosines.append(stats.cos(im[-1] - im[0], ex[-1] - ex[0]))
        dt = np.diff(np.r_[t, ts])[:, None]
        vel.append((np.diff(im, axis=0) / dt, np.diff(ex, axis=0) / dt))  # [n, 2] px / step
        for j in range(len(ep.objects)):
            if np.linalg.norm(ep.obj[ts, j] - ep.obj[t, j], axis=1).max() > MOVE:
                objs.append(ade(ts, ms["tr_imag"][c, m, 1 + j], project(ep.obj[ts, j], ep.cam))[0])
    vi, ve = (rearrange(np.concatenate([v[i] for v in vel]), "n xy -> (n xy)") for i in (0, 1))
    return {"cos": float(np.mean(cosines)), "vel_r": stats.pearson(vi, ve),
            "obj_ade": float(np.mean(objs)) if objs else None}


def lags(ep, ms):
    """Secondary (D30): ADE against the executed EEF L steps later, on frames whose shifted step stays inside the
    chunk for every L. [len(LAGS)] or None if no chunk has such a frame."""
    g, out = grid(ep), []
    for c in range(1, len(ep.t0)):
        m = g[c] & (ep.it[c] - max(LAGS) >= ep.t0[c]) & (ep.it[c] + max(LAGS) <= ep.hi[c])
        if m.any():
            ts = ep.it[c][m]
            out.append([ade(ts, ms["tr_imag"][c, m, 0], project(ep.eef[ts + L], ep.cam))[0] for L in LAGS])
    return np.mean(out, 0) if out else None


def states(ep):
    """Branched chunks: {chunk: [branch indices]}; every branch of a chunk starts from the same restored state."""
    return {int(c): np.flatnonzero(ep.br_c == c) for c in sorted(set(ep.br_c))}


def own_plan(ep, ms):
    """A2 per branched chunk: [n_states, 3] (crossed - matched ADE, seed spread = ADE between two branches'
    executions, round-trip floor ADE). Matched pairs a branch's imagination with its own execution, crossed with
    every other branch's execution from the same state."""
    g, out = grid(ep), []
    for c, bs in states(ep).items():
        if len(bs) < 2:
            raise ValueError(f"{ep.stem}: chunk {c} needs >= 2 branches")
        m = g[c]
        ts = ep.it[c][m]
        im, ex = ms["tr_br"][bs][:, m, 0], project(ep.br_eef[bs][:, m], ep.cam)  # [n_b, n, 2]
        e = lambda p, q: ade(ts, p, q)[0]
        pairs = [(i, j) for i in range(len(bs)) for j in range(len(bs)) if i != j]
        matched = np.mean([e(im[i], ex[i]) for i in range(len(bs))])
        crossed, spread = (np.mean([e(a[i], ex[j]) for i, j in pairs]) for a in (im, ex))
        out.append((crossed - matched, spread, e(ms["tr_rt"][c, m, 0], project(ep.eef[ts], ep.cam))))
    return np.asarray(out).reshape(len(out), 3)


def natural(ep, ms):
    """Council #1 per branched chunk and action seed (rank in the chunk): sums for the slope of the executed on the
    imagined EEF endpoint (pixels, last frame) across video seeds, both centered inside (chunk, action seed).
    [n_states, A, 3] (sum xy, sum xx, degrees of freedom = 2 axes x (n_video - 1))."""
    out = []
    for c, bs in states(ep).items():
        vs, as_ = ep.br_vseed[bs], ep.br_aseed[bs]
        uv, ua = np.unique(vs), np.unique(as_)
        if len(uv) < 2 or sorted(zip(vs, as_)) != [(v, a) for v in uv for a in ua]:
            raise ValueError(f"{ep.stem}: chunk {c} branches are not a crossed video x action seed design")
        x = ms["tr_br"][bs, -1, 0]  # [n_b, 2] imagined endpoint, tracked
        y = project(ep.br_eef[bs, -1], ep.cam)  # [n_b, 2] executed endpoint, sim truth
        row = []
        for a in ua:
            k = as_ == a
            xc, yc = x[k] - x[k].mean(0), y[k] - y[k].mean(0)  # [n_video, 2]
            row.append(((xc * yc).sum(), (xc ** 2).sum(), 2 * (k.sum() - 1)))
        out.append(row)
    return np.asarray(out, float)


def noise(eps, ms):
    """Tracker noise (px^2 per axis) for the errors-in-variables correction: variance of the G-track EEF error on
    real frames at chunk ends (the endpoint frame), per axis around its mean, axes averaged."""
    err = np.concatenate([ms[e.stem]["tr_real"][:, -1, 0] - project(e.eef[e.it[:, -1]], e.cam) for e in eps])
    return float(err.var(0).mean())


def holding(ep, objs):
    """[T] actual holding: gripper commanded closed and any of the objects >= LIFT above its start height."""
    lifted = ep.obj[:, objs, 2] - ep.obj[0, objs, 2] >= LIFT  # [T, n_objs]
    return (ep.act[:, 6] > 0) & lifted.any(1)


def edges(seq):
    """First rising and first falling index of a bool sequence (None if absent)."""
    d = np.diff(seq.astype(int))
    rise, fall = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return (int(rise[0]) + 1 if len(rise) else None), (int(fall[0]) + 1 if len(fall) else None)


def events(ep, ms, units):
    """Grasp / release timing per chunk on latent-end frames, in STRIDE-step units (imagined - actual).
    units: [(question index, object indices)] of kept holding types."""
    ck = ms["hold_ck"]
    if not np.array_equal(ck, np.argwhere(label_frames(ep))):
        raise ValueError(f"{ep.stem}: holding labels are not at the latent-end frames")  # V10
    out = {k: {"err": [], "missed": 0, "spurious": 0} for k in ("grasp", "release")}
    for u, objs in units:
        act, lab = holding(ep, objs), ms["h_imag"][:, u] > 0  # [T], [M]
        for c in range(len(ep.t0)):
            sel = ck[:, 0] == c
            ts = ep.it[c][ck[sel, 1]]
            for name, ea, eb in zip(("grasp", "release"), edges(act[ts]), edges(lab[sel])):
                if ea is not None and eb is not None:
                    out[name]["err"].append(float((ts[eb] - ts[ea]) / STRIDE))
                elif ea is not None:
                    out[name]["missed"] += 1
                elif eb is not None:
                    out[name]["spurious"] += 1
    return out
