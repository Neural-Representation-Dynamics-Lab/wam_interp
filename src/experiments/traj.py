"""Imagined vs actual end-effector trajectories in closed-loop LIBERO.

``TrajRecorder`` hooks into ``FutureControlAdapter``. At every replan it keeps the
one-step imagined future (x0 latents) and three controls: a sibling video seed's
imagination, the chunk with future tokens hidden from the action expert, and a
chunk from another action seed on the same cache. At every env step it keeps the
EEF state, and every ``stride`` steps the model-resolution frame. Each episode is
one NPZ with VAE latents of the real frames in sliding windows.

``analyze`` fits linear probes on real latents and applies them unchanged to the
imagined ones; a linear readout of a conditional-mean latent is the mean readout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from einops import rearrange

SIGMAS = (0.5, 0.7, 0.9, 1.0)      # blur calibration: real future injected at these noise levels
DSIGMAS = (0.2, 0.5)               # probe check: another episode's real future injected at these noise levels
SHIFTS = (-2, -1, 0, 1, 2)         # time shifts tested, in frames (x stride env steps)


SWAP_KEYS = ("swap", "don", "lswap", "ldon", "don_s", "dcal", "don_eef", "cx0", "ccmd")   # optional per-replan arrays


def _future(x0) -> np.ndarray:
    return x0[0, :, 1:].float().numpy().astype(np.float16)          # [1, C, F, h, w] -> [C, F-1, h, w]


class TrajRecorder:
    """``swap_prompt`` turns on three recorded, never executed, tests at every replan (same seeds throughout):

    * ``swap``/``don``: chunk with the future-token K/V (condition layers) of a video pass given another
      task's instruction on the same observation (same scene, other plan), and that pass's x0;
    * ``lswap``/``ldon``: the same with the previous episode's observation at this step (same task, other layout);
    * ``dcal``: x0 with the previous episode's real future at this step injected at ``DSIGMAS`` (does the probe
      readout move to where that arm actually went?).
    """

    def __init__(self, runner, frame_fn: Callable, decode: Callable, out_dir: Path, *, stride: int,
                 sib_offset: int, alt_offset: int, swap_prompt: str | None):
        self.runner, self.frame_fn, self.decode = runner, frame_fn, decode
        self.out_dir, self.stride = Path(out_dir), int(stride)
        self.sib_offset, self.alt_offset, self.swap_prompt = int(sib_offset), int(alt_offset), swap_prompt
        self.cond = tuple(int(i) for i in runner.condition_layers)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episode, self.ep = -1, None
        self.prev = None                                                 # previous episode: prepared, real, eef

    def begin(self, observation):
        self.flush()
        self.episode += 1
        self.ep = {"eef": [], "grip": [], "frames": [], "reps": []}
        self.step(observation)

    def step(self, observation):
        ep = self.ep
        ep["eef"].append(np.asarray(observation.state["eef_position"], np.float32))
        ep["grip"].append(np.asarray(observation.state["gripper_position"], np.float32))
        if (len(ep["eef"]) - 1) % self.stride == 0:
            ep["frames"].append(self.frame_fn(observation))

    def replan(self, prepared, seed: int, out, clean):
        """``clean``: the unshifted observation under a camera shift (its x0 and chunk are recorded), else None."""
        from wam_interp.experiments.fasterwam_future import VideoSource
        from wam_interp.models.fasterwam.kv_cache import KVIntervention, interpolate_cache, knockout_masks

        r, t, tpf = self.runner, len(self.ep["eef"]) - 1, out.tokens_per_frame
        if t % self.stride:
            raise ValueError(f"replan at step {t} is off the {self.stride}-step frame grid")
        hide = lambda m, v: knockout_masks(m, video_seq_len=v, tokens=slice(tpf, v), layers=self.cond)  # noqa: E731
        sib = r.video(prepared, VideoSource(seed=seed + self.sib_offset), action_seed=seed, want_x0=True)["x0"]
        ko = r.run(prepared, seed=seed, cache_override=out.cache, mask_transform=hide).actions
        alt = r.run(prepared, seed=seed + self.alt_offset, cache_override=out.cache).actions
        if clean is not None:
            c = r.run(clean, seed=seed, want_x0=True)
            rep_clean = {"cx0": _future(c.x0), "ccmd": self.decode(c.actions)}
        swapping = self.swap_prompt is not None
        rep = {"t": t, "prepared": prepared if t == 0 or swapping else None, "seed": seed, "x0": _future(out.x0),
               "sib": _future(sib), "cmd": self.decode(out.actions), "ko": self.decode(ko), "alt": self.decode(alt)}
        if clean is not None:
            rep |= rep_clean

        def swap(video_obs, source):
            don = r.video(video_obs, source, action_seed=seed, want_x0=True)
            cache = interpolate_cache(out.cache, don["cache"], KVIntervention(self.cond, "kv", 1.0, "future"),
                                      first_frame_tokens=tpf)
            return self.decode(r.run(prepared, seed=seed, cache_override=cache).actions), _future(don["x0"])

        if swapping:
            rep["swap"], rep["don"] = swap(prepared, VideoSource(prompt=self.swap_prompt))
            donor = None if self.prev is None else self.prev["prepared"].get(t)
            if donor is None:
                rep["lswap"], rep["ldon"] = np.full_like(rep["cmd"], np.nan), np.full_like(rep["x0"], np.nan)
                rep["don_s"] = np.full(3, np.nan, np.float32)
            else:
                rep["lswap"], rep["ldon"] = swap(donor, VideoSource())
                rep["don_s"] = self.prev["eef"][t]
        self.ep["reps"].append(rep)

    def flush(self):
        from wam_interp.experiments.fasterwam_future import VideoSource

        ep, self.ep = self.ep, None
        if ep is None or not ep["reps"]:
            return
        r, n, reps = self.runner, self.runner.num_video_frames, ep["reps"]
        frames = np.stack(ep["frames"])                                        # [N, H, W, 3] at steps 0, s, 2s, ...
        real = [r.encode_frames(frames[j:j + n]) for j in range(len(frames) - n + 1)]   # each [1, C, F, h, w]
        c, f, h, w = reps[0]["x0"].shape
        calib = [_future(r.video(reps[0]["prepared"], VideoSource(future_x0=real[0][:, :, 1:], sigma=s),
                                 action_seed=reps[0]["seed"], want_x0=True)["x0"]) for s in SIGMAS] if real else []
        arrays = dict(
            eef=np.stack(ep["eef"]), grip=np.stack(ep["grip"]), stride=self.stride, vframes=n,
            t=np.array([p["t"] for p in reps]), x0=np.stack([p["x0"] for p in reps]),
            sib=np.stack([p["sib"] for p in reps]), cmd=np.stack([p["cmd"] for p in reps]),
            ko=np.stack([p["ko"] for p in reps]), alt=np.stack([p["alt"] for p in reps]),
            real=np.stack([x[0].numpy() for x in real]).astype(np.float16) if real
            else np.zeros((0, c, f + 1, h, w), np.float16),
            sigmas=np.array(SIGMAS), calib=np.stack(calib) if calib else np.zeros((0, c, f, h, w), np.float16))
        if "cx0" in reps[0]:
            arrays |= {k: np.stack([p[k] for p in reps]) for k in ("cx0", "ccmd")}
        if self.swap_prompt is not None:
            arrays |= {k: np.stack([p[k] for p in reps]) for k in ("swap", "don", "lswap", "ldon", "don_s")}
            dcal = np.full((len(reps), len(DSIGMAS), c, f, h, w), np.nan, np.float16)
            don_eef = np.full((len(reps), n - 1, 3), np.nan, np.float32)    # previous episode's EEF at t + offsets
            for i, p in enumerate(reps):
                j = p["t"] // self.stride
                if self.prev is not None and j < len(self.prev["real"]):
                    fut = self.prev["real"][j][:, :, 1:]
                    dcal[i] = np.stack([_future(r.video(p["prepared"], VideoSource(future_x0=fut, sigma=sg),
                                                        action_seed=p["seed"], want_x0=True)["x0"]) for sg in DSIGMAS])
                    don_eef[i] = self.prev["eef"][p["t"] + self.stride * np.arange(1, n)]
            arrays |= {"dcal": dcal, "don_eef": don_eef, "dsigmas": np.array(DSIGMAS)}
            self.prev = {"prepared": {p["t"]: p["prepared"] for p in reps}, "real": real, "eef": arrays["eef"]}
        np.savez(self.out_dir / f"ep{self.episode:03d}.npz", **arrays)


# ---------------------------------------------------------------------------
# Analysis (numpy only)


def load_episodes(root: Path) -> list[dict]:
    """Every episode under ``root``: .../<suite>-t<task>/<condition>/traj/ep*.npz."""
    eps = []
    for path in sorted(Path(root).rglob("traj/ep*.npz")):
        with np.load(path) as d:
            eps.append({k: d[k] for k in d.files} | {"task": path.parents[2].name,
                                                      "id": f"{path.parents[2].name}/{path.stem}"})
    return eps


def ridge(x, y):
    """Dual-form ridge on centered features; x [N, D], y [N, K] -> predict(z [M, D], lam) -> [M, K].

    No per-feature scaling: it amplifies low-variance latent dims, where imagined latents leave the real ones.
    """
    mu, ym = x.mean(0), y.mean(0)
    xs = x - mu
    evals, evecs = np.linalg.eigh((xs @ xs.T).astype(np.float64))      # [N], [N, N]
    proj = evecs.T @ (y - ym)                                           # [N, K]

    def predict(z, lam):
        alpha = evecs @ (proj / (evals + lam)[:, None])                 # [N, K]
        return (z - mu) @ (xs.T @ alpha) + ym
    return predict


def cross_fit(x, y, fold, queries: dict, lams):
    """Fit outside each fold, predict that fold's rows and queries {name: (z, fold)}; lambda by held-out row MSE."""
    rows = {lam: np.zeros(y.shape) for lam in lams}
    out = {lam: {k: np.zeros((len(z), y.shape[1])) for k, (z, _) in queries.items()} for lam in lams}
    for f in np.unique(fold):
        predict = ridge(x[fold != f], y[fold != f])
        for lam in lams:
            rows[lam][fold == f] = predict(x[fold == f], lam)
            for k, (z, zf) in queries.items():
                if (zf == f).any():
                    out[lam][k][zf == f] = predict(z[zf == f], lam)
    best = min(lams, key=lambda lam: float(np.mean((rows[lam] - y) ** 2)))
    return best, rows[best], out[best]


def _flat(a):
    return rearrange(a.astype(np.float32), "n c h w -> n (c h w)")


def task_mean(x, task, t, fold):
    """Mean of x [M, ...] over other folds' chunks of the same task at the same step (NaN if none)."""
    out = np.full(x.shape, np.nan)
    for i in range(len(x)):
        same = (task == task[i]) & (t == t[i]) & (fold != fold[i])
        if same.any():
            out[i] = x[same].mean(0)
    return out


def partners(task, t, rng):
    """Index of another chunk with the same task and step (a random cyclic derangement per group); -1 if alone."""
    p = np.full(len(task), -1)
    groups: dict = {}
    for i, key in enumerate(zip(task, t)):
        groups.setdefault(key, []).append(i)
    for g in groups.values():
        if len(g) > 1:
            o = rng.permutation(g)
            p[o] = np.roll(o, -1)
    return p


def analyze(eps: list[dict], n_folds: int, lams_rel) -> dict:
    """Cross-fitted probe readouts for every chunk whose full real future was recorded."""
    tasks = sorted({e["task"] for e in eps})
    W, C = [], []                                                        # windows (probe rows), chunks
    for i, e in enumerate(eps):
        s, n = int(e["stride"]), int(e["vframes"])
        offs = s * np.arange(1, n)                                       # [n-1] env steps ahead of each frame
        eef, wid = e["eef"], e["grip"][:, 0] - e["grip"][:, 1]           # [T+1, 3], [T+1]
        base = len(W)
        for j in range(len(e["real"])):
            t = j * s
            W.append({"ep": i, "task": tasks.index(e["task"]), "lat": e["real"][j], "eef": eef[t + offs],
                      "wid": wid[t + offs], "s_eef": eef[t], "s_wid": wid[t]})
        for r, t in enumerate(e["t"]):
            if t // s >= len(e["real"]):
                continue
            shift = np.full((len(SHIFTS), n - 1, 3), np.nan)             # actual displacement at offs + d*s
            for a, d in enumerate(SHIFTS):
                ok = (t + offs + d * s >= 0) & (t + offs + d * s < len(eef))
                shift[a, ok] = eef[t + offs[ok] + d * s] - eef[t]
            C.append({"ep": i, "row": base + t // s, "t": int(t), "img": e["x0"][r], "sib": e["sib"][r],
                      "cmd": e["cmd"][r], "ko": e["ko"][r], "alt": e["alt"][r], "shift": shift,
                      "cal": e["calib"] if (r == 0 and t == 0 and len(e["calib"])) else None,
                      **{k: e[k][r] for k in SWAP_KEYS if k in e}})
    if not C:
        raise ValueError("no chunk has a full recorded real future")
    ep_fold = np.arange(len(eps)) % n_folds
    w_ep = np.array([w["ep"] for w in W])
    c_ep = np.array([c["ep"] for c in C])
    w_fold, c_fold = ep_fold[w_ep], ep_fold[c_ep]
    lat = np.stack([w["lat"] for w in W])                                # [Nw, C, F, h, w]
    n_lat = lat.shape[2]
    per = (eps[0]["vframes"] - 1) // (n_lat - 1)                         # video frames per future latent
    cal_idx = np.array([k for k, c in enumerate(C) if c["cal"] is not None])
    sigmas = eps[0]["sigmas"]
    lams = [float(l) * lat[0, :, 0].size for l in lams_rel]

    swapped = "don" in C[0]
    dsig = eps[0]["dsigmas"] if swapped else ()
    shifted = "cx0" in C[0]
    readouts = ("img", "sib", "real") + (("don", "ldon") if swapped else ()) + (("cln",) if shifted else ())
    probe = {k: [] for k in readouts} | {f"cal{s:g}": [] for s in sigmas} | {f"dcal{s:g}": [] for s in dsig}
    r2 = []
    for k in range(1, n_lat):
        cols = slice((k - 1) * per, k * per)
        y = np.concatenate([rearrange(np.stack([w["eef"][cols] for w in W]), "n f d -> n (f d)"),
                            np.stack([w["wid"][cols] for w in W])], axis=1)          # [Nw, per*3 + per]
        q = {"img": (_flat(np.stack([c["img"][:, k - 1] for c in C])), c_fold),
             "sib": (_flat(np.stack([c["sib"][:, k - 1] for c in C])), c_fold)}
        if shifted:
            q["cln"] = (_flat(np.stack([c["cx0"][:, k - 1] for c in C])), c_fold)
        if swapped:
            for name in ("don", "ldon"):
                q[name] = (_flat(np.stack([c[name][:, k - 1] for c in C])), c_fold)
            for a, sg in enumerate(dsig):
                q[f"dcal{sg:g}"] = (_flat(np.stack([c["dcal"][a][:, k - 1] for c in C])), c_fold)
        for a, s in enumerate(sigmas):
            q[f"cal{s:g}"] = (_flat(np.stack([C[i]["cal"][a][:, k - 1] for i in cal_idx])), c_fold[cal_idx]) \
                if len(cal_idx) else (np.zeros((0, lat[0, :, 0].size), np.float32), np.zeros(0, int))
        _, rows, out = cross_fit(_flat(lat[:, :, k]), y, w_fold, q, lams)
        r2.append(float(1 - ((rows - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()))
        crow = np.array([c["row"] for c in C])
        for name, pred in [("real", rows[crow])] + list(out.items()):
            probe[name].append(pred)

    def split(preds, m):
        p = np.stack(preds, axis=1)                                      # [m, F-1, per*4]
        xyz = rearrange(p[:, :, :per * 3], "m k (f d) -> m (k f) d", d=3)
        return xyz, rearrange(p[:, :, per * 3:], "m k f -> m (k f)")

    crow = np.array([c["row"] for c in C])
    s_eef = np.stack([w["s_eef"] for w in W])[crow]                      # [M, 3]
    s_wid = np.stack([w["s_wid"] for w in W])[crow]
    act = np.stack([w["eef"] for w in W])[crow] - s_eef[:, None]         # [M, n-1, 3]
    act_wid = np.stack([w["wid"] for w in W])[crow] - s_wid[:, None]
    res = {"ep": c_ep, "fold": c_fold, "t": np.array([c["t"] for c in C]), "act": act, "act_wid": act_wid,
           "offs": eps[0]["stride"] * np.arange(1, eps[0]["vframes"]), "probe_r2": r2,
           "shift": np.stack([c["shift"] for c in C]), "episodes": [e["id"] for e in eps],
           "task": np.array([W[c["row"]]["task"] for c in C]), "s_eef": s_eef, "s_wid": s_wid}
    for name in readouts:
        xyz, wid = split(probe[name], len(C))
        res[name], res[f"{name}_wid"] = xyz - s_eef[:, None], wid - s_wid[:, None]
    res["cal"] = np.stack([split(probe[f"cal{s:g}"], len(cal_idx))[0] - s_eef[cal_idx, None] for s in sigmas]) \
        if len(cal_idx) else np.zeros((len(sigmas), 0) + act.shape[1:])
    res["cal_idx"], res["sigmas"] = cal_idx, sigmas
    if swapped:
        don_s = np.stack([c["don_s"] for c in C])                        # previous episode's EEF at t, [M, 3]
        res["ldon"] = res["ldon"] + (s_eef - don_s)[:, None]             # displacement from the donor's own EEF
        res["dcal"] = np.stack([split(probe[f"dcal{sg:g}"], len(C))[0] for sg in dsig])   # absolute, [S, M, n-1, 3]
        res["don_eef"], res["dsigmas"] = np.stack([c["don_eef"] for c in C]), np.asarray(dsig)

    # Current-only forecaster: current-frame latent + EEF state + task -> future displacement.
    onehot = np.eye(len(tasks))[[w["task"] for w in W]]
    feats = np.concatenate([_flat(lat[:, :, 0]), np.stack([w["s_eef"] for w in W]),
                            np.array([[w["s_wid"]] for w in W]), onehot], axis=1)
    sd = feats.std(0)
    feats = (feats - feats.mean(0)) / np.where(sd > 0, sd, 1.0)          # z-score: latents, metres and one-hots
    target = np.concatenate([rearrange(np.stack([w["eef"] - w["s_eef"] for w in W]), "n f d -> n (f d)"),
                             np.stack([w["wid"] - w["s_wid"] for w in W])], axis=1)
    _, fc, _ = cross_fit(feats, target, w_fold, {}, lams)
    nf = act.shape[1]
    res["fc"] = rearrange(fc[crow, :nf * 3], "m (f d) -> m f d", d=3)

    res["task_mean"] = task_mean(act, res["task"], res["t"], c_fold)
    res["task_mean_wid"] = task_mean(act_wid, res["task"], res["t"], c_fold)
    # Nearest state: displacement of the other-fold chunk of the same task and step whose EEF/gripper is closest.
    state = np.concatenate([s_eef, s_wid[:, None]], axis=1)
    near = np.full(act.shape, np.nan)
    for i in range(len(C)):
        same = np.flatnonzero((res["task"] == res["task"][i]) & (res["t"] == res["t"][i]) & (c_fold != c_fold[i]))
        if len(same):
            near[i] = act[same[np.argmin(np.linalg.norm(state[same] - state[i], axis=1))]]
    res["nearest"] = near
    # Constant velocity: EEF velocity over the last frame interval, extrapolated (NaN at t = 0).
    s = int(eps[0]["stride"])
    prev = np.stack([eps[c["ep"]]["eef"][c["t"] - s] if c["t"] >= s else np.full(3, np.nan) for c in C])
    res["velocity"] = (s_eef - prev)[:, None] * (res["offs"] / s)[None, :, None]

    # Commanded path: cumulative decoded position deltas at the frame steps (controller units).
    for name in ("cmd", "ko", "alt") + (("swap", "lswap") if swapped else ()) + (("ccmd",) if shifted else ()):
        a = np.stack([c[name] for c in C])                               # [M, T_chunk, 7]
        res[name] = np.cumsum(a[:, :, :3], axis=1)[:, res["offs"] - 1]
    return res


# ---------------------------------------------------------------------------
# Summary statistics


def boot(fn, ep, n: int, seed: int):
    """fn(index array) -> float; estimate and 95% CI resampling whole episodes."""
    groups = [np.flatnonzero(ep == e) for e in np.unique(ep)]
    rng = np.random.default_rng(seed)
    stats = [fn(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    lo, hi = np.nanquantile(stats, [0.025, 0.975])
    return float(fn(np.arange(len(ep)))), float(lo), float(hi)


def _cos(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    out = (a * b).sum(-1) / np.maximum(na * nb, 1e-12)
    return np.where((na > 1e-9) & (nb > 1e-9), out, np.nan)


def _corr(a, b):
    a, b = a.ravel() - np.nanmean(a), b.ravel() - np.nanmean(b)
    ok = np.isfinite(a) & np.isfinite(b)
    return float((a[ok] * b[ok]).sum() / np.sqrt((a[ok] ** 2).sum() * (b[ok] ** 2).sum()))


PREDICTORS = ("img", "sib", "fc", "velocity", "nearest", "task_mean", "persistence", "real")


def _resid(a, z):
    """Columns of a [M, K] minus their OLS fit on [1, z] (z [M, J]); rows with a NaN stay NaN."""
    ok = np.isfinite(a).all(1) & np.isfinite(z).all(1)
    x = np.concatenate([np.ones((int(ok.sum()), 1)), z[ok]], axis=1)
    out = np.full(a.shape, np.nan)
    out[ok] = a[ok] - x @ np.linalg.lstsq(x, a[ok], rcond=None)[0]
    return out


def departure_corr(a, p, base, ep, perms, n_boot: int) -> dict:
    """corr(a - base, p - base) with an episode-bootstrap CI, and the same with p taken from partner chunks.

    Both sides subtract the same baseline, so baseline error alone gives a positive correlation; the
    partner null (same task and step, another episode) measures that with the episode-specific link broken.
    """
    da, dp = a - base, p - base
    null = [_corr(da[q >= 0], p[q[q >= 0]] - base[q >= 0]) for q in perms]
    return {"obs": boot(lambda i: _corr(da[i], dp[i]), ep, n_boot, 0),
            "null": [float(np.mean(null)), *np.quantile(null, [0.025, 0.975]).tolist()]}


def summarize(res: dict, n_boot: int, n_perm: int) -> dict:
    ep, act, last = res["ep"], res["act"], -1
    mid = len(res["offs"]) // 2 - 1                                      # step 16 of 32
    pred = {k: (np.zeros_like(act) if k == "persistence" else res[k]) for k in PREDICTORS}
    out = {"chunks": int(len(ep)), "episodes": int(len(np.unique(ep))), "probe_r2": res["probe_r2"],
           "steps": res["offs"].tolist(), "error_cm": {}, "cos": {}, "departure_corr": {}, "commanded_cos": {}}
    for k, p in pred.items():
        e = 100 * np.linalg.norm(p - act, axis=-1)                       # [M, n-1] cm
        out["error_cm"][k] = [boot(lambda i, j=j: float(np.nanmean(e[i, j])), ep, n_boot, 0)
                              for j in range(act.shape[1])]
        if k != "persistence":
            c = _cos(p, act)
            out["cos"][k] = {str(res["offs"][j]): boot(lambda i, j=j: float(np.nanmean(c[i, j])), ep, n_boot, 0)
                             for j in (mid, last)}
    # Primary: where an episode departs from its task's mean path at this step, does the readout depart the same way?
    rng = np.random.default_rng(0)
    perms = [partners(res["task"], res["t"], rng) for _ in range(n_perm)]
    for k in ("img", "velocity", "real"):
        out["departure_corr"][k] = departure_corr(act[:, last], pred[k][:, last], res["task_mean"][:, last],
                                                  ep, perms, n_boot)
    out["gripper_departure_corr"] = {k: departure_corr(res["act_wid"][:, last], res[f"{k}_wid"][:, last],
                                                       res["task_mean_wid"][:, last], ep, perms, n_boot)
                                     for k in ("img", "real")}
    # Displacement departures share the current-position offset (-delta) on both sides, which the partner null
    # removes; absolute departures do not share it. Primary: absolute position at +32 vs its task x phase mean.
    task, t, fold, s0 = res["task"], res["t"], res["fold"], res["s_eef"]
    a_abs = act[:, last] + s0
    base = task_mean(a_abs, task, t, fold)
    delta = s0 - task_mean(s0, task, t, fold)                           # current position vs typical, [M, 3]
    cmd = res["cmd"][:, last]
    out["abs_departure_corr"], out["abs_departure_r2"] = {}, {}
    for k in ("img", "velocity", "nearest", "real") + (("cln",) if "cln" in res else ()):
        p_abs = (pred[k] if k in pred else res[k])[:, last] + s0
        d = departure_corr(a_abs, p_abs, base, ep, perms, n_boot)
        da, dp = a_abs - base, p_abs - base
        d["given_current"] = boot(lambda i: _corr(_resid(da[i], delta[i]), _resid(dp[i], delta[i])), ep, n_boot, 0)
        d["given_plan"] = boot(lambda i: _corr(_resid(da[i], cmd[i]), _resid(dp[i], cmd[i])), ep, n_boot, 0)
        out["abs_departure_corr"][k] = d
        ok = np.isfinite(da).all(1) & np.isfinite(dp).all(1)
        out["abs_departure_r2"][k] = float(1 - ((dp[ok] - da[ok]) ** 2).sum() / (da[ok] ** 2).sum())
    w_abs = res["act_wid"][:, last] + res["s_wid"]
    w_base = task_mean(w_abs, task, t, fold)
    out["gripper_abs_departure_corr"] = {k: departure_corr(w_abs, res[f"{k}_wid"][:, last] + res["s_wid"], w_base,
                                                           ep, perms, n_boot) for k in ("img", "real")}
    ratio = lambda p: np.linalg.norm(p[:, last], axis=-1) / np.maximum(np.linalg.norm(act[:, last], axis=-1), 1e-9)  # noqa: E731
    out["magnitude_ratio"] = {k: boot(lambda i, r=ratio(pred[k]): float(np.nanmedian(r[i])), ep, n_boot, 0)
                              for k in ("img", "sib", "real")}
    for a, b in (("img", "cmd"), ("img", "ko"), ("img", "alt"), ("cmd", "alt"), ("cmd", "act")):
        c = _cos(res[a][:, last] if a != "act" else act[:, last], res[b][:, last] if b != "act" else act[:, last])
        out["commanded_cos"][f"{a}|{b}"] = boot(lambda i, c=c: float(np.nanmean(c[i])), ep, n_boot, 0)
    out["gripper_corr"] = {k: boot(lambda i, k=k: _corr(res["act_wid"][i, last], res[f"{k}_wid"][i, last]),
                                   ep, n_boot, 0) for k in ("img", "real")}
    # Time shift: pick it on even episodes, test on odd ones.
    e_shift = 100 * np.linalg.norm(res["img"][:, None] - res["shift"], axis=-1)       # [M, shifts, n-1]
    by_shift = np.nanmean(e_shift, axis=2)                                           # [M, shifts]
    even, odd = ep % 2 == 0, ep % 2 == 1
    pick = int(np.nanargmin(np.nanmean(by_shift[even], axis=0)))
    out["time_shift"] = {"shifts_steps": [int(d * res["offs"][0]) for d in SHIFTS],
                         "error_cm": np.nanmean(by_shift, axis=0).tolist(),
                         "picked_on_even": int(SHIFTS[pick] * res["offs"][0]),
                         "odd_error_picked": float(np.nanmean(by_shift[odd, pick])),
                         "odd_error_zero": float(np.nanmean(by_shift[odd, SHIFTS.index(0)]))}
    seed_change = np.linalg.norm(res["alt"][:, last] - res["cmd"][:, last], axis=-1)
    pairs = ((("task", "swap", "don"), ("layout", "lswap", "ldon")) if "swap" in res else ()) + \
        ((("clean_image", "ccmd", "cln"),) if "cln" in res else ())
    if pairs:
        # Another plan's future (K/V swap), or the clean image under a camera shift: does the commanded change
        # follow the imagined change? (For clean_image the change is executed -> clean, same sign on both sides.)
        out["swap"] = {}
        for name, chunk, imag in pairs:
            d_cmd, d_img = res[chunk][:, last] - res["cmd"][:, last], res[imag][:, last] - res["img"][:, last]
            null = [_corr(d_cmd[q >= 0], d_img[q[q >= 0]]) for q in perms]
            size = np.linalg.norm(d_cmd, axis=-1) / np.maximum(seed_change, 1e-9)
            out["swap"][name] = {
                "follow_corr": boot(lambda i, a=d_cmd, b=d_img: _corr(a[i], b[i]), ep, n_boot, 0),
                "follow_null": [float(np.mean(null)), *np.quantile(null, [0.025, 0.975]).tolist()],
                "change_vs_seed": boot(lambda i, z=size: float(np.nanmedian(z[i])), ep, n_boot, 0),
                "n": int(np.isfinite(d_cmd).all(1).sum())}
    if "dcal" in res:
        # Probe check: with another episode's real future injected, does the readout go where that arm went?
        own, gap = res["img"][:, last] + res["s_eef"], res["don_eef"][:, last] - (res["img"][:, last] + res["s_eef"])
        out["probe_check"] = {}
        for a, sg in enumerate(res["dsigmas"]):
            move = res["dcal"][a][:, last] - own
            ok = np.isfinite(move).all(1) & np.isfinite(gap).all(1)
            steer = lambda i, m=move, o=ok: float((m[i][o[i]] * gap[i][o[i]]).sum() / (gap[i][o[i]] ** 2).sum())  # noqa: E731
            out["probe_check"][f"{sg:g}"] = {"steer": boot(steer, ep, n_boot, 0), "n": int(ok.sum())}
    ci = res["cal_idx"]
    if len(ci):
        out["calibration_cm"] = {f"{s:g}": float(np.nanmean(100 * np.linalg.norm(res["cal"][a][:, last] - act[ci, last],
                                                                                   axis=-1)))
                                 for a, s in enumerate(res["sigmas"])}
        out["calibration_cm"]["real"] = float(np.nanmean(100 * np.linalg.norm(res["real"][ci, last] - act[ci, last],
                                                                               axis=-1)))
    return out
