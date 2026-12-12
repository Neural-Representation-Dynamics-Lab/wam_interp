"""One-task motion pilot. Compare the same two offsets, image scale and lookup-pool size for each backend."""
import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np

import repeat_trajectories as rt
import terminal
from corr2 import track, traj
from corr2.load import episode, project

MODELS = ("lingbot_va", "fastwam_idm", "fasterwam", "longwam_idm", "openwam")
SEEDS = (42, *rt.SEEDS)
STARTS = {"idb": ((0, 7), (0, 8)), "ood": ((305, 0), (2402, 0))}
WIDTH = dict(lingbot_va=128, fastwam_idm=224, fasterwam=224, longwam_idm=224, openwam=256)


def pair(root, original, group, model, seed):
    suite = "libero_10" if group == "idb" else "libero_plus"
    for task, init in STARTS[group]:
        stem = f"{suite}_t{task:02d}_i{init:02d}_s{seed}"
        if model == "lingbot_va":
            folder = root / "repeats" / f"repeat-{group}-{seed}"
            if seed == 42:
                matches = list(original.glob(f"*/episodes/{stem}.npz"))
                if len(matches) != 1:
                    raise ValueError(f"Expected one original for {stem}")
                folder = matches[0].parents[1]
        else:
            folder = root / "pilot" / group / model / str(seed)
            if not (folder / "done").is_file():
                raise ValueError(f"Incomplete pilot {folder}")
        f = folder / "episodes" / f"{stem}.npz"
        ep = episode(f)
        if (ep.task != 0 or ep.suite != suite or ep.cam["W"] != WIDTH[model] or
                (ep.meta["model"], ep.meta["task_id"], ep.meta["init_id"], ep.meta["seed"]) != (model, task, init, seed)):
            raise ValueError(f"Unexpected start for {model} {stem}")
        with np.load(f) as data:
            expected = seed + task * 1_000_003 + init + int(model == "lingbot_va") + np.arange(len(ep.it))
            if not all(np.array_equal(data[k], expected) for k in ("vseed", "aseed")):
                raise ValueError(f"Seed schedule mismatch for {model} {stem}")
        check = json.loads((folder / "check" / f"{stem}.json").read_text())
        yield ep, check


def common_frames(ep):
    """Restrict both timeline and tracker input before invoking the offline tracker."""
    indices = np.array([np.flatnonzero(np.isin(times - t, [0, 4, 8]))
                        for times, t in zip(ep.it, ep.t0, strict=True)])
    if indices.shape != (len(ep.t0), 3):
        raise ValueError("Missing tracking offset")
    reduced = copy(ep)
    reduced.it = np.take_along_axis(ep.it, indices, axis=1)
    if not np.array_equal(reduced.it, ep.t0[:, None] + [0, 4, 8]):
        raise ValueError("Incorrect time mapping")
    reduced.jpg = {s: np.take_along_axis(arr, indices, axis=1) for s, arr in ep.jpg.items()}
    return reduced


def errors(ep, other, tr):
    if other.cluster == ep.cluster or other.task != ep.task or other.meta["seed"] != ep.meta["seed"]:
        raise ValueError("Lookup must use the same seed on a different start of the same task")
    shape = (len(ep.t0), 3, 1 + len(ep.objects), 2)
    if any(tr["tr_" + src].shape != shape for src in ("real", "rt", "imag")):
        raise ValueError(f"Expected three-frame tracks for {ep.stem}")
    rows = []
    scale = 128 / ep.cam["W"]
    for c in range(1, len(ep.t0)):
        t = ep.t0[c]
        offsets = np.array([4, 8])
        inds = np.flatnonzero(np.isin(ep.it[c] - t, offsets))
        if not np.array_equal(ep.it[c, inds], t + offsets):
            raise ValueError("Missing shared time points")
        truth = project(ep.eef[t + offsets], ep.cam)
        lookup = project(traj.nearest(ep, [other], t, offsets)[0], ep.cam)
        forecast, observed, recon = (tr["tr_" + s][c, inds, 0] for s in ("imag", "real", "rt"))
        maximum = np.linalg.norm(observed - truth, axis=1).max()
        ade = lambda x, y: float(traj.ade(t + offsets, x, y)[0] * scale)
        im, near = ade(forecast, truth), ade(lookup, truth)
        rows.append(dict(kept=bool(maximum * scale <= 2), forecast=im, lookup=near, advantage=near - im,
                         tracked=ade(forecast, observed), tracker=ade(observed, truth), roundtrip=ade(recon, truth)))
    if not rows or not all(np.isfinite(list(row.values())).all() for row in rows):
        raise ValueError(f"No finite comparison for {ep.stem}")
    return rows


def mean(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "kept"} if rows else None


def analyze(root, original, models, measure):
    tracker = track.cotracker("cuda") if measure else None
    out = {"scale": "128 px equivalent, mean of distances at control offsets 4 and 8",
           "scope": "Exploratory task 0 only, two starts per suite. Long-WAM and Faster-WAM are x0 proxies.",
           "models": {}}
    for model in models:
        out["models"][model] = {}
        target = root / "pilot" / "common_tracks" / model
        if measure:
            target.mkdir(exist_ok=True, parents=True)
        for group in STARTS:
            details = {}
            for seed in SEEDS:
                cases = list(pair(root, original, group, model, seed))
                for i, (ep, check) in enumerate(cases):
                    reduced = common_frames(ep)
                    path = target / f"{ep.stem}.npz"
                    if not path.exists() and measure:
                        tr = rt.tracks(reduced, tracker)
                        with path.with_suffix(".tmp").open("wb") as f:
                            np.savez_compressed(f, **tr)
                        path.with_suffix(".tmp").replace(path)
                    with np.load(path) as data:
                        tr = dict(data)
                    rows = errors(reduced, cases[1 - i][0], tr)
                    clean = [r for r in rows if r["kept"]]
                    misses = sum(1 for r in check["projection"]["steps"] if r["mask_px"] >= 300 and not r["in_box"])
                    details[ep.stem] = dict(align=check["align"]["summary"]["gate_rt_pass"], projection_misses=misses,
                                            success=ep.success, intervals=len(rows), retained=len(clean),
                                            filtered=mean(clean), all=mean(rows))
                    print(group, model, ep.stem, len(clean), len(rows), flush=True)
            runs = list(details.values())
            eligible = [r["filtered"] for r in runs if r["filtered"]]
            out["models"][model][group] = dict(episodes=len(runs), successes=sum(r["success"] for r in runs),
                                              checks_pass=all(r["align"] and not r["projection_misses"] for r in runs),
                                              filtered_episodes=len(eligible), filtered=mean(eligible),
                                              all=mean([r["all"] for r in runs]), by_episode=details)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "original", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--track", action="store_true")
    a = p.parse_args()
    terminal.write_json(a.output, analyze(a.root, a.original, a.models, a.track))
