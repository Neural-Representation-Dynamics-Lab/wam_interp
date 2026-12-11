"""CORR2 analysis entry point (run from scripts/, or with scripts/ on PYTHONPATH).

  python -m corr2.run measure --episodes DIR --out DIR     GPU: tracks + VLM margins -> OUT/measures/<stem>.npz
  python -m corr2.run analyze --episodes DIR --out DIR [--classes task_classification.json] [--manual labels.json]
      CPU: OUT/result.json, OUT/manual.html, OUT/manual_key.json, OUT/overlays/*.png

OOD factors come from each episode's json "category". --classes (LIBERO-Plus's task_classification.json) is an
optional cross-check: every OOD episode's category must equal its entry there. --manual is the file manual.html
exports; without it G-manual is "pending".
"""
import argparse
import json
from pathlib import Path

import numpy as np
from einops import rearrange

from . import goal, manual, stats, traj
from .load import ID_SUITE, STRIDE, episode, frames, grid, label_frames, project, upright
from .track import overlay
from .vlm import hold_units, units

SOURCES = ("imag", "real", "rt")
EEF_MAX, OBJ_MAX, ALIGN_MIN, MIN_STATES = 3.0, 4.0, 0.9, 200
COUPLED, COUPLED_LO, DECOUPLED = 0.5, 0.3, 0.15  # council #1 (corr2.md Council row 1)


def measure(ep, track, vlm):
    """Tracks and VLM margins for one episode. Tracker seeds: projected EEF and objects at t0 on frame 0.
    The VLM gets one source's frames and one table entry per call, nothing else (V11)."""
    C, F = ep.it.shape
    seeds = project(np.concatenate([ep.eef[ep.t0][:, None], ep.obj[ep.t0]], 1), ep.cam)  # [C, 1 + K, 2]
    fr = {s: rearrange(frames(ep.jpg[s].ravel(), ep.cam), "(c f) h w x -> c f h w x", f=F) for s in SOURCES}
    out = {f"tr_{s}": np.stack([track(fr[s][c], seeds[c]) for c in range(C)]) for s in SOURCES}
    out["tr_br"] = np.zeros((0, F, 1 + len(ep.objects), 2))
    if len(ep.br_c):
        br = rearrange(frames(ep.br_jpg.ravel(), ep.cam), "(b f) h w x -> b f h w x", f=F)
        out["tr_br"] = np.stack([track(br[b], seeds[c]) for b, c in enumerate(ep.br_c)])
    ck = np.argwhere(label_frames(ep))  # [M, 2] (chunk, frame)
    out["goal_t"], out["hold_ck"] = ep.it[:, -1], ck
    fr = {s: upright(fr[s], ep.cam) for s in SOURCES}  # the VLM sees frames upright (stored ones are flipped)
    for s in SOURCES:
        out[f"g_{s}"] = np.stack([vlm(fr[s][:, -1], e) for e, _ in units(ep)], 1)  # [C, U] chunk-end frames
        out[f"h_{s}"] = np.stack([vlm(fr[s][ck[:, 0], ck[:, 1]], e) for e, _ in hold_units(ep)], 1)  # [M, H]
    out["g_real0"] = np.stack([vlm(fr["real"][:, 0], e) for e, _ in units(ep)], 1)  # real t0 frame (A1)
    out["q_goal"] = np.array([e[0] for e, _ in units(ep)])
    out["q_hold"] = np.array([e[0] for e, _ in hold_units(ep)])
    return out


def load_measures(path, ep):
    with np.load(path) as z:
        m = dict(z)
    if list(m["q_goal"]) != [e[0] for e, _ in units(ep)] or list(m["q_hold"]) != [e[0] for e, _ in hold_units(ep)]:
        raise ValueError(f"{path}: measured questions differ from the frozen table")
    return m


def track_gate(eps, ms):
    """G-track: median px error of the tracker on real and round-trip frames vs projected sim truth (latent ends);
    objects only while they move > MOVE inside the chunk."""
    out = {}
    for src in ("real", "rt"):
        eef, obj = [], []
        for e in eps:
            g, tr = grid(e), ms[e.stem][f"tr_{src}"]
            for c in range(len(e.t0)):
                ts = e.it[c][g[c]]
                eef.append(np.linalg.norm(tr[c, g[c], 0] - project(e.eef[ts], e.cam), axis=-1))
                for j in range(len(e.objects)):
                    if np.linalg.norm(e.obj[ts, j] - e.obj[e.t0[c], j], axis=1).max() > traj.MOVE:
                        obj.append(np.linalg.norm(tr[c, g[c], 1 + j] - project(e.obj[ts, j], e.cam), axis=-1))
        eef = np.concatenate(eef)
        r = {"eef_median_px": float(np.median(eef)), "n_eef": len(eef), "obj_median_px": None, "n_obj": 0}
        if obj:
            obj = np.concatenate(obj)
            r.update(obj_median_px=float(np.median(obj)), n_obj=len(obj))
        r["pass"] = r["eef_median_px"] <= EEF_MAX and r["obj_median_px"] is not None and r["obj_median_px"] <= OBJ_MAX
        out[src] = r
    out["pass"] = out["real"]["pass"] and out["rt"]["pass"]
    return out


def align_gate(eps):
    """A4 G-align: per chunk, the shift d (LAGS, where real frames exist) minimizing the mean abs pixel error between
    round-trip frames and real frames d steps later; pass if d = 0 on >= ALIGN_MIN of high-motion chunks."""
    rows = []
    for e in eps:
        C, F = e.it.shape
        real = frames(e.jpg["real"].ravel(), e.cam).astype(float)
        rt = rearrange(frames(e.jpg["rt"].ravel(), e.cam).astype(float), "(c f) h w x -> c f h w x", f=F)
        by_step = {}
        for i, s in enumerate(e.it.ravel()):
            by_step.setdefault(int(s), real[i])
        g, L = grid(e), max(traj.LAGS)
        for c in range(C):
            ks = [k for k in np.flatnonzero(g[c]) if e.it[c, k] - L >= e.t0[c] and e.it[c, k] + L <= e.hi[c]]
            ds = [d for d in traj.LAGS if all(e.it[c, k] + d in by_step for k in ks)]
            if not ks:
                continue
            err = [np.mean([np.abs(rt[c, k] - by_step[e.it[c, k] + d]).mean() for k in ks]) for d in ds]
            path = project(e.eef[e.t0[c]:e.hi[c] + 1], e.cam)  # [steps, 2]
            rows.append((np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), ds[int(np.argmin(err))]))
    if not rows:
        raise ValueError("G-align: no chunk has a latent-end frame 4 steps inside both chunk bounds")
    motion, best = np.array(rows).T
    high = motion >= np.median(motion)
    frac = float((best[high] == 0).mean())
    return {"n_chunks": len(rows), "n_high_motion": int(high.sum()), "frac_offset0": frac, "pass": frac >= ALIGN_MIN}


def _boot(pairs, fn):
    """Bootstrap (fn = stats.boot or stats.describe) over (episode, value) pairs; None when empty."""
    if not pairs:
        return None
    eps, vals = zip(*pairs)
    return fn(vals, [e.cluster for e in eps], [e.task for e in eps])


def _claim(stat):
    return stat | {"claim_ci_excludes_0": stat["ci"][0] > 0}


def traj_result(S, ms, keep):
    per = {e.stem: traj.rows(e, ms[e.stem], [o for o in S if o.task == e.task and o.stem != e.stem]) for e in S}
    out = {"n_chunks": int(sum(len(per[e.stem]["imag"]) for e in S))}
    for i, metric in enumerate(("ade", "fde")):
        mean = {k: [(e, per[e.stem][k][:, i].mean()) for e in S] for k in ("imag", "floor", *traj.NULLS)}
        out[metric] = {k: _boot(v, stats.boot) for k, v in mean.items()}
        out[f"{metric}_null_minus_imag"] = {
            k: _claim(_boot([(e, a - b) for (e, a), (_, b) in zip(mean[k], mean["imag"])], stats.boot))
            for k in traj.NULLS}
    sec = [(e, traj.secondary(e, ms[e.stem])) for e in S]
    out["cos"] = _boot([(e, x["cos"]) for e, x in sec], stats.boot)
    out["vel_r"] = _boot([(e, x["vel_r"]) for e, x in sec], stats.boot)
    out["obj_ade"] = _boot([(e, x["obj_ade"]) for e, x in sec if x["obj_ade"] is not None], stats.boot)
    lag = [(e, v) for e, v in ((e, traj.lags(e, ms[e.stem])) for e in S) if v is not None]
    out["lag_ade_secondary"] = {str(L): _boot([(e, v[i]) for e, v in lag], stats.boot) for i, L in enumerate(traj.LAGS)}
    out["own_plan"] = own_plan_result(S, ms)
    out["natural_experiment"] = natural_result(S, ms, traj.noise(S, ms))
    out["events_units_of_4_steps"] = events_result(S, ms, keep)
    return out, per


def own_plan_result(S, ms):
    rows = [(e, traj.own_plan(e, ms[e.stem])) for e in S if len(e.br_c)]
    n = int(sum(len(r) for _, r in rows))
    if not n:
        return {"n_states": 0, "verdict": "no branches captured"}
    adv, spread, floor = ([(e, r[:, i].mean()) for e, r in rows] for i in range(3))
    out = {"n_states": n, "underpowered": n < MIN_STATES, "advantage_px": _claim(_boot(adv, stats.boot)),
           "spread_px": _boot(spread, stats.boot), "floor_px": _boot(floor, stats.boot),
           "spread_minus_floor_px": _boot([(e, a - b) for (e, a), (_, b) in zip(spread, floor)], stats.boot)}
    out["verdict"] = ("untestable: seed spread below the round-trip floor" if out["spread_px"]["value"] < out["floor_px"]["value"]
                      else "own-plan advantage" if out["advantage_px"]["claim_ci_excludes_0"] else "no advantage shown")
    return out


def natural_result(S, ms, noise):
    """Council #1: slope b of the executed on the imagined EEF endpoint across video seeds from one restored state,
    pooled over states per action seed, then averaged over action seeds. Errors-in-variables: b / reliability, with
    reliability = 1 - noise * dof / sum xx per action seed, fixed at its full-sample value (noise = traj.noise)."""
    rows = [(e, traj.natural(e, ms[e.stem])) for e in S if len(e.br_c)]
    if not rows:
        return {"n_states": 0, "verdict": "no branches captured"}
    if len({r.shape[1] for _, r in rows}) != 1:
        raise ValueError("natural experiment: the number of action seeds per state differs across episodes")
    eps = [e for e, _ in rows]
    parts = np.stack([rearrange(r.sum(0), "a k -> (a k)") for _, r in rows])  # [n_eps, A * 3]
    tot = rearrange(parts.sum(0), "(a k) -> a k", k=3)  # [A, 3]
    n = int(sum(len(r) for _, r in rows))
    out = {"n_states": n, "n_branches": int(sum(len(e.br_c) for e in eps)), "underpowered": n < MIN_STATES,
           "tracker_noise_px2": noise}
    if (tot[:, 1] == 0).any():
        return out | {"verdict": "untestable: imagined endpoints do not vary across video seeds"}
    rel = 1 - noise * tot[:, 2] / tot[:, 1]  # [A]
    out["reliability"] = rel.tolist()
    if (rel <= 0).any():
        return out | {"verdict": "untestable: imagined endpoint spread is within tracker noise"}

    def slope(sums, r):  # sums [R, A * 3] -> [R]
        s = rearrange(sums, "r (a k) -> r a k", k=3)
        return (s[..., 0] / s[..., 1] / r).mean(1)
    cl, st = [e.cluster for e in eps], [e.task for e in eps]
    raw = stats.boot_sums(parts, cl, st, lambda s: slope(s, np.ones_like(rel)))
    b = stats.boot_sums(parts, cl, st, lambda s: slope(s, rel))
    lo, hi = b["ci"]
    verdict = ("COUPLED" if b["value"] >= COUPLED and lo > COUPLED_LO
               else "DECOUPLED" if -DECOUPLED < lo and hi < DECOUPLED else "inconclusive")
    return out | {"slope_raw": raw, "slope": b, "verdict": verdict}


def events_result(S, ms, keep):
    out = {k: {"pairs": [], "signed": [], "missed": 0, "spurious": 0} for k in ("grasp", "release")}
    for e in S:
        us = [(u, objs) for u, (entry, objs) in enumerate(hold_units(e)) if entry[0] in keep[e.stem]]
        for k, r in traj.events(e, ms[e.stem], us).items():
            if r["err"]:
                out[k]["pairs"].append((e, float(np.mean(np.abs(r["err"])))))
                out[k]["signed"] += r["err"]
            out[k]["missed"] += r["missed"]
            out[k]["spurious"] += r["spurious"]
    return {k: {"abs_err": _boot(v["pairs"], stats.boot), "n_events": len(v["signed"]),
                "mean_signed": float(np.mean(v["signed"])) if v["signed"] else None,
                "missed": v["missed"], "spurious": v["spurious"]} for k, v in out.items()}


def bucket_result(S, ms, keep, per):
    cut = goal.truncation(S)
    rows, skipped = goal.bucket_rows(S, ms, keep, cut)
    n_fail = sum(not r["ep"].success for r in rows)
    infer = S[0].ood and n_fail >= goal.MIN_FAIL  # A6: ID buckets are descriptive
    fn = stats.boot if infer else stats.describe
    prim = {}
    for outcome, ok in (("success", True), ("fail", False)):
        rs = [r for r in rows if r["ep"].success == ok and r["rate_imag"] is not None]
        prim[outcome] = None if not rs else {}
        for t in ("", "_tol") if rs else ():  # A3 primary; timing-tolerant (actual also false at the next chunk end)
            im, re = [(r["ep"], r["rate_imag" + t]) for r in rs], [(r["ep"], r["rate_real" + t]) for r in rs]
            prim[outcome] |= {"rate_imag" + t: _boot(im, fn), "rate_real" + t: _boot(re, fn),
                              "imag_minus_real" + t: _boot([(e, a - b) for (e, a), (_, b) in zip(im, re)], fn)}
    by = {"task": lambda e: str(e.task)} | ({"factor": lambda e: e.factor} if S[0].ood else {})
    anyc = {"imag": goal.counts(rows, "any_imag"), "real_null": goal.counts(rows, "any_real")}
    for name, f in by.items():
        anyc[f"by_{name}"] = {v: {"imag": goal.counts([r for r in rows if f(r["ep"]) == v], "any_imag"),
                                  "real_null": goal.counts([r for r in rows if f(r["ep"]) == v], "any_real")}
                              for v in sorted({f(r["ep"]) for r in rows})}
    tb = {}  # V13: trajectory ADE inside each any-chunk bucket
    for g in (1, 0):
        for s in (1, 0):
            rs = [r["ep"] for r in rows if r["any_imag"] == g and r["ep"].success == s]
            tb[f"goal{g}_success{s}"] = {k: _boot([(e, per[e.stem][k][:, 0].mean()) for e in rs], fn)
                                         for k in ("imag", "floor", *traj.NULLS)} | {"n": len(rs)}
    return {"inference": "cluster CI" if infer else f"descriptive (A6: ID, or < {goal.MIN_FAIL} failures)",
            "truncation_steps": {str(k): v for k, v in cut.items()}, "n_failures": n_fail,
            "skipped_no_kept_unit": skipped, "primary_nonterminal_rate": prim, "any_chunk_secondary": anyc,
            "traj_ade_by_bucket": tb}


def passing_questions(overall, group):
    """Questions validated both suite-wide and within the episode's group."""
    return {q for q, result in group.items() if result["pass"] and overall[q]["pass"]}


def analyze(eps, ms, classes, labels):
    """Result dict per suite (ID and OOD never pooled, V12), the manual page and its key."""
    for e in eps:
        if classes is not None and e.ood and classes[Path(e.meta["bddl_file"]).stem] != e.factor:
            raise ValueError(f"{e.stem}: category {e.factor} disagrees with --classes")
    html, key = manual.build(eps, ms)
    res = {"meta": {"id_suite": ID_SUITE, "stride_steps": STRIDE, "primary_frames": "latent-frame ends t0 + 4k (A4)",
                    "bootstrap": stats.CI, "lags": list(traj.LAGS), "manual_strata": key["strata"],
                    "gates": {"eef_px": EEF_MAX, "obj_px": OBJ_MAX, "ba": goal.BA_MIN, "fpr": goal.FPR_MAX,
                              "fpr_min_negatives": goal.MIN_NEG, "align": ALIGN_MIN, "manual_kappa": manual.KAPPA_MIN},
                    "natural_rule": {"coupled_b": COUPLED, "coupled_ci_low": COUPLED_LO, "decoupled_ci": DECOUPLED}},
           "suites": {}}
    keep = {}
    for s in sorted({e.suite for e in eps}):
        S = [e for e in eps if e.suite == s]
        groups = {"all": S} | {f: [e for e in S if e.factor == f] for f in sorted({e.factor for e in S if e.ood})}
        vg = {g: goal.vlm_gate(G, ms) for g, G in groups.items()}
        for e in S:
            keep[e.stem] = passing_questions(vg["all"], vg[e.factor] if e.ood else vg["all"])
        tr, per = traj_result(S, ms, keep)
        res["suites"][s] = {
            "n_episodes": len(S), "n_clusters": len({e.cluster for e in S}),
            "gates": {"track": {g: track_gate(G, ms) for g, G in groups.items()},
                      "align": {g: align_gate(G) for g, G in groups.items()}, "vlm": vg, "manual": "pending"},
            "dropped_types": sorted(q for q, r in vg["all"].items() if not r["pass"]),
            "traj": tr, "goal": goal.goal(S, ms, keep), "buckets": bucket_result(S, ms, keep, per)}
    if labels is not None:
        for s, r in manual.score(key, labels, keep).items():
            res["suites"][s]["gates"]["manual"] = r
    return res, html, key


def overlays(eps, ms, out):
    """V6: per suite and task, three chunks of the first episode: imagined (top) and real (bottom) label frames."""
    out.mkdir(parents=True, exist_ok=True)
    for s, t in sorted({(e.suite, e.task) for e in eps}):
        e = min((x for x in eps if (x.suite, x.task) == (s, t)), key=lambda x: x.stem)
        lf, m = label_frames(e), ms[e.stem]
        for c in sorted({len(e.t0) // 4, len(e.t0) // 2, 3 * len(e.t0) // 4}):
            k = lf[c]
            im, re = (frames(e.jpg[src][c][k], e.cam) for src in ("imag", "real"))
            overlay(im, re, m["tr_imag"][c, k], m["tr_real"][c, k],
                    project(e.eef[e.it[c][k]], e.cam)).save(out / f"{e.stem}_c{c:03d}.png")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("measure", "analyze"))
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--classes", type=Path)
    p.add_argument("--manual", type=Path)
    a = p.parse_args(argv)
    eps = [episode(f) for f in sorted(a.episodes.glob("*.npz"))]
    if not eps:
        raise FileNotFoundError(f"no episodes in {a.episodes}")
    if a.cmd == "measure":
        from .track import cotracker
        from .vlm import qwen
        track, vlm = cotracker("cuda"), qwen("cuda")
        (a.out / "measures").mkdir(parents=True, exist_ok=True)
        for e in eps:
            np.savez_compressed(a.out / "measures" / f"{e.stem}.npz", **measure(e, track, vlm))
            print(f"measured {e.stem}", flush=True)
        return
    ms = {e.stem: load_measures(a.out / "measures" / f"{e.stem}.npz", e) for e in eps}
    classes = None
    if a.classes:
        classes = {r["name"]: r["category"] for r in json.loads(a.classes.read_text())[ID_SUITE]}
    labels = json.loads(a.manual.read_text()) if a.manual else None
    res, html, key = analyze(eps, ms, classes, labels)
    (a.out / "result.json").write_text(json.dumps(res, indent=1))
    (a.out / "manual.html").write_text(html)
    (a.out / "manual_key.json").write_text(json.dumps(key, indent=1))
    overlays(eps, ms, a.out / "overlays")
    print(f"wrote {a.out / 'result.json'}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
