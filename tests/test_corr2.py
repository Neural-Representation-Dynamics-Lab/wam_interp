"""Known-answer tests for the CORR2 analysis (scripts/corr2) on synthetic capture files in the corr2.md format.

Synthetic frames encode their content: R = 4 * step + 2, G = 16 * code + 8, B = 32 * world + 16 (world 0 = the
execution, 6 = a marked copy of it, 7 = its round trip, 1 = branch number code). The fake tracker reads (world, step,
code) and returns the projected sim positions of that world, offset to the seed; the fake VLM reads the code's label
bits.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from corr2 import explain, goal, manual, run, stats, track, traj, vlm  # noqa: E402
from corr2.load import FLIPS, episode, frames, grid, project, upright  # noqa: E402
from wam_interp.experiments.trajectories import trajectory_metrics  # noqa: E402

CAM = {"name": "agentview", "K": [[40, 0, 15.5], [0, 40, 15.5], [0, 0, 1]],
       "world_to_cam": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]], "H": 32, "W": 32, "flip": "both"}
R, F = 8, 9  # replan steps; frames per chunk at offsets 0..8 (latent ends at 4 and 8)
TASKDEF = {9: (["(In white_yellow_mug_1 microwave_1_heating_region)", "(Close microwave_1)"], ["white_yellow_mug_1"]),
           0: (["(In alphabet_soup_1 basket_1_contain_region)", "(In tomato_sauce_1 basket_1_contain_region)"],
               ["alphabet_soup_1", "tomato_sauce_1"]),
           7: (["(In alphabet_soup_1 basket_1_contain_region)", "(In cream_cheese_1 basket_1_contain_region)"],
               ["alphabet_soup_1", "cream_cheese_1"])}
Q_IN, Q_CLOSE = "Is the yellow and white mug inside the microwave?", "Is the microwave door closed?"
QBITS = {Q_IN: 0, Q_CLOSE: 1, "Is the robot holding the yellow and white mug?": 2,
         "Is the alphabet soup can inside the basket?": 0, "Is the tomato sauce inside the basket?": 1,
         "Is the robot holding the alphabet soup can?": 2, "Is the robot holding the tomato sauce?": 3,
         "Is the cream cheese box inside the basket?": 1, "Is the robot holding the cream cheese box?": 3}


def path(t, init, linear):
    t = np.asarray(t, float)
    if linear:
        return np.stack([0.004 * t - 0.1, 0.002 * t, 0.5 + 0 * t], 1)
    return np.stack([(0.2 + 0.03 * init) * np.sin(0.12 * t + 0.5 * init), 0.1 * np.cos(0.09 * t + 0.3 * init),
                     0.5 + 0.05 * np.sin(0.05 * t)], 1)


def paint(world, step, code):
    img = np.zeros((32, 32, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 4 * step + 2, 16 * code + 8, 32 * world + 16
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=100, subsampling=0)
    return buf.getvalue()


def decode(fr):
    m = fr.reshape(len(fr), -1, 3).mean(1)  # [n, 3]
    return (np.rint((m[:, 2] - 16) / 32).astype(int), np.rint((m[:, 0] - 2) / 4).astype(int),
            np.rint((m[:, 1] - 8) / 16).astype(int))


def write(d, task=9, init=0, suite="libero_10", C=5, goal_from=(30, 36), imag=None, rt=None, code=None,
          real_code=None, branches=(), br_imag=None, t_shift=0, linear=False, grasp=True, variant="", category=None):
    preds, objects = TASKDEF[task]
    T = C * R + 1
    ts = np.arange(T)
    eef = path(ts + t_shift, init, linear)
    obj = np.tile(np.array([[0.1 + 0.05 * j, 0.05, 0.5] for j in range(len(objects))]), (T, 1, 1))
    act = np.zeros((T, 7))
    act[:, 6] = -1
    if grasp:
        act[10:30, 6] = 1
        obj[14:30, 0] = np.c_[eef[14:30, :2], np.full(16, 0.55)]
        obj[30:, 0] = [eef[29, 0], eef[29, 1], 0.51]
    pred = np.stack([ts >= g if g is not None else ts < 0 for g in goal_from], 1)
    hold = np.stack([(act[:, 6] > 0) & (obj[:, j, 2] - obj[0, j, 2] >= 0.02) for j in range(len(objects))], 1)
    bits = lambda s: int(sum(pred[s, p] << p for p in range(len(preds))) + sum(hold[s, j] << (2 + j) for j in range(len(objects))))
    t0 = np.arange(C) * R
    it = t0[:, None] + np.arange(F)
    imag = imag or (lambda c, k, s: (0, s))
    rt = rt or (lambda c, k, s: (7, s))
    code = code or (lambda c, k, s, content, bits: bits(content))
    real_code = real_code or (lambda c, k, s, bits: bits(s))
    jp = {"imag": [], "real": [], "rt": []}
    for c in range(C):
        for k in range(F):
            s = int(it[c, k])
            w, cs = imag(c, k, s)
            jp["imag"].append(paint(w, cs, code(c, k, s, cs, bits)))
            jp["real"].append(paint(0, s, real_code(c, k, s, bits)))
            w, cs = rt(c, k, s)
            jp["rt"].append(paint(w, cs, real_code(c, k, cs, bits)))
    # branches (chunk, dx, video seed, action seed) start from the snapshot at t0 and diverge linearly by dx
    br_c = np.array([b[0] for b in branches], int)
    br_eef = np.array([eef[it[c]] + np.outer(np.arange(F) / (F - 1), [dx, 0, 0]) for c, dx, _, _ in branches])
    br_eef = br_eef.reshape(len(branches), F, 3)
    br_imag = br_imag or (lambda b, k, s: (1, s, b))
    br_jpg = [paint(*br_imag(b, k, int(it[c, k]))) for b, (c, *_) in enumerate(branches) for k in range(F)]
    br_real = [paint(1, int(it[c, k]), b) for b, (c, *_) in enumerate(branches) for k in range(F)]
    obj_arr = lambda x: np.array(x, dtype=object)
    stem = f"{suite}_t{task:02d}_i{init:02d}_s42"
    np.savez(d / f"{stem}.npz", eef_pos=eef.astype(np.float32), gripper_qpos=np.full((T, 2), 0.04, np.float32),
             obj_pos=obj.astype(np.float32), pred=pred, action=act.astype(np.float32), sim_state=np.zeros((T, 3)),
             t0=t0, imag_t=it, imag_jpg=obj_arr(jp["imag"]), real_jpg=obj_arr(jp["real"]), rt_jpg=obj_arr(jp["rt"]),
             vseed=np.full(C, 42), aseed=np.full(C, 42), br_c=br_c, br_vseed=np.array([b[2] for b in branches], int),
             br_aseed=np.array([b[3] for b in branches], int), br_imag_jpg=obj_arr(br_jpg), br_real_jpg=obj_arr(br_real),
             br_eef_pos=br_eef.astype(np.float32), br_gripper_qpos=np.full((len(branches), F, 2), 0.04, np.float32),
             br_obj_pos=obj[it[br_c]].astype(np.float32).reshape(len(branches), F, len(objects), 3),
             br_pred=pred[it[br_c]].reshape(len(branches), F, len(preds)))
    from corr2.vlm import TASKS
    meta = {"model": "fake", "suite": suite, "task_id": task, "bddl_file": f"/b/{TASKS[task]}{variant}.bddl",
            "instruction": "x", "init_id": init, "seed": 42, "replan_steps": R, "action_horizon": R,
            "category": category or ("id" if suite == "libero_10" else "Light"), "dropped_last_chunk": False,
            "success": all(g is not None for g in goal_from), "n_steps": T, "objects": objects, "predicates": preds,
            "camera": CAM, "imagined": {"fps_mapping": "frame k = t0 + k", "frames_per_chunk": F, "offset": list(range(F))}}
    (d / f"{stem}.json").write_text(json.dumps(meta))
    return episode(d / f"{stem}.npz")


def fake_track(ep, bias=0.0, end=None):
    """end(world, step, code) -> [2] px added to the EEF track's last frame (planted tracker noise)."""
    def pos(w, s, code):
        e = ep.eef[s] if w in (0, 6, 7) else ep.br_eef[code][list(ep.it[ep.br_c[code]]).index(s)]
        return project(np.concatenate([e[None], ep.obj[s]]), ep.cam)  # [1 + K, 2]

    def tr(fr, seeds):
        ws, ss, codes = decode(fr)
        p = np.stack([pos(w, s, code) for w, s, code in zip(ws, ss, codes)])  # [T, N, 2]
        out = seeds[None] + p - p[:1]
        out[1:, :, 0] += bias if ws[0] == 0 else 0.0
        if end is not None:
            out[-1, 0] += end(ws[-1], ss[-1], codes[-1])
        return out
    return tr


def fake_vlm(calls=None):
    def ask(fr, entry):
        if calls is not None:
            calls.append((fr, entry))
        return np.where((decode(fr)[2] >> QBITS[entry[0]]) & 1, 1.0, -1.0)
    return ask


def measured(eps, **kw):
    return {e.stem: run.measure(e, fake_track(e, **kw), fake_vlm()) for e in eps}


def keep_all(eps):
    return {e.stem: set(QBITS) for e in eps}


# ---------------------------------------------------------------- loading and projection

def test_projection_round_trip_and_flip():
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.3, -0.3, 0.2], [0.3, 0.3, 0.9], (50, 3))
    K, w2c = np.asarray(CAM["K"], float), np.asarray(CAM["world_to_cam"], float)
    out = {}
    for flip, (rows, cols) in {"none": (0, 0), "vertical": (1, 0), "horizontal": (0, 1), "both": (1, 1)}.items():
        px = project(pts, CAM | {"flip": flip})
        x = 31 - px[:, 0] if cols else px[:, 0]
        y = 31 - px[:, 1] if rows else px[:, 1]
        z = pts[:, 2] + 1  # camera depth
        cam_pts = np.linalg.solve(K, np.stack([x * z, y * z, z]))  # [3, n] back-projected
        world = (np.linalg.inv(w2c) @ np.r_[cam_pts, np.ones((1, len(pts)))])[:3].T
        np.testing.assert_allclose(world, pts, atol=1e-12)
        out[flip] = px
    # flip = pinhole image -> saved frame (Format addendum): rows for "vertical", columns for "horizontal"
    known = {"none": [19.5, 17.5], "vertical": [19.5, 13.5], "horizontal": [11.5, 17.5], "both": [11.5, 13.5]}
    for flip, px in known.items():
        assert project(np.array([0.15, 0.075, 0.5]), CAM | {"flip": flip}) == pytest.approx(px)
    assert len({tuple(v[0]) for v in out.values()}) == 4  # the flip changes the pixels
    with pytest.raises(ValueError, match="behind"):
        project(np.array([0, 0, -2.0]), CAM)


def test_loader_rejects_bad_timing_shapes_branches_and_category(tmp_path):
    e = write(tmp_path, branches=[(1, 0.1, 0, 0), (1, 0.2, 1, 0)])
    assert e.factor is None and list(e.br_vseed) == [0, 1]
    f = tmp_path / "libero_10_t09_i00_s42.npz"
    z = dict(np.load(f, allow_pickle=True))
    for change, msg in ((lambda z: z.update(imag_t=z["imag_t"] + 1), "frame 0 must depict t0"),
                        (lambda z: z["imag_t"].__setitem__((0, 8), 9), "outside its chunk"),
                        (lambda z: z.update(eef_pos=z["eef_pos"][:-1]), "eef_pos has shape"),
                        (lambda z: z.update(br_aseed=z["br_aseed"][:1]), "br_aseed has shape"),
                        (lambda z: z["br_eef_pos"].__setitem__((1, 0, 0), 0.3), "does not start from")):
        bad = {k: v.copy() for k, v in z.items()}
        change(bad)
        np.savez(f, **bad)
        with pytest.raises(ValueError, match=msg):
            episode(f)
    np.savez(f, **z)
    meta = json.loads(f.with_suffix(".json").read_text())
    f.with_suffix(".json").write_text(json.dumps(meta | {"category": "Light"}))
    with pytest.raises(ValueError, match="category"):
        episode(f)
    (tmp_path / "p").mkdir()
    assert write(tmp_path / "p", suite="libero_plus", variant="_noise_1", category="Noise").factor == "Noise"


# ---------------------------------------------------------------- trajectory

def test_identical_imagination_is_zero_and_beats_every_null(tmp_path):
    eps = [write(tmp_path, init=i) for i in range(3)]
    assert eps[0].jpg["imag"].tolist() == eps[0].jpg["real"].tolist()
    ms = measured(eps)
    res, _, _ = run.analyze(eps, ms, None, None)
    t = res["suites"]["libero_10"]["traj"]
    assert t["ade"]["imag"]["value"] == pytest.approx(0, abs=1e-9)
    assert t["fde"]["imag"]["value"] == pytest.approx(0, abs=1e-9)
    assert t["ade"]["floor"]["value"] == pytest.approx(0, abs=1e-9)
    for null in traj.NULLS:
        assert t["ade"][null]["value"] > 0.1
        assert t["ade_null_minus_imag"][null]["claim_ci_excludes_0"]
    assert t["cos"]["value"] == pytest.approx(1) and t["vel_r"]["value"] == pytest.approx(1)
    assert t["obj_ade"]["value"] == pytest.approx(0, abs=1e-9)
    g = res["suites"]["libero_10"]["gates"]
    assert g["track"]["all"]["pass"] and g["align"]["all"]["pass"]
    assert all(r["pass"] for r in g["vlm"]["all"].values())


def test_frozen_imagination_equals_stationary_null(tmp_path):
    eps = [write(tmp_path, init=0, imag=lambda c, k, s: (0, 8 * c))]
    eps.append(write(tmp_path, init=1))
    ms = measured(eps)
    r = traj.rows(eps[0], ms[eps[0].stem], eps[1:])
    np.testing.assert_array_equal(r["imag"], r["stationary"])
    moving = traj.rows(eps[1], ms[eps[1].stem], eps[:1])
    assert not np.allclose(moving["imag"], moving["stationary"])
    with pytest.raises(ValueError, match="zero displacement"):
        traj.secondary(eps[0], ms[eps[0].stem])


def test_constant_velocity_null_is_exact_on_linear_motion(tmp_path):
    lin = write(tmp_path, init=0, linear=True)
    other = write(tmp_path, init=1)
    ms = measured([lin, other])
    assert traj.rows(lin, ms[lin.stem], [other])["cv"] == pytest.approx(0, abs=1e-5)  # float32 storage
    assert traj.rows(other, ms[other.stem], [lin])["cv"][:, 0].mean() > 0.1


def test_direction_and_velocity_known_answers(tmp_path):
    same = write(tmp_path, init=0, linear=True)
    (tmp_path / "r").mkdir()
    back = write(tmp_path / "r", init=0, linear=True, imag=lambda c, k, s: (0, 8 * c - (s - 8 * c) if c else s))
    a, b = (traj.secondary(e, measured([e])[e.stem]) for e in (same, back))
    assert (a["cos"], a["vel_r"]) == pytest.approx((1, 1))
    assert (b["cos"], b["vel_r"]) == pytest.approx((-1, -1))  # imagined motion mirrored about t0


def test_nearest_state_null_finds_a_time_shifted_copy(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    src = write(tmp_path / "a", init=0, C=7, grasp=False)
    copy = write(tmp_path / "b", init=0, t_shift=3, grasp=False)
    other = write(tmp_path / "b", init=1, C=7, grasp=False)
    ms = measured([copy])
    assert traj.rows(copy, ms[copy.stem], [src])["nearest"] == pytest.approx(0, abs=1e-9)
    assert traj.predictions(copy, ms[copy.stem], [src], 1)[3] == (src.stem, 11)
    assert traj.rows(copy, ms[copy.stem], [other])["nearest"][:, 0].mean() > 0.1
    with pytest.raises(ValueError, match="needs another episode"):
        traj.rows(copy, ms[copy.stem], [])


def test_time_shift_found_by_lag_scan_and_primary_stays_at_lag_0(tmp_path):
    res = {}
    for k in (2, 3):
        d = tmp_path / str(k)
        d.mkdir()
        # frame 0 is the t0 anchor; later imagined frames run k steps ahead
        eps = [write(d, init=i, imag=lambda c, kk, s, k=k: (0, s if kk == 0 else min(s + k, 40))) for i in range(2)]
        ms = measured(eps)
        scan = traj.lags(eps[0], ms[eps[0].stem])
        assert traj.LAGS[int(np.argmin(scan))] == k and scan.min() == pytest.approx(0, abs=1e-9)
        e, m, g = eps[0], ms[eps[0].stem], grid(eps[0])
        direct = np.mean([trajectory_metrics(e.it[c][g[c]], m["tr_imag"][c, g[c], 0],
                                             project(e.eef[e.it[c][g[c]]], e.cam))["ade"] for c in range(1, 5)])
        assert traj.rows(e, m, eps[1:])["imag"][:, 0].mean() == pytest.approx(direct)
        assert direct > 0.1
        out, _, _ = run.analyze(eps, ms, None, None)
        res[k] = out["suites"]["libero_10"]["traj"]
        assert res[k]["ade"]["imag"]["value"] > res[k]["lag_ade_secondary"][str(k)]["value"]
    assert res[2]["ade"]["imag"]["value"] != res[3]["ade"]["imag"]["value"]


def crossed(c, dxs):
    """Branches at chunk c for a crossed design: dxs[action seed][video seed] -> (chunk, dx, video, action)."""
    return [(c, dx, v, a) for a, row in enumerate(dxs) for v, dx in enumerate(row)]


def test_own_plan_advantage_known_answers(tmp_path):
    def one(name, **kw):
        d = tmp_path / name
        d.mkdir()
        e = write(d, branches=crossed(1, [[0.0, 0.05], [0.1, 0.15]]) + crossed(2, [[0.0, 0.1], [0.05, 0.15]]), **kw)
        return e, traj.own_plan(e, measured([e])[e.stem]), run.own_plan_result([e], measured([e]))
    e, own, res = one("own")
    assert own.shape == (2, 3)  # one row per branched state
    np.testing.assert_allclose(own[:, 0], own[:, 1])  # matched 0, crossed = spread
    assert (own[:, 1] > 1).all() and own[:, 2] == pytest.approx(0, abs=1e-9)
    assert res["verdict"] == "own-plan advantage" and res["underpowered"] and res["n_states"] == 2
    _, copy, _ = one("copy", br_imag=lambda b, k, s: (0, s, 0))  # every seed imagines the main execution
    assert copy[:, 0] == pytest.approx(0, abs=1e-9)
    (tmp_path / "mixed").mkdir()  # +D in one cluster; -D in the other, where each seed imagines the other's execution
    mixed = [write(tmp_path / "mixed", init=i, branches=crossed(1, [[0.0, 0.1]]),
                   br_imag=None if i == 0 else lambda b, k, s: (1, s, 1 - b)) for i in range(2)]
    res = run.own_plan_result(mixed, measured(mixed))
    assert res["advantage_px"]["value"] == pytest.approx(0, abs=1e-9) and res["verdict"] == "no advantage shown"
    d = tmp_path / "untestable"
    d.mkdir()
    e = write(d, branches=crossed(1, [[0.0, 0.001]]), rt=lambda c, k, s: (7, min(s + 3, 40)))
    res = run.own_plan_result([e], measured([e]))
    assert res["verdict"].startswith("untestable") and res["floor_px"]["value"] > res["spread_px"]["value"]


def natural_eps(d, dxs, br_imag=None, end=None):
    """Two episodes (two clusters) with the same crossed branches at chunk 2; their measures and the suite result."""
    eps = [write(d, init=i, branches=crossed(2, dxs), br_imag=br_imag) for i in range(2)]
    ms = measured(eps, end=end)
    return eps, ms, run.analyze(eps, ms, None, None)[0]["suites"]["libero_10"]["traj"]["natural_experiment"]


def test_natural_experiment_known_slopes(tmp_path):
    d0 = [0.0, 0.02, 0.04, 0.06]
    out = {}
    for name, dxs, br_imag in (
            ("own", [d0, d0], None),  # each seed imagines its own execution: b = 1
            ("perm", [d0, d0], lambda b, k, s: (1, s, 4 * (b // 4) + [1, 3, 0, 2][b % 4])),  # orthogonal: b = 0
            ("swap", [d0, [2 * x for x in d0]], lambda b, k, s: (1, s, (b + 4) % 8))):  # b_0 = 0.5, b_1 = 2
        (tmp_path / name).mkdir()
        out[name] = natural_eps(tmp_path / name, dxs, br_imag)[2]
    assert out["own"]["slope"]["value"] == pytest.approx(1, rel=1e-5) and out["own"]["verdict"] == "COUPLED"
    assert out["own"]["tracker_noise_px2"] == pytest.approx(0, abs=1e-12)
    assert out["own"]["reliability"] == pytest.approx([1, 1])
    assert out["perm"]["slope"]["value"] == pytest.approx(0, abs=1e-5) and out["perm"]["verdict"] == "DECOUPLED"
    # held fixed per action seed, then averaged: (0.5 + 2) / 2; pooling both seeds would give 0.8
    assert out["swap"]["slope"]["value"] == pytest.approx(1.25, rel=1e-5)
    assert (out["own"]["n_states"], out["own"]["n_branches"], out["own"]["underpowered"]) == (2, 16, True)
    (tmp_path / "bad").mkdir()
    e = write(tmp_path / "bad", branches=[(2, 0.0, 0, 0), (2, 0.02, 1, 0), (2, 0.04, 0, 1)])  # not crossed
    with pytest.raises(ValueError, match="crossed"):
        traj.natural(e, measured([e])[e.stem])


def test_natural_experiment_tracker_noise_correction(tmp_path):
    eb, er = 1.2, np.sqrt(2)
    # imagined endpoints: + / - eb px in x per video seed, orthogonal to the executed spread; real frames: + / - er px
    # by chunk, so G-track noise = var(er * (-1)^c over 5 chunks) / 2 axes = 0.48 er^2 = 0.96 = 4 eb^2 / 6 dof
    end = lambda w, s, code: np.array([eb * [1, -1, -1, 1][code % 4] if w == 1 else er * (-1) ** (s // 8 - 1), 0.0])
    eps, ms, r = natural_eps(tmp_path, [[0.0, 0.02, 0.04, 0.06]] * 2, end=end)
    assert traj.noise(eps, ms) == pytest.approx(0.48 * er ** 2) == r["tracker_noise_px2"]
    y = project(eps[0].br_eef[:4, -1], eps[0].cam)[:, 0]
    syy = ((y - y.mean()) ** 2).sum()
    assert r["slope_raw"]["value"] == pytest.approx(syy / (syy + 4 * eb ** 2), rel=1e-5)  # attenuated
    assert r["slope"]["value"] == pytest.approx(1, rel=1e-5)  # corrected


def test_degenerate_inputs_raise():
    with pytest.raises(ValueError, match="variance"):
        stats.pearson(np.zeros(6), np.arange(6))
    with pytest.raises(ValueError, match="zero displacement"):
        stats.cos(np.zeros(2), np.ones(2))
    with pytest.raises(ValueError, match="constant"):
        stats.kappa([1, 1, 1], [1, 1, 1])
    with pytest.raises(ValueError, match="finite"):
        stats.boot([1.0, np.nan], ["a", "b"], [0, 0])
    with pytest.raises(ValueError, match="both classes"):
        stats.balanced([1, 0], [1, 1])


def test_bootstrap_clusters_and_strata():
    strat = stats.boot([1, 1, 3, 3], list("abcd"), [0, 0, 1, 1])
    assert strat["value"] == 2 and strat["ci"] == pytest.approx([2, 2])  # strata keep their counts
    assert np.diff(stats.boot([1, 1, 3, 3], list("abcd"), [0] * 4)["ci"])[0] > 0
    c = stats.boot([1, 1, 1, 0], list("aaab"), [0] * 4)
    assert c["value"] == 0.5 and c["n"] == 4 and c["n_clusters"] == 2  # seeds averaged inside a cluster
    ratio = lambda s: s[:, 0] / s[:, 1]
    r = stats.boot_sums([[1, 1], [3, 1], [2, 2]], list("aab"), [0] * 3, ratio)  # clusters a: 4 / 2, b: 2 / 2
    assert r["value"] == 1.5 and r["n_clusters"] == 2 and r["ci"] == pytest.approx([1, 2])
    with np.errstate(divide="ignore"), pytest.raises(ValueError, match="finite"):
        stats.boot_sums([[1, 1], [1, 0]], list("ab"), [0, 0], ratio)  # a replicate of cluster b alone: 1 / 0


def test_tracker_gate_and_align_gate(tmp_path):
    eps = [write(tmp_path, init=i) for i in range(2)]
    assert run.track_gate(eps, measured(eps))["pass"]
    bad = run.track_gate(eps, measured(eps, bias=5.0))
    assert bad["real"]["eef_median_px"] == pytest.approx(5) and not bad["pass"] and bad["rt"]["pass"]
    assert run.align_gate(eps)["frac_offset0"] == 1
    (tmp_path / "s").mkdir()
    shifted = [write(tmp_path / "s", init=i, rt=lambda c, k, s: (7, min(s + 4, 40))) for i in range(2)]
    a = run.align_gate(shifted)
    assert a["frac_offset0"] == 0 and not a["pass"]


def test_cotracker_wrapper_query_format():
    import torch

    class Model:
        def __call__(self, video, queries):
            assert video.shape == (1, 4, 3, 8, 8) and queries.shape == (1, 2, 3) and (queries[0, :, 0] == 0).all()
            t = torch.arange(4.0)[None, :, None, None]  # [1, T, 1, 1]
            return queries[:, None, :, 1:] + t, None  # [1, T, N, 2]
    out = track.run(Model(), "cpu", np.zeros((4, 8, 8, 3), np.uint8), np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert out.shape == (4, 2, 2) and out[3, 1] == pytest.approx([6, 7])


def test_vlm_margins_and_question_table():
    assert vlm.margins(np.array([[2.0, 1.0], [0.0, 3.0]]), 0) == pytest.approx([1, -3])
    assert vlm.margins(np.array([[1.0, 4.0, 2.0]]), 2) == pytest.approx([-2])
    assert len(set(vlm.QUESTIONS.values())) == 17  # 20 conjuncts: soup, cheese (tasks 0/1 and 7), two mokas share
    assert vlm.QUESTIONS[(8, "on moka_pot_1 flat_stove_1_cook_region")] is vlm.MOKAS
    assert vlm.QUESTIONS[(2, "turnon flat_stove_1")][0] != vlm.QUESTIONS[(8, "turnon flat_stove_1")][0]  # two types


def test_ood_gate_only_keeps_questions_present_and_passing_in_the_factor():
    passed, failed = {"pass": True}, {"pass": False}
    overall = {"mug": passed, "bowl": passed, "stove": failed, "plate": passed}
    factor = {"bowl": passed, "stove": passed, "plate": failed}
    assert run.passing_questions(overall, factor) == {"bowl"}
    assert run.passing_questions(overall, {}) == set()
    assert run.passing_questions(overall, overall) == {"mug", "bowl", "plate"}


def test_gate_type_is_question_text_pooled_across_tasks(tmp_path):
    eps = [write(tmp_path, task=0), write(tmp_path, task=7)]
    g = goal.vlm_gate(eps, measured(eps))
    n = {q: g[q]["real"]["n"] for q in g}
    assert n["Is the alphabet soup can inside the basket?"] == 10  # 5 chunk ends from each task
    assert n["Is the tomato sauce inside the basket?"] == n["Is the cream cheese box inside the basket?"] == 5


def test_counted_moka_question_groups_both_pots(tmp_path):
    from types import SimpleNamespace
    ep = SimpleNamespace(task=8, objects=["moka_pot_1", "moka_pot_2"], meta={"predicates": [
        "(On moka_pot_1 flat_stove_1_cook_region)", "(On moka_pot_2 flat_stove_1_cook_region)", "(Turnon flat_stove_1)"]})
    assert [(e[0], cols) for e, cols in vlm.units(ep)] == [(vlm.MOKAS[0], [0, 1]), ("Is the stove on?", [2])]
    assert [(e[0], o) for e, o in vlm.hold_units(ep)] == [("Is the robot holding the moka pot?", [0, 1])]


# ---------------------------------------------------------------- goal, gates, buckets, events

def test_goal_2x2_persistence_and_flip_subset(tmp_path):
    plant = {(0, 2): 1, (0, 3): 1, (0, 4): 1, (1, 4): 1}  # (bit, chunk) -> imagined label at chunk end

    def code(c, k, s, content, bits):
        return sum(plant.get((b, c), 0) << b for b in (0, 1)) if k == F - 1 else 0
    e = write(tmp_path, code=code)
    out = goal.goal([e], measured([e]), keep_all([e]))
    t = out["types"]
    assert {k: t[Q_IN]["imag"][k] for k in ("tp", "fp", "fn", "tn")} == {"tp": 2, "fp": 1, "fn": 0, "tn": 2}
    assert {k: t[Q_IN]["persist"][k] for k in ("tp", "fp", "fn", "tn")} == {"tp": 1, "fp": 0, "fn": 1, "tn": 3}
    assert t[Q_IN]["imag"]["kappa"] == pytest.approx((0.8 - 0.48) / 0.52)
    assert (t[Q_IN]["imag_flip"]["tp"], t[Q_IN]["imag_flip"]["n"]) == (1, 1)
    assert (t[Q_IN]["persist_flip"]["fn"], t[Q_CLOSE]["persist_flip"]["fn"]) == (1, 1)
    assert (t[Q_CLOSE]["imag"]["tp"], t[Q_CLOSE]["imag"]["tn"]) == (1, 4)
    assert out["agree_imag_minus_persist"]["value"] == pytest.approx(0.1)
    assert out["agree_imag_minus_persist_flip"]["value"] == pytest.approx(1.0)
    plant[(0, 2)] = 0
    e2 = write(tmp_path, code=code)
    t2 = goal.goal([e2], measured([e2]), keep_all([e2]))["types"]
    assert (t2[Q_IN]["imag"]["fp"], t2[Q_IN]["imag"]["tn"]) == (0, 3)


def test_same_env_step_is_asserted(tmp_path):
    e = write(tmp_path)
    m = measured([e])[e.stem]
    with pytest.raises(ValueError, match="same env step"):
        goal.actual(e, m | {"goal_t": m["goal_t"] - 1})
    with pytest.raises(ValueError, match="latent-end frames"):
        traj.events(e, m | {"hold_ck": m["hold_ck"][1:]}, [(0, [0])])


def test_timing_tolerant_bucket_rate(tmp_path):
    early = lambda c, k, s, content, bits: 3 if (k == F - 1 and c == 3) else 0  # goal imagined at chunk 3's end only
    eps = [write(tmp_path, init=0, code=early), write(tmp_path, init=1, goal_from=(30, None), code=early)]
    ms = measured(eps)
    rows, _ = goal.bucket_rows(eps, ms, keep_all(eps), goal.truncation(eps))
    assert (rows[0]["rate_imag"], rows[0]["rate_imag_tol"]) == (0.25, 0.0)  # success: goal true at the next end
    assert (rows[1]["rate_imag"], rows[1]["rate_imag_tol"]) == (0.25, 0.25)  # failure: never true
    p = run.analyze(eps, ms, None, None)[0]["suites"]["libero_10"]["buckets"]["primary_nonterminal_rate"]
    assert (p["success"]["rate_imag"]["value"], p["success"]["rate_imag_tol"]["value"]) == (0.25, 0)
    assert (p["fail"]["rate_imag_tol"]["value"], p["fail"]["imag_minus_real_tol"]["value"]) == (0.25, 0.25)


def _bucket_eps(d, drop_close_on_real=False):
    no_close = lambda c, k, s, content, bits: int(content >= 30) if k == F - 1 else 0  # In only, never Close
    rc = (lambda c, k, s, bits: bits(s) & ~2) if drop_close_on_real else None  # real frames: Close never seen
    ahead = lambda c, k, s, content, bits: 3 if (k == F - 1 and c == 2) else (int(content >= 30) if k == F - 1 else 0)
    late = lambda c, k, s, content, bits: 3 if (k == F - 1 and c == 5) else 0
    return [write(d, init=0, real_code=rc), write(d, init=1, code=no_close, real_code=rc),
            write(d, init=2, goal_from=(30, None), code=ahead, real_code=rc),
            write(d, init=3, goal_from=(30, None), real_code=rc),
            write(d, init=4, C=7, goal_from=(30, None), code=late, real_code=rc)]


def test_buckets_known_counts_truncation_and_null(tmp_path):
    eps = _bucket_eps(tmp_path)
    ms = measured(eps)
    b = run.analyze(eps, ms, None, None)[0]["suites"]["libero_10"]["buckets"]
    assert b["truncation_steps"] == {"9": 41.0} and b["inference"].startswith("descriptive")
    assert b["any_chunk_secondary"]["imag"] == {"goal1_success1": 1, "goal1_success0": 1,
                                                 "goal0_success1": 1, "goal0_success0": 2}
    assert b["any_chunk_secondary"]["real_null"] == {"goal1_success1": 2, "goal1_success0": 0,
                                                     "goal0_success1": 0, "goal0_success0": 3}
    fail = b["primary_nonterminal_rate"]["fail"]
    assert fail["rate_imag"]["value"] == pytest.approx(0.25 / 3) and fail["rate_real"]["value"] == 0
    assert fail["rate_imag"]["ci"] is None  # ID: descriptive (A6)
    assert b["primary_nonterminal_rate"]["success"]["rate_imag"]["value"] == 0
    assert {k: v["n"] for k, v in b["traj_ade_by_bucket"].items()} == {
        "goal1_success1": 1, "goal1_success0": 1, "goal0_success1": 1, "goal0_success0": 2}
    rows, _ = goal.bucket_rows(eps, ms, keep_all(eps), {9: np.inf})
    assert rows[4]["any_imag"]  # without the truncation the late failure counts as imagined goal


def test_vlm_gate_drops_a_failing_type_and_buckets_change(tmp_path):
    eps = _bucket_eps(tmp_path, drop_close_on_real=True)
    s = run.analyze(eps, measured(eps), None, None)[0]["suites"]["libero_10"]
    assert s["dropped_types"] == [Q_CLOSE] and s["gates"]["vlm"]["all"][Q_CLOSE]["real"]["ba"] == 0.5
    assert s["buckets"]["any_chunk_secondary"]["imag"]["goal1_success0"] == 2  # In alone now labels the failures
    assert list(s["goal"]["types"]) == [Q_IN]


def test_fpr_gate_needs_50_negatives(tmp_path):
    rc = lambda c, k, s, bits: bits(s) | 2 if (k == F - 1 and c == 0) else bits(s)  # false 'closed' at chunk 0
    out = {}
    for n_never in (6, 7):  # never-closed episodes, 7 negative chunk ends each, + one closed one with 4 negatives
        d = tmp_path / str(n_never)
        d.mkdir()
        eps = [write(d, init=i, C=7, goal_from=(30, None), real_code=rc) for i in range(n_never)]
        eps.append(write(d, init=n_never, C=7, goal_from=(30, 36)))
        out[n_never] = goal.vlm_gate(eps, measured(eps))[Q_CLOSE]
    few, enough = out[6]["real"], out[7]["real"]
    assert (few["n_neg"], few["fpr"], few["fpr_gate"], few["ok"]) == (46, pytest.approx(6 / 46), "insufficient", True)
    assert (enough["n_neg"], enough["fpr"], enough["fpr_gate"], enough["ok"]) == (53, pytest.approx(7 / 53), False, False)
    assert enough["ba"] > 0.85 and out[6]["pass"] and not out[7]["pass"]


def test_grasp_release_timing_in_units_of_4_steps(tmp_path):
    out = {}
    for lead in (0, 4):
        d = tmp_path / str(lead)
        d.mkdir()
        hold = np.zeros(41, bool)
        hold[14:30] = True
        code = lambda c, k, s, content, bits, lead=lead: int(content >= 30) | (int(content >= 36) << 1) | (
            int(hold[min(s + lead, 40)]) << 2)
        e = write(d, code=code)
        out[lead] = traj.events(e, measured([e])[e.stem], [(0, [0])])
    assert out[0]["grasp"]["err"] == [0.0] and out[0]["release"]["err"] == [0.0]
    assert out[4]["grasp"]["err"] == [-1.0] and out[4]["release"]["err"] == [-1.0]
    assert out[4]["grasp"]["missed"] == out[4]["grasp"]["spurious"] == 0


# ---------------------------------------------------------------- blindness, manual gate, result file

def mark(e):
    """A 2x2 white marker in the stored top-left corner of every frame, so orientation is visible."""
    from PIL import Image
    for s in ("imag", "real", "rt"):
        fr = frames(e.jpg[s].ravel(), e.cam).copy()
        fr[:, :2, :2] = 255
        out = []
        for f in fr:
            b = io.BytesIO()
            Image.fromarray(f).save(b, "JPEG", quality=95)
            out.append(b.getvalue())
        e.jpg[s] = np.array(out, object).reshape(e.jpg[s].shape)
    return e


def test_vlm_sees_only_one_frame_source_and_the_question(tmp_path):
    e = write(tmp_path, imag=lambda c, k, s: (6, s))  # imagined frames distinguishable from real / rt
    mark(e)
    calls = []
    run.measure(e, fake_track(e), fake_vlm(calls))
    assert e.cam["flip"] == "both" and all((f[:, -2:, -2:] > 200).all() for f, _ in calls)  # marker now bottom-right
    fr = {s: upright(frames(e.jpg[s].ravel(), e.cam), e.cam) for s in ("imag", "real", "rt")}  # VLM input: upright
    entries = set(vlm.QUESTIONS.values()) | {entry for entry, _ in vlm.hold_units(e)}
    for f, entry in calls:
        assert entry in entries and f.ndim == 4
        assert sum(all((x == fr[s]).all(axis=(1, 2, 3)).any() for x in f) for s in fr) == 1
    imag_calls = [f for f, _ in calls if (decode(f)[0] == 6).all()]
    assert np.array_equal(imag_calls[0], fr["imag"].reshape(5, F, 32, 32, 3)[:, -1])


def test_upright_undoes_the_camera_flip():
    pt = np.array([0.16875, 0.09375, 0.5])  # pinhole pixel (20, 18): integer, so every flip is exact
    x0, y0 = project(pt, CAM | {"flip": "none"}).astype(int)
    assert (x0, y0) == (20, 18)
    for flip in FLIPS:
        cam = CAM | {"flip": flip}
        x, y = project(pt, cam).astype(int)
        fr = np.zeros((2, 32, 32, 3), np.uint8)
        fr[:, y, x] = 255
        up = upright(fr, cam)
        assert up[:, y0, x0].all() and up.sum() == 2 * 3 * 255 and up.flags["C_CONTIGUOUS"]


def test_manual_page_is_blind_and_scorer_known_answer(tmp_path):
    eps = [write(tmp_path, init=i, imag=lambda c, k, s: (6, min(s + 8, 40))) for i in range(3)]
    ms = measured(eps)
    eps = [mark(e) for e in eps]
    html, key = manual.build(eps, ms)
    assert 0 < len(key["frames"]) <= 120 and all(v <= 30 for v in key["strata"].values())
    assert {f["source"] for f in key["frames"].values()} == {"imag", "rt"}
    import base64
    for e in eps:
        assert e.stem not in html
        assert not any(base64.b64encode(j).decode() in html for j in e.jpg["real"])
    assert "success" not in html and "source" not in html
    import re
    from PIL import Image
    shown = dict(re.findall(r'"id": "(f\d+)", "img": "([^"]+)"', html))
    assert shown.keys() == key["frames"].keys()
    by_stem = {e.stem: e for e in eps}
    for fid, f in key["frames"].items():  # each image is its imagined / rt chunk-end frame, upright
        e = by_stem[f["stem"]]
        want = upright(frames([e.jpg[f["source"]][f["chunk"], -1]], e.cam), e.cam)[0]
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(shown[fid]))).convert("RGB"))
        assert np.array_equal(img, want) and (img[-2:, -2:] > 200).all()  # marker bottom-right (flip "both")
    keep = keep_all(eps)
    agree = {fid: {u["q"]: (u["positive"] if u["vlm"] else "No") for u in f["units"]} for fid, f in key["frames"].items()}
    flip = {fid: {q: ("No" if a == "Yes" else "Yes") for q, a in v.items()} for fid, v in agree.items()}
    assert manual.score(key, agree, keep)["libero_10"]["pass"]
    assert manual.score(key, agree, keep)["libero_10"]["imag"]["kappa"] == pytest.approx(1)
    assert not manual.score(key, flip, keep)["libero_10"]["pass"]


def test_result_file_per_suite_never_pooled_cli_overlays_explain(tmp_path, capsys):
    d = tmp_path / "episodes"
    d.mkdir()
    eps = [write(d, init=i) for i in range(3)]
    cats = ["Light", "Light", "Noise"]  # OOD factor from each json's category
    eps += [write(d, suite="libero_plus", init=i, variant=f"_{c.lower()}_{i}", category=c,
                  goal_from=(30, 36 if i else None)) for i, c in enumerate(cats)]
    out = tmp_path / "out"
    (out / "measures").mkdir(parents=True)
    for e, m in measured(eps).items():
        np.savez_compressed(out / "measures" / f"{e}.npz", **m)
    from corr2.vlm import TASKS
    wrong = {"libero_10": [{"name": f"{TASKS[9]}_{c.lower()}_{i}", "category": "Light"} for i, c in enumerate(cats)]}
    (tmp_path / "classes.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="disagrees with --classes"):
        run.main(["analyze", "--episodes", str(d), "--out", str(out), "--classes", str(tmp_path / "classes.json")])
    classes = {"libero_10": [{"name": f"{TASKS[9]}_{c.lower()}_{i}", "category": c} for i, c in enumerate(cats)]}
    (tmp_path / "classes.json").write_text(json.dumps(classes))
    run.main(["analyze", "--episodes", str(d), "--out", str(out), "--classes", str(tmp_path / "classes.json")])
    res = json.loads((out / "result.json").read_text())
    assert set(res) == {"meta", "suites"} and set(res["suites"]) == {"libero_10", "libero_plus"}

    def stats_in(x, where):
        if isinstance(x, dict):
            if "ci_type" in x:
                yield where, x
            for k, v in x.items():
                yield from stats_in(v, where + [k])
    assert not list(stats_in(res["meta"], []))
    found = list(stats_in(res["suites"], []))
    assert found and all(st["n"] <= res["suites"][w[0]]["n_episodes"] for w, st in found)
    ood = res["suites"]["libero_plus"]
    assert set(ood["gates"]["vlm"]) == {"all", "Light", "Noise"}
    assert set(ood["buckets"]["any_chunk_secondary"]["by_factor"]) == {"Light", "Noise"}
    assert res["suites"]["libero_10"]["gates"]["manual"] == "pending"
    assert len(list((out / "overlays").glob("*.png"))) == 6
    assert (out / "manual.html").exists() and (out / "manual_key.json").exists()
    explain.main(["--episodes", str(d), "--out", str(out), "--stem", eps[0].stem])
    text = capsys.readouterr().out
    assert "chunk 4" in text and "imag: ADE 0.000" in text and "nearest state = libero_10_t09_i0" in text
