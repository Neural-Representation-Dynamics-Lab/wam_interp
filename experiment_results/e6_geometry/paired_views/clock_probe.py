"""Reproduce the sensor alignment check on the first ordinary slot without fitting a reader."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cohorts import POLICIES, digest, load, require
from render import image, model_view, read_case


def measure(env, row, resolution, roots):
    import mujoco
    from measurement_clock import restore_measurements
    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
    from wam_interp.experiments.corr_capture import jpg

    meta, states, _, eef, _, actual = read_case(roots, row)
    model = env.sim.model._model
    site = env.env.robots[0].eef_site_id
    order = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    for i, state in enumerate(states):
        # Match the three positions and the rounding used for the original camera diagnostic.
        for shift in (0, -2, -1):
            if shift == 0:
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
            elif shift == -2:
                data = env.sim.data
                mujoco.mj_integratePos(model, data.qpos, data.qvel, -2 * model.opt.timestep)
                env.sim.forward()
            else:
                restore_measurements(env, state, meta["objects"], cached=True)
            pixels = env.sim.render(camera_name="agentview", width=resolution, height=resolution)[::order]
            frame = image(jpg(model_view(row["model"], pixels)), meta["camera"])
            delta = np.abs(frame.astype(float) - actual[i])
            hand = np.abs(env.sim.data.site_xpos[site] - eef[i]).max() * 1e6
            yield str(shift), (round(hand, 3), round(delta.mean(), 5), int(delta.max()))


def check(manifest):
    import corr2_capture as cc
    from wam_interp.evaluations.LIBERO.environment import create_libero_environment

    data = Path(__file__).resolve().parents[1] / "numbers"
    expected = load(data / "clock_probe.json")
    index = manifest / "index.json"
    require(digest(index) == load(data / "full_targets.json")["manifest"], "Study manifest")
    roots = load(manifest / "roots.json")
    rows = [
        r
        for r in load(index)
        if r["split"] == "prospective" and r["suite"] == "idb" and r["task"] == r["slot"] == 0
    ]
    require(sorted(r["model"] for r in rows) == sorted(POLICIES), "Need all five policies")
    require({r["seed"] for r in rows} == {600000}, "Different seed")
    task = cc._get_suite("libero_10").get_task(0)
    sizes = {cc.PROTOCOL[r["model"]]["camera_resolution"] for r in rows}
    records = {s: [] for s in ("0", "-1", "-2")}
    for res in sorted(sizes):
        env = create_libero_environment(task, res, rows[0]["seed"])
        try:
            env.reset()
            env.env.visualize(vis_settings={k: False for k in env.env._visualizations})
            for row in rows:
                if cc.PROTOCOL[row["model"]]["camera_resolution"] == res:
                    for shift, sample in measure(env, row, res, roots):
                        records[shift].append(sample)
        finally:
            env.close()
    for shift, measurements in records.items():
        require(len(measurements) == expected["n"] == 20, "Camera diagnostic coverage")
        hand, mean, peak = np.asarray(measurements).T
        statistics = dict(
            mean_eef_um=hand.mean(),
            max_eef_um=hand.max(),
            mean_abs_pixel=mean.mean(),
            max_abs_pixel=peak.max(),
        )
        print("Position shift", shift, {k: float(v) for k, v in statistics.items()}, flush=True)
        for name, value in statistics.items():
            np.testing.assert_allclose(value, expected["steps"][shift][name], atol=1e-10, rtol=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--manifest", required=True, type=Path)
    check(cli.parse_args().manifest)
