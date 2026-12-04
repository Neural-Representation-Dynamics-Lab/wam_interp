"""CPU checks for the imagined-vs-actual trajectory recorder and analysis."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wam_interp.experiments.traj import SHIFTS, TrajRecorder, analyze, cross_fit, load_episodes, ridge, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 20))
    w = rng.normal(size=(20, 3))
    predict = ridge(x[:200], x[:200] @ w + 1.5)
    assert np.allclose(predict(x[200:], 1e-6), x[200:] @ w + 1.5, atol=1e-3)


def test_cross_fit_never_sees_the_held_out_fold():
    x = np.ones((40, 5))
    fold = np.arange(40) % 4
    y = fold[:, None].astype(float)
    _, rows, _ = cross_fit(x, y, fold, {}, [1.0])
    for f in range(4):
        assert np.allclose(rows[fold == f], np.mean([g for g in range(4) if g != f]))


def test_off_grid_replan_fails():
    rec = TrajRecorder(SimpleNamespace(condition_layers=(0,)), lambda o: None, lambda a: a, Path("/tmp/unused"),
                       stride=4, sib_offset=1, alt_offset=2, swap_prompt=None)
    obs = SimpleNamespace(state={"eef_position": np.zeros(3), "gripper_position": np.zeros(2)})
    rec.begin(obs)
    rec.step(obs)
    with pytest.raises(ValueError, match="off the 4-step frame grid"):
        rec.replan(None, 0, SimpleNamespace(tokens_per_frame=1), None)


def _res(m=12, n=8):
    rng = np.random.default_rng(1)
    act = rng.normal(size=(m, n, 3)) * 0.05
    shift = np.stack([act if d == 0 else act + 0.1 for d in SHIFTS], axis=1)
    return {"ep": np.arange(m) // 2, "act": act, "offs": 4 * np.arange(1, n + 1), "img": act.copy(),
            "sib": rng.normal(size=act.shape) * 0.05, "fc": act * 0.5, "task_mean": act * 0.2, "real": act.copy(),
            "cmd": act * 3, "ko": rng.normal(size=act.shape), "alt": act * 2.9, "act_wid": rng.normal(size=(m, n)),
            "img_wid": np.zeros((m, n)), "real_wid": rng.normal(size=(m, n)), "shift": shift,
            "cal_idx": np.array([], int), "sigmas": np.array([0.5, 1.0]), "probe_r2": [0.9, 0.8],
            "task": np.arange(m) % 2, "t": np.zeros(m, int), "velocity": act * 0.7, "task_mean_wid": np.zeros((m, n)),
            "nearest": act * 0.3, "fold": np.arange(m) // 2 % 3, "s_eef": rng.normal(size=(m, 3)) * 0.05,
            "s_wid": rng.normal(size=m) * 0.01}


def test_summary_on_a_perfect_imagination():
    res = _res()
    res["img_wid"] = res["act_wid"]
    out = summarize(res, n_boot=50, n_perm=20)
    assert all(e[0] < 1e-9 for e in out["error_cm"]["img"])
    assert out["cos"]["img"]["32"][0] == pytest.approx(1.0)
    assert out["departure_corr"]["img"]["obs"][0] == pytest.approx(1.0)
    assert abs(out["departure_corr"]["img"]["null"][0]) < 0.5
    assert out["abs_departure_corr"]["img"]["obs"][0] == pytest.approx(1.0)
    assert out["abs_departure_r2"]["img"] == pytest.approx(1.0)
    assert out["commanded_cos"]["img|cmd"][0] == pytest.approx(1.0)
    assert out["time_shift"]["picked_on_even"] == 0 and out["time_shift"]["odd_error_zero"] < 1e-9
    assert out["error_cm"]["persistence"][-1][0] == pytest.approx(
        float(np.mean(100 * np.linalg.norm(res["act"][:, -1], axis=-1))))


@pytest.mark.parametrize("condition", ["denoise:0", "denoise:0|shift=noise:2"])
def test_record_end_to_end_with_fake_simulator(monkeypatch, tmp_path, condition):
    """--record through the real episode loop (fake LIBERO), then the full analysis on its files."""
    from wam_interp.evaluations.LIBERO import runner as libero_runner
    from wam_interp.types import EnvironmentObservation

    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_kv_sweep as kv

    rng = np.random.default_rng(0)
    eef = [np.zeros(3)]

    def observation(*args, **kwargs):
        cams = {k: rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for k in ("agentview", "wrist")}
        eef[0] = eef[0] + rng.normal(size=3) * 0.01
        state = {"eef_position": eef[0].copy(), "eef_quaternion": np.array([0, 0, 0, 1.0]),
                 "gripper_position": np.array([0.02, -0.02])}
        return EnvironmentObservation(cams, state, "task zero", {})

    tasks = [SimpleNamespace(language=f"task {i}", name=f"task_{i}") for i in range(2)]
    suite = SimpleNamespace(n_tasks=2, get_task=lambda i: tasks[i])

    def step(env, action, **kwargs):
        return SimpleNamespace(observation=observation(), reward=0.0, done=False, success=False, info={})

    monkeypatch.setattr(libero_runner, "_get_suite", lambda name: suite)
    monkeypatch.setattr(libero_runner, "initial_states_for_task", lambda *a: [0, 1, 2])
    monkeypatch.setattr(libero_runner, "create_libero_environment", lambda *a: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(libero_runner, "reset_to_initial_state", lambda *a, **k: observation())
    monkeypatch.setattr(libero_runner, "step_libero", step)
    monkeypatch.setattr(kv, "suite_instructions", lambda suites: {s: [t.language for t in tasks] for s in suites})

    args = kv.parse_args(["--smoke-test", "--experiment", "none", "--suites", "libero_goal", "--task-ids", "0", "1",
                          "--closed-loop-trials", "3", "--closed-loop-first-trial", "1", "--closed-loop-max-steps", "24", "--prefix-steps", "8",
                          "--action-horizon", "8", "--steps", "3", "--num-steps-wait", "1", "--record",
                          "--closed-loop-conditions", condition, "--record-swap"])
    args.device, args.dtype = "cpu", "float32"
    adapter, _ = kv.load_adapter(args)
    kv.run_closed_loop(args, adapter, [], tmp_path)

    paths = sorted(tmp_path.rglob("traj/ep*.npz"))
    assert len(paths) == 6
    trials = json.loads(next(tmp_path.rglob("libero_libero_goal*.json")).read_text())["tasks"][0]["trials"]
    assert [(r["trial_index"], r["initial_state_index"]) for r in trials] == [(1, 1), (2, 2), (3, 0)]
    with np.load(paths[0]) as d:
        assert d["eef"].shape == (25, 3) and d["t"].tolist() == [0, 8, 16]
        assert d["x0"].shape[:2] == (3, d["real"].shape[1]) and d["x0"].shape[2] == d["real"].shape[2] - 1
        assert len(d["real"]) == 25 - 9 + 1 and d["calib"].shape[0] == 4 and d["alt"].shape == (3, 8, 7)
        assert d["swap"].shape == d["lswap"].shape == d["cmd"].shape and d["don"].shape == d["x0"].shape
        assert np.isnan(d["lswap"]).all() and np.isnan(d["dcal"]).all()          # first episode: no donor yet
    with np.load(paths[1]) as d:
        assert np.isfinite(d["lswap"]).all() and np.isfinite(d["dcal"][0]).all() and d["dcal"].shape[1] == 2
        assert ("cx0" in d and d["ccmd"].shape == d["cmd"].shape) == ("shift" in condition)

    res = analyze(load_episodes(tmp_path), n_folds=2, lams_rel=[1e-2, 1.0])
    assert res["img"].shape == res["act"].shape == (18, 8, 3)
    out = summarize(res, n_boot=20, n_perm=5)
    assert out["chunks"] == 18 and len(out["error_cm"]["img"]) == 8 and "calibration_cm" in out
    assert set(out["swap"]) == {"task", "layout"} | ({"clean_image"} if "shift" in condition else set())
    assert out["probe_check"]["0.2"]["n"] > 0

    with pytest.raises(SystemExit, match="native condition"):
        kv.attach_recorder(args, object(), None, adapter, None, tmp_path, None)


def test_absolute_departures_ignore_a_shared_start_offset():
    """Readout = the task's typical future, no foresight: displacement departures still correlate (both
    contain -start offset); absolute departures do not."""
    from wam_interp.experiments.traj import task_mean

    rng = np.random.default_rng(2)
    m, n = 400, 8
    task, t, fold = np.arange(m) % 4, np.zeros(m, int), np.arange(m) // 4 % 5
    s_eef = rng.normal(size=(m, 3)) * 0.05
    act = rng.normal(size=(m, 1, 3)) * 0.01 - s_eef[:, None] + np.zeros((m, n, 3))   # arms converge to the same place
    img = rng.normal(size=(m, 1, 3)) * 0.01 - s_eef[:, None] + np.zeros((m, n, 3))
    res = _res(m, n) | {"ep": np.arange(m), "act": act, "img": img, "task": task, "t": t, "fold": fold,
                        "s_eef": s_eef, "task_mean": task_mean(act, task, t, fold)}
    out = summarize(res, n_boot=20, n_perm=20)
    assert out["departure_corr"]["img"]["obs"][0] > 0.9
    assert abs(out["abs_departure_corr"]["img"]["obs"][0]) < 0.15
