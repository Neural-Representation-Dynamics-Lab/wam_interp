"""No model, simulator, network connection or local study folder required."""
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1] / "experiment_results" / "e6_goal_readers"


@pytest.mark.parametrize(
    "program", ["check_math.py", "verify.py", "resample.py", "resample_change.py"]
)
def test_release_runs_offline_from_an_unrelated_working_directory(tmp_path, program):
    subprocess.run([sys.executable, "-B", str(ROOT / program)], check=True, cwd=tmp_path)
    assert not list(tmp_path.iterdir())


def _module(name):
    # The reports work in a plain checkout. Import without touching the package search path.
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(name, ROOT / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cutoff_ties_and_selective_denominators():
    rule = _module("stop_rule")
    thresholds = rule.conservative_calibration(
        list(range(100)) + [100, 101] * 25, [1] * 100 + [0] * 50
    )
    assert thresholds["negative_below"] == 9
    assert thresholds["positive_above"] == 101
    assert rule.answer(9, thresholds) == rule.answer(101, thresholds) == -1
    assert rule.answer(101, thresholds, False) == 0
    labels = [0, 0, 0, 1, 1, 1]
    samples = [2, 10, 102, 105, 102, 3]
    every = rule.summarize(samples, labels, thresholds, False)
    selected = rule.summarize(samples, labels, thresholds)
    assert every["fp"] == selected["fp"] == 1
    assert every["answered_fpr"] == pytest.approx(1/3)
    assert selected["answered_fpr"] == pytest.approx(1/2)
    assert selected["lower_ba"] <= selected["answered_ba"] <= selected["upper_ba"]
    empty = rule.summarize([50, 50], [0, 1], thresholds)
    assert empty["answered_ba"] is None and empty["all_pooled"] is False


def test_orientation_is_global_and_rgb_differences_are_signed():
    import numpy as np

    orient = _module("orient_reader")
    stop = _module("stop_reader")
    left = np.zeros((128, 128, 3), dtype=np.uint8)
    left[:13, :47, :] = 255
    incoming = left[:, ::-1].copy()
    pictures = np.stack([incoming, incoming, left])
    decision = orient.choose(pictures, np.array([5, 5, 5]), {5: left.astype(float)})
    assert decision["selected"] == "left_right"
    assert decision["tasks"]["5"]["wins"] == [1, 2, 0, 0]
    aligned = orient.orient(pictures, decision["selected"])
    assert np.array_equal(aligned[0], left) and np.array_equal(aligned[-1], incoming)
    assert np.array_equal(orient.orient(aligned, "left_right"), pictures)
    assert stop.pixels(incoming, left) == pytest.approx(255 * 2 * 13 * 47 / 128**2)
    assert stop.pixels(incoming, left) == stop.pixels(left, incoming)


def test_rise_is_the_change_in_conjunction_and_book_has_one_requirement():
    import numpy as np

    stop = _module("stop_reader")
    t0 = np.zeros((2, 17))
    t1 = np.zeros_like(t0)
    # The limiting requirement changes. Taking the minimum of two rises would be wrong.
    t0[0, :2] = (1, 8)
    t1[0, :2] = (6, 4)
    t0[1, 10], t1[1, 10] = 2, 20
    t1[1, 0] = -100
    rgb = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    z = stop.scores(rgb, rgb, t0, t1, np.zeros(17), np.array([0, 5]), {})
    np.testing.assert_equal(z["level"], [4, 10])
    np.testing.assert_equal(z["rise"], [3, 8])


def test_matched_credit_weights_the_variant_and_gives_half_for_a_tie():
    import numpy as np

    stop = _module("stop_reader")
    truth = [dict(pair=1, side="a", label=i == 0) for i in range(4)]
    truth += [dict(pair=1, side="b", label=i) for i in (0, 1)]
    truth += [dict(pair=2, side="a", label=0)]
    r = stop.within_sides(truth, np.array([2, 0, 1, 2, 5, 1, 8]))
    assert (r["wins"], r["ties"], r["losses"]) == (2, 1, 1)
    assert r["variants"] == 2 and r["comparisons"] == 4
    assert r["share"] == pytest.approx((2.5/3 + 0)/2)


def test_generator_ordering_is_symmetric_and_distinct_from_picking_both():
    import numpy as np

    match = _module("preference_match")
    # Signed vote shares, hard score gaps and soft score gaps for the same two generators.
    first = np.array([[.2, 3, 1], [.2, 1, 1], [.1, 1, 1]])
    second = np.array([[-.2, 2, 4], [-.3, 2, 1], [.1, 2, 1]])
    result = match.counts(first, second)
    assert np.array_equal(result, match.counts(-first, -second))
    assert np.array_equal(result, match.counts(second, first))
    all_cases, switches = result.sum(axis=0)
    # Both scores favor the same generator every time, even when the gap ranks correctly.
    assert match.describe(switches)["winners"][2] == [2, 2]
    assert match.describe(switches)["winners"][0] == [0, 0]
    assert match.credit(switches) == pytest.approx([.5, .25, -.25])
    assert match.credit(all_cases) == pytest.approx([.5, 1/3, -1/6])


def test_reader_error_bounds_against_every_binary_assignment():
    from itertools import product

    rules = _module("reading_bounds")
    # Check both pooled and disjoint-group limits, including a group with no changes.
    n = 4
    for truth, reading in product(range(1, 2**n), range(2**n)):
        for masks, budgets in [([15], [1]), ([3, 12], [0, 1]), ([1, 14], [1, 2])]:
            items = [
                (s.bit_count(), (s & truth).bit_count(), (s & truth & reading).bit_count(),
                 (s & ~truth & reading).bit_count(), k)
                for s, k in zip(masks, budgets, strict=True)
            ]
            result = rules.limits(items)
            feasible = [
                x for x in range(2**n)
                if all(((x ^ reading) & s).bit_count() <= k
                       for s, k in zip(masks, budgets, strict=True))
            ]
            hits = [(x & truth).bit_count() for x in feasible]
            errors = [(x ^ truth).bit_count() for x in feasible]
            f1 = [2 * (x & truth).bit_count() / (truth.bit_count() + x.bit_count())
                  for x in feasible]
            assert result["hits"] == [min(hits), max(hits)]
            assert result["disagreements"] == [min(errors), max(errors)]
            assert result["f1"] == [min(f1), max(f1)]


def test_any_grade_rule_must_pay_for_abstentions_on_negatives():
    f = _module("grade_limit")
    # Answering the larger mixed cell yes gives 9 hits and one false alarm.
    # Withholding the other mixed cell would raise FPR from 1/50 to 1/49.
    out = f.bound([[9, 1, 1], [1, 1, 1], [0, 48, 1]])
    assert out["ratio"] == "47/50"
    assert (out["tp"], out["fp"], out["skipped_negative"]) == (9, 1, 0)
    assert f.bound([[5, 5, 3]])["ratio"] == "1/2"
    with pytest.raises(ValueError):
        f.bound([[0, 10, 1]])
    with pytest.raises(ValueError):
        f.histogram([1, 1], [(5,)])


def test_four_reader_features_do_not_mix_adjacent_instants(monkeypatch):
    import numpy as np

    monkeypatch.setitem(sys.modules, "grade_limit", _module("grade_limit"))
    rule = _module("rating_transfer")
    data = {k: np.array([[[1., 1.], [5., 4.5]]]) for k in rule.ORDER}
    data["ia"][0, 1] = [4., 4.]
    feat = rule.features(data)
    assert feat.shape == (1, 2, 8)
    assert np.all(feat[0, 0] == 0)
    assert list(feat[0, 1]) == [.75, .875, .875, .875, 0, 1, 1, 1]
    model = dict(slopes=[0.]*8, intercept=0., strict_logit=0.)
    answer = rule.predict(feat, dict(end=model, pair=model))
    assert answer["jv"].tolist() == [[False, True]]
    assert answer["end"].all() and not answer["end_strict"].any()
    data["ia"][0, 1, 1] = np.nan
    with pytest.raises(ValueError):
        rule.features(data)


def test_video_setting_effects_separate_two_dimensions(monkeypatch):
    import numpy as np

    monkeypatch.setitem(sys.modules, "rewardbench", _module("rewardbench"))
    f = _module("factor_stats")
    effects = f.effects(np.array([[1, 4, 5, 8], [1, 4, 5, 11]]))
    assert effects["frames_256"].tolist() == [4, 4]
    assert effects["pixels_8"].tolist() == [3, 3]
    assert effects["frames_512"].tolist() == [4, 7]
    assert effects["interaction"].tolist() == [0, 3]


def test_lookup_cannot_label_identical_or_reverse_pairs_both_ways(monkeypatch):
    monkeypatch.setitem(sys.modules, "grade_limit", _module("grade_limit"))
    cut = _module("lookup_limit")
    # Three directed edges in a cycle. A single fixed binary rule can only
    # get one direction right, despite all three pairs being different.
    mat = [[2, 10, 0], [0, 0, 15], [12, 0, 3]]
    actual = cut.result(mat)
    assert (actual["different"], actual["identical"], actual["best"]) == (37, 5, 15)
    assert cut.result([[0, 7], [4, 0]])["best"] == 7
    with pytest.raises(ValueError):
        cut.result([[1, -3], [2, 0]])


def test_monitor_uses_ordered_pictures_and_visible_requirements_only():
    import numpy as np

    f = _module("supervisor_inputs")
    pictures = np.broadcast_to(np.arange(4, dtype=np.uint8)[:, None, None, None], (4, 128, 128, 3))
    assert f.montage(pictures)[::128, ::128, 0].tolist() == [[0, 1], [2, 3]]
    assert np.all(f.montage(pictures, blank=True) == 128)
    margins = [1.0]*17
    margins[14] = 0.0
    assert f.checks(f.visual(5, margins)) == [True]
    # Two pots on a stove do not settle whether the power is on.
    assert f.checks(f.visual(8, margins)) == [True, False]
    card = [f.reading("distance", 29.999999999, "<", 30)]
    assert f.checks(card) == [True]
    assert "29.999999999" in f.evidence(card, False)
    assert f.evidence(card, True) == "distance: pass"
    with pytest.raises(ValueError):
        f.reading("distance", float("nan"), "<", 30)


def test_monitor_does_not_count_premature_positive_as_exact(monkeypatch):
    monkeypatch.setitem(sys.modules, "supervisor_inputs", _module("supervisor_inputs"))
    s = _module("supervisor_stats")
    # Five positives, all called complete at the end. Four triggered early.
    x = s.summarize([0, 1, 0, 4, 4, 0, 1, 0])
    assert (x["tp"], x["exact"], x["early"]) == (5, 1, 4)
    assert (x["fp"], x["timeout_any"]) == (0, 1)
    assert x["terminal_ba"] == 1 and x["adjacent_ba"] == pytest.approx(.6)
    assert s.summarize([0, 1, 0, 4, 0, 0, 0, 0])["terminal_ba"] is None
    with pytest.raises(ValueError):
        s.summarize([1, 0, 0, 0, -1, 1, 1, 1])


def test_displacement_origin_distance_and_projection_exclusions(monkeypatch):
    import numpy as np

    monkeypatch.setitem(sys.modules, "supervisor_inputs", _module("supervisor_inputs"))
    v = _module("visible_displacement")
    camera = dict(world_to_cam=np.eye(4), K=np.diag([256, 256, 1]), W=256, H=256)
    points = np.array([[[.5, .5, 1.]], [[.5 + 1/128, .5, 1.]]])
    place = ["(in box basket)"]

    def classify(predicates):
        return v.group(camera, ["box"], predicates, points, [[False], [True]])

    assert classify(place) == ("larger", 1.0)
    points[1, 0, 0] -= 1/256
    assert classify(place) == ("small", .5)
    points[1, 0, 2] = -1
    assert classify(place) == ("offscreen", None)
    assert classify(["(turnon stove)"]) == ("joint", None)


def test_cached_contact_and_integrated_joint_share_one_saved_state(monkeypatch):
    """A free body makes contact in one step while a second joint crosses 0.5."""
    from types import SimpleNamespace as Box

    import numpy as np

    mj = pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(ROOT))
    clock = _module("measurement_clock")
    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.002" gravity="0 0 0" integrator="Euler"/>
      <worldbody>
        <geom pos=".041 0 0" size=".02"/>
        <body><freejoint/><geom size=".02" mass="1"/></body>
        <body pos="0 0 1"><joint name="switch"/><geom size=".02" mass="1"/></body>
      </worldbody>
    </mujoco>
    """)
    data = mj.MjData(model)
    data.qpos[-1] = .499
    data.qvel[[0, 3, -1]] = [1., 3., 1.]
    mj.mj_step(model, data)
    state = np.r_[data.time, data.qpos, data.qvel]
    captured = data.xpos[1].copy()
    assert data.ncon == 0 and data.qpos[-1] > .5
    assert abs(captured[0]) < 1e-12 and data.qpos[0] == pytest.approx(.002)

    def restore(saved):
        data.time = saved[0]
        data.qpos[:] = saved[1:1 + model.nq]
        data.qvel[:] = saved[1 + model.nq:]

    # Supply just the accessors used in LIBERO. MuJoCo computes all dynamics.
    sim = Box(model=Box(_model=model, get_joint_qpos_addr=lambda _: model.nq - 1),
              data=data, forward=lambda: mj.mj_forward(model, data))
    core = Box(sim=sim, parsed_problem={"goal_state": [("turnon", "flat_stove_1")]},
               object_sites_dict={"flat_stove_1": Box(joints=["switch"])},
               object_states_dict={"ball": Box(get_geom_state=lambda: {"pos": data.xpos[1]})})
    env = Box(sim=sim, env=core, set_state=restore)
    now, fresh = clock.restore_measurements(env, state, ["ball"], cached=False)
    assert data.ncon == 1 and now[0, 0] == pytest.approx(.002)
    old, cached = clock.restore_measurements(env, state, ["ball"], cached=True)
    assert data.ncon == 0
    np.testing.assert_allclose(old[0], captured, atol=1e-12)
    np.testing.assert_allclose(data.xquat[1], [1., 0., 0., 0.], atol=1e-12)
    np.testing.assert_array_equal(data.qpos, state[1:1 + model.nq])
    assert cached == fresh and cached[0][1] == pytest.approx(501.)
    model.opt.integrator = mj.mjtIntegrator.mjINT_RK4
    with pytest.raises(ValueError, match="Euler"):
        clock.restore_measurements(env, state, ["ball"], cached=True)
