"""CORR2 follow-up checks using only synthetic captures."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("tests", "scripts", "scripts/corr2_confirm",
                                        "experiment_results/lingbot_corr2_cloud")]
import goal_report as report  # noqa: E402
import image_probe as probe  # noqa: E402
import pilot  # noqa: E402
import repeat_trajectories as repeat  # noqa: E402
import validate_goals as v  # noqa: E402
from test_corr2 import fake_track, measured, write  # noqa: E402


def test_split_never_uses_outcomes():
    eps = [SimpleNamespace(stem=f"{s}-{t}-{i}", suite=s, task=t)
           for s in ("id", "ood") for t in range(3) for i in range(4)]
    assignment = v.split(eps)
    assert assignment == v.split(eps[::-1])
    assert sum(x == "dev" for x in assignment.values()) == 6
    with pytest.raises(ValueError):
        v.split(eps + [eps[0]])


def test_real_and_reconstruction_required():
    def check(n, mistakes):
        return v.metric([dict(truth=True, margin=1.)] + [dict(truth=False, margin=i < mistakes) for i in range(n)])
    pair = {"q": {"real": check(50, 1), "rt": check(49, 0)}}
    assert report.qualified(pair, False) == {"q"}
    assert not report.qualified(pair)
    pair["q"]["rt"] = check(50, 2)
    assert not report.qualified(pair, False)
    pair["q"]["rt"] = check(50, 0)
    assert report.qualified(pair) == {"q"}
    assert v.metric([dict(truth=True, margin=0.)])["ba"] is None


def test_duplicate_and_nonfinite_predictions():
    row = dict(stem="ep", step=4, source="rt", question="q", margin=.2)
    with pytest.raises(ValueError):
        report.index([row, row])
    with pytest.raises(ValueError):
        report.index([dict(row, margin=np.nan)])


def test_probe_holds_out_entire_starts():
    x = np.array([[0.], [1.], [0.], [1.]])
    starts = np.array(["a", "a", "b", "b"])
    y = np.array([False, True, False, True])
    expected = probe.predict(x, y, starts)
    assert np.array_equal(expected > 0, y)
    y[:2] = True
    updated = probe.predict(x, y, starts)
    assert np.allclose(updated[:2], expected[:2])
    assert np.isnan(updated[2:]).all()


def test_probe_never_trains_on_repeat_answers():
    x = np.tile([[0.], [1.]], (3, 1))
    y = np.array([False, True] * 3)
    starts = np.array(["a", "b", "c", "d", "a", "b"])
    available = [True] * 4 + [False] * 2
    expected = probe.predict(x, y, starts, available)
    y[4:] = ~y[4:]
    assert np.isfinite(expected).all()
    assert np.array_equal(probe.predict(x, y, starts, available), expected)


def test_trajectory_only_matches_full_measurement(tmp_path):
    ep = write(tmp_path)
    original = measured([ep])[ep.stem]
    got = repeat.tracks(ep, fake_track(ep))
    for k in ("tr_real", "tr_rt", "tr_imag"):
        np.testing.assert_array_equal(got[k], original[k])


def test_pilot_common_frame_times_and_lookup(tmp_path):
    cases = [write(tmp_path, init=i) for i in range(2)]
    ep = pilot.common_frames(cases[0])
    assert np.array_equal(ep.it, cases[0].it[:, [0, 4, 8]])
    assert np.array_equal(ep.jpg["real"], cases[0].jpg["real"][:, [0, 4, 8]])
    tr = repeat.tracks(ep, fake_track(ep))
    assert max(r["forecast"] for r in pilot.errors(ep, cases[1], tr)) < 1e-6
    with pytest.raises(ValueError, match="different start"):
        pilot.errors(ep, cases[0], tr)
    with pytest.raises(ValueError, match="three-frame"):
        pilot.errors(ep, cases[1], {**tr, "tr_real": tr["tr_real"][:, :2]})


def test_seeds_nested_and_filtered_before_averaging():
    eps = [SimpleNamespace(stem=f"ep{i}", task=1, cluster=i // 2) for i in range(4)]
    rows = {"ep0": np.array([[0, 1], [0, 3]]), "ep1": np.array([[0, 6]]),
            "ep2": np.array([[0, 8]]), "ep3": np.array([[5, 10]])}
    kept, values = repeat.collapse(eps, rows, 2.)
    assert len(kept) == 2
    assert values["ep0"][0, 1] == 4 and values["ep2"][0, 1] == 8
