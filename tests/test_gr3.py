"""Goal reader v3 (scripts/gr3): data units, hard negatives, transition pairs, metrics and the one-switch decoder."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gr3 import data, metrics, pick, temporal  # noqa: E402

PREDS = ["(On moka_pot_1 flat_stove_1_cook_region)", "(On moka_pot_2 flat_stove_1_cook_region)", "(Turnon flat_stove_1)"]


def jpg(on):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (0, 200, 0) if on else (200, 0, 0)).save(buf, "JPEG")
    return buf.getvalue()


def fake(d, name, state, T, on):
    """Task 8 rollout: conjunct p turns true at step on[p] (None = never)."""
    P = np.zeros((T + 1, 3), bool)
    for p, t in enumerate(on):
        if t is not None:
            P[t:, p] = True
    st = pick.steps(P)
    np.savez(d / f"{name}.npz", jpg=np.array([jpg(P[s].all()) for s in st], dtype=object), steps=st, pred=P[st],
             pred_all=P, predicates=np.array(PREDS), task=8, state=state, seed=0, run="r", policy="p")


def test_units_and_hard_negatives(tmp_path):
    fake(tmp_path, "a", 0, 200, (50, 120, 150))
    r = data.load(tmp_path / "a.npz")
    assert r.questions == ["Are both moka pots on the stove?", "Is the stove on?"]
    assert r.success and r.split == "train"
    i = list(r.steps).index(119)
    assert not r.y[i, 0] and r.y[list(r.steps).index(120), 0]  # AND of the two moka conjuncts
    ex = data.examples([r])
    hard = {(int(ex["i"][j]), int(ex["u"][j])) for j in np.flatnonzero(ex["h"])}
    steps = lambda u: sorted(int(r.steps[i]) for i, uu in hard if uu == u)
    assert steps(0) == [115, 116, 117, 118, 119] and steps(1) == [145, 146, 147, 148, 149]


def test_transitions_and_split(tmp_path):
    fake(tmp_path, "s", 3, 200, (50, 120, 200))  # succeeds exactly at the last step
    fake(tmp_path, "f", 4, 200, (50, None, None))  # never succeeds
    rs = data.load_dir(tmp_path)
    assert [r.split for r in rs] == ["test", "test"]
    (k, i1, i0), = data.transitions(rs)
    assert rs[k].name == "s" and rs[k].steps[i1] == 200 and rs[k].steps[i0] == 199


def test_transition_metric_known_answers(tmp_path):
    fake(tmp_path, "s", 3, 200, (50, 120, 200))
    rs = data.load_dir(tmp_path)
    ex, pairs = data.examples(rs), data.transitions(rs)
    perfect = metrics.summary(rs, ex, ex["y"].copy(), pairs)
    assert perfect["transition"]["both_correct"] == 1 and perfect["ba_all"] == 1.0
    assert perfect["change"]["fp"] == 0 and perfect["change"]["f1"] == 1.0
    early = ex["y"] | ex["h"]  # says Yes 1-5 steps early: the premature-success failure
    s = metrics.summary(rs, ex, early, pairs)
    assert s["transition"]["both_correct"] == 0 and s["transition"]["complete_one_before"] == 1
    assert s["near_neg_yes"] == 1.0


def test_one_switch():
    m = np.array([-3, -2, 0.3, -0.5, 2, 3, 4])  # one noisy flip before the true switch at 4
    assert temporal.one_switch(m).tolist() == [False, False, False, False, True, True, True]
    assert temporal.one_switch(np.full(4, -2.0)).tolist() == [False] * 4
    assert temporal.one_switch(np.full(4, 2.0)).tolist() == [True] * 4


def test_calibration_band_and_timing(tmp_path):
    pytest.importorskip("sklearn")
    from gr3 import calib
    rng = np.random.default_rng(0)
    y = rng.random(2000) < 0.5
    m = np.where(y, 1.0, -1.0) * 3 + rng.normal(0, 2, 2000) + 4  # confident and biased toward Yes
    r = calib.report(m, y, np.arange(2000) % 2)
    assert r["mean_yes_raw"] > 0.8 and r["ece_calibrated"] < r["ece_raw"]
    assert r["acc_answered"] >= 0.93 and 0 < r["answered"] < 1
    fake(tmp_path, "s", 3, 200, (50, 120, 200))
    rs = data.load_dir(tmp_path)
    ex = data.examples(rs)
    t = calib.timing(rs, ex, ex["y"].copy())
    assert t["n"] == 2 and t["reader"]["within_1"] == 1.0
    t = calib.timing(rs, ex, ex["y"] | ex["h"])
    assert t["reader"]["median"] == 5
    t = calib.timing(rs, ex, np.zeros_like(ex["y"]))  # never Yes: a miss, even when the rise is the last step
    assert t["reader"]["within_5"] == 0.0


def test_question_thresholds_cross_fit():
    pytest.importorskip("sklearn")
    from gr3 import calib
    m = np.array([1., 2, 3, 4] * 2)
    y = np.array([0, 0, 1, 1] * 2, bool)
    fold = np.repeat([0, 1], 4)
    assert ((calib.qthresh(m, y, np.array(["a"] * 8), fold) > 0) == y).all()  # cut at 2, fitted on the other start
