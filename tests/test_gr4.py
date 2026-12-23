"""GR4 (scripts/gr3/twopass.py, gr4.py, cl_timing.py --tail): rollout tails, label alignment, one-switch smoothing,
pass-2 windows, crop boxes and the scores."""
import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gr3 import twopass  # noqa: E402

PREDS = ["(On moka_pot_1 flat_stove_1_cook_region)", "(On moka_pot_2 flat_stove_1_cook_region)", "(Turnon flat_stove_1)"]


@dataclasses.dataclass(frozen=True)
class Step:
    success: bool
    done: bool


class Rec:
    """Recorder stand-in: success from a per-step schedule; keeps the step count like RolloutRecorder keeps states."""

    def __init__(self, ok, horizon=None):
        self.ok, self.horizon, self.t, self.saved = ok, horizon, 0, False

    def reset(self, env, initial_state, **kw):
        self.t = 0

    def step(self, env, action, **kw):
        self.t += 1
        return Step(success=self.ok(self.t), done=self.ok(self.t) or self.t == self.horizon)

    def save(self):
        self.saved = True


def episode(rec, max_steps):
    """The runner's loop (_libero_rollout.run_libero_episode): step until success, done or max_steps."""
    rec.reset(None, None)
    for _ in range(max_steps):
        r = rec.step(None, None)
        if r.success or r.done:
            return rec.recorder.t, r.success
    return rec.recorder.t, False


def test_tail_runs_n_steps_past_the_first_success_even_if_the_goal_is_lost():
    C = pytest.importorskip("cl_timing")
    tail = C.Tail(Rec(lambda t: 40 <= t <= 45), 30)  # goal holds at steps 40-45 only
    assert episode(tail, 500) == (70, True)
    assert episode(tail, 500) == (70, True)  # reset clears the count
    assert episode(C.Tail(Rec(lambda t: t >= 490), 30), 500) == (500, False)  # max_steps still ends it
    assert episode(C.Tail(Rec(lambda t: False), 30), 50) == (50, False)
    assert episode(C.Tail(Rec(lambda t: 40 <= t <= 45, horizon=55), 30), 500) == (55, False)  # the env's own end stays
    tail.save()
    assert tail.recorder.saved


def test_cli_keeps_tail_to_the_source_arm(monkeypatch):
    C = pytest.importorskip("cl_timing")
    base = ["cl_timing.py", "--replan-steps", "10", "--tasks", "0", "--seed", "60", "--checkpoint", "c",
            "--dataset-stats", "d", "--output-dir", "o", "--tail"]
    for extra in (["30", "--arm", "own", "--timing", "early"], ["0", "--arm", "source"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            C.main()


def jpg(v):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (v, v, v)).save(buf, "JPEG")
    return buf.getvalue()


def test_dense_rollout_labels_align_with_steps(tmp_path):
    gr4 = pytest.importorskip("gr3.gr4")
    T = 60
    P = np.zeros((T + 1, 3), bool)
    P[20:, 0], P[33:, 1], P[25:50, 2] = True, True, True  # all hold at 33..49: success at 33, lost at 50 (a tail)
    fr = np.array([jpg(t) for t in range(T + 1)], dtype=object)
    st = np.array([0, 8, 32, 33, 60])
    np.savez(tmp_path / "r.npz", steps=st, full=fr[st], crop=fr[st], box=np.array((0, 0, 96)), pred_all=P,
             predicates=np.array(PREDS), task=8, state=3, seed=0, run="r", policy="p", tail=True)
    r = gr4.load(tmp_path / "r.npz")
    assert r["qs"] == ["Are both moka pots on the stove?", "Is the stove on?"]
    assert np.array_equal(r["y"], P.all(1)) and twopass.first_true(r["y"]) == 33
    assert np.asarray(Image.open(io.BytesIO(r["full"][r["at"][33]])).convert("L"))[4, 4] == pytest.approx(33, abs=2)


def test_first_true_rejects_no_transition():
    with pytest.raises(ValueError):
        twopass.first_true(np.zeros(5, bool))
    with pytest.raises(ValueError):
        twopass.first_true(np.ones(5, bool))


def test_switch_is_monotone_and_can_be_never():
    steps = np.arange(0, 80, 8)
    m = np.array([-3, -2, 1.5, -2, -3, 2, 3, -0.5, 2, 3.0])  # one early blip, one late dip
    assert twopass.switch(steps, m) == 40
    assert twopass.switch(steps, -np.ones(10)) is None
    assert twopass.switch(steps, np.ones(10)) == 0
    assert twopass.task_margin(np.array([[1.0, -2.0], [3.0, 2.0]])).tolist() == [-2.0, 2.0]


def test_coarse_and_window_steps():
    assert twopass.coarse(20).tolist() == [0, 8, 16, 20]
    assert twopass.coarse(16).tolist() == [0, 8, 16]
    assert twopass.window(40, 100).tolist() == list(range(32, 49))
    assert twopass.window(3, 100).tolist() == list(range(0, 12))
    assert twopass.window(99, 100).tolist() == list(range(91, 101))  # stop-at-success rollouts: s is the last step


def test_calls_count_exact_near_early_late_never():
    c = twopass.calls([10, 10, 10, 10, 10, 10], [10, 9, 12, 5, 11, None])
    assert c == {"n": 6, "exact": 1, "within_1": 3, "within_2": 4, "early": 2, "late": 3, "never": 1}


def test_square_box_is_padded_square_and_inside():
    r0, c0, side = twopass.square(np.array([[100.0, 200.0], [140.0, 300.0]]))
    assert side == 150 and (r0, c0) == (45, 175)
    assert twopass.square(np.array([[500.0, 5.0], [505.0, 8.0]])) == (512 - 96, 0, 96)  # min side, clipped
    assert twopass.square(np.array([[0.0, 0.0], [511.0, 511.0]]))[2] == 512


def test_summarize_scores_calls_and_window_ba():
    gr4 = pytest.importorskip("gr3.gr4")
    base = {"tail": False, "T": 20, "hq_before": False, "hq_at": True}
    rows = [{**base, "name": "a", "task": 0, "s": 10, "t1": 8, "w": [9, 10, 11], "y_w": [False, True, True],
             "full_w": [-1.0, 1.0, 1.0], "crop_w": [-1.0, 1.0, 1.0], "full": 10, "crop": 10},
            {**base, "name": "b", "task": 0, "s": 10, "hq_before": True, "t1": 8, "w": [9, 10, 11],
             "y_w": [False, True, True], "full_w": [1.0, 1.0, 1.0], "crop_w": [1.0, 1.0, 1.0], "full": 9, "crop": 9},
            {**base, "name": "c", "task": 0, "s": 10, "hq_at": False, "t1": None, "w": [], "y_w": [], "full_w": [],
             "crop_w": [], "full": None, "crop": None}]
    s = gr4.summarize(rows)
    assert s["hardq"] == {"both_correct": 1, "early": 1, "late": 1, "window_ba": 0.75}
    assert s["full"]["exact"] == 1 and s["full"]["early"] == 1 and s["full"]["never"] == 1
    assert s["full"]["window_ba"] == 0.75 and s["pass1"]["early"] == 2 and s["window_frames"] == 6
    assert s["end"]["late"] == 3


def test_both_stages_on_a_fake_reader(tmp_path, monkeypatch):
    """A reader that says Yes iff the frame is brighter than step 37 (4 steps late in the full frame, exact in the
    crop): pass 1 lands on a coarse step, pass 2 finds the switch inside the window."""
    gr4 = pytest.importorskip("gr3.gr4")
    T = 60
    P = np.zeros((T + 1, 3), bool)
    P[33:] = True
    full = np.array([jpg(4 * max(t - 4, 0)) for t in range(T + 1)], dtype=object)
    crop = np.array([jpg(4 * t) for t in range(T + 1)], dtype=object)

    def save(d, st, crops):
        d.mkdir()
        np.savez(d / "r.npz", steps=st, full=full[st], crop=crop[st] if crops else np.array([], dtype=object),
                 box=np.array((0, 0, 96)), pred_all=P, predicates=np.array(PREDS), task=8, state=3, seed=0, run="r",
                 policy="p", tail=False)
        return gr4.load(d / "r.npz")

    def margins(model, proc, yn, imgs, qs, dev, bs):
        assert len(imgs) == len(qs) and all(len(g) == 1 for g in imgs)
        return np.array([float(np.asarray(g[0].convert("L")).mean()) - 4 * 33 + 2 for g in imgs])

    monkeypatch.setattr(gr4.reader, "margins", margins)
    r1 = save(tmp_path / "coarse", np.unique(np.r_[twopass.coarse(T), 32, 33]), False)
    row = gr4.stage1(None, None, None, r1, "cpu", 8)
    assert (row["s"], row["t1"], row["hq_before"], row["hq_at"]) == (33, 40, False, False)
    win = gr4.windows([row, {**row, "t1": 48}, {**row, "name": "x", "t1": None}])
    assert win == {"r": list(range(32, 57))}
    with pytest.raises(KeyError):  # a step that was not rendered
        gr4.stage2(None, None, None, row, r1, "cpu", 8)
    r = gr4.stage2(None, None, None, row, save(tmp_path / "win", np.array(win["r"]), True), "cpu", 8)
    assert (r["full"], r["crop"]) == (37, 33)
    assert r["w"] == list(range(32, 49)) and r["y_w"][1]


def test_switch_q_is_the_last_question_and_never_if_any_never():
    st = np.arange(6)
    m = np.array([[-3, -3], [3, -3], [3, -3], [3, 3], [3, 3], [3, 3]], float)
    assert twopass.switch_q(st, m) == 3 and twopass.switch(st, twopass.task_margin(m)) == 3
    m[:, 1] = -3
    assert twopass.switch_q(st, m) is None
    noisy = np.array([[-3, -3], [-3, 3], [3, -0.5], [3, 3], [3, 3], [3, 3]], float)  # q2 dips once after switching
    assert twopass.switch_q(st, noisy) == 2


def test_stage3_dump_and_perq_on_a_fake_reader(tmp_path, monkeypatch):
    """Question 1 turns Yes at step 20, questions 2-3 at 33 (truth 33): per-question switches call 33; a window
    that was not rendered stops the run."""
    gr4 = pytest.importorskip("gr3.gr4")
    perq = pytest.importorskip("gr3.perq")
    T = 60
    P = np.zeros((T + 1, 3), bool)
    P[33:] = True
    fr = np.array([jpg(4 * t) for t in range(T + 1)], dtype=object)

    def save(d, st, crops):
        d.mkdir()
        np.savez(d / "r.npz", steps=st, full=fr[st], crop=fr[st] if crops else np.array([], dtype=object),
                 box=np.array((0, 0, 96)), pred_all=P, predicates=np.array(PREDS), task=8, state=3, seed=0, run="r",
                 policy="p", tail=True)
        return gr4.load(d / "r.npz")

    def margins(model, proc, yn, imgs, qs, dev, bs):
        t = np.array([float(np.asarray(g[0].convert("L")).mean()) / 4 for g in imgs])
        return np.where(np.array(qs) == qs[0], t - 19.5, t - 32.5)

    monkeypatch.setattr(gr4.reader, "margins", margins)
    r = save(tmp_path / "coarse", np.unique(np.r_[twopass.coarse(T), 32, 33]), False)
    assert len(r["qs"]) >= 2
    cq = {"r": gr4.dump(None, None, None, r, "cpu", 8)}
    assert set(cq["r"]) == {"steps", "y", "full"} and cq["r"]["steps"] == sorted(r["at"])
    row = {"name": "r", "task": 8, "tail": True, "T": T, "s": 33, "hq_before": False, "hq_at": True, "t1": None}
    p1 = perq.pass1(row, cq["r"])
    assert p1["t1"] == 40  # first coarse step past 33
    wq = {"r": gr4.dump(None, None, None, save(tmp_path / "win", twopass.window(40, T), True), "cpu", 8)}
    out = perq.perq(p1, perq.merge([wq, {"r": {"steps": [], "y": [], "full": [], "crop": []}}])["r"])
    assert (out["full"], out["crop"]) == (33, 33) and out["y_w"][1] is True
    assert perq.merge([{"r": {"steps": [1, 2], "y": [0, 1]}}, {"r": {"steps": [2, 3], "y": [9, 1]}}]) == \
        {"r": {"steps": [1, 2, 3], "y": [0, 1, 1]}}
    for name, q in (("stage1.json", {"meta": {}, "rows": [row]}), ("c.json", cq), ("w.json", {"r": {**wq["r"]}})):
        (tmp_path / name).write_text(json.dumps(q))
    monkeypatch.setattr(sys, "argv", ["perq", "--stage1", str(tmp_path / "stage1.json"), "--coarse",
                                      str(tmp_path / "c.json"), "--win", str(tmp_path / "w.json"), "--out",
                                      str(tmp_path / "o")])
    perq.main()
    s = json.loads((tmp_path / "o" / "perq.json").read_text())
    assert s["tails"]["full"]["exact"] == 1 and s["tails"]["pass1"]["late"] == 1
    w = wq["r"]
    (tmp_path / "w.json").write_text(json.dumps({"r": {k: v[:-3] for k, v in w.items()}}))
    with pytest.raises(SystemExit):
        perq.main()
    assert json.loads((tmp_path / "o" / "missing.json").read_text()) == {"r": list(range(32, 49))}


def test_tail_steps_add_every_kth_step_from_the_first_success():
    from gr3 import pick
    P = np.zeros((41, 2), bool)
    P[10:, 0] = True
    P[25:, 1] = True
    st = pick.steps(P)
    assert pick.tail(P, st, 4).tolist() == sorted(set(st) | {25, 29, 33, 37})
    assert pick.tail(np.zeros((41, 2), bool), st, 4) is st


def test_crops_only_with_stage_1(tmp_path, monkeypatch):
    gr4 = pytest.importorskip("gr3.gr4")
    monkeypatch.setattr(sys, "argv", ["gr4.py", "--stage", "2", "--from", str(tmp_path), "--dense", str(tmp_path),
                                      "--out", str(tmp_path), "--bs", "4", "--crops"])
    with pytest.raises(SystemExit):
        gr4.main()


def test_crop_training_swaps_in_the_crop_of_the_same_frame_half_the_time():
    run = pytest.importorskip("gr3.run")
    from gr3 import data
    T = 20
    y = np.zeros((T + 1, 1), bool)
    y[12:] = True
    st = np.arange(T + 1)
    r = data.Rollout("r", 8, 0, "p", np.array([jpg(t) for t in st], dtype=object), st, ["q?"], y, y)
    crops = {"r": np.array([jpg(100 + t) for t in st], dtype=object)}
    rng = np.random.default_rng(0)
    seen = []
    for imgs, qs, yb in run.batches([r], data.examples([r]), "hardq", crops, False, 200, 4, rng):
        for g, lab in zip(imgs, yb):
            v = float(np.asarray(g[0].convert("L")).mean())
            t = round(v - 100) if v > 50 else round(v)
            assert lab == (t >= 12)  # the label belongs to the frame either way
            seen.append(v > 50)
    assert 0.4 < np.mean(seen) < 0.6
