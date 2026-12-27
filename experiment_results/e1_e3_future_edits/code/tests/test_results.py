"""The analysis on made-up results with known effects: what was put in must come out, and every verdict must follow the
protocol's table."""
import numpy as np
import pytest

from e1e3 import results
from e1e3.common import write_json, write_npz

TASKS, STATES, STEPS = (0, 1, 3, 4, 5, 6, 7, 9), range(5, 13), 32
SIDE = np.array([0.0, 1.0])


def path(sideways=0.0, forward=0.25, lag=lambda t: t):
    t = np.array([lag(x) for x in np.linspace(0, 1, STEPS + 1)])
    return np.stack([forward * t, sideways * t, np.full(STEPS + 1, 1.0)], 1)


def one_chunk(folder, arm=0.77, target=0.02, wall=0.0, table=0.015, own=0.9, steps=STEPS):
    """A policy that follows ``arm`` of the arm motion it is shown and ``target`` of the target alone; the tints move
    its whole path by a share of the reach."""
    rng = np.random.default_rng(0)
    for task in TASKS:
        for state in STATES:
            name, follow = f"t{task}_s{state}", arm * (1 + rng.normal(0, 0.06))
            arrays, cells = {"side": SIDE}, {}
            for l in (0, 1):
                for t in (0, 1):
                    for a in (0, 1):
                        cells[f"L{l}T{t}A{a}"] = path(0.03 * (follow * a + target * t))
            for key, effect in (("table", table), ("wall", wall)):
                moved = path() + [0, 0, 0.25 * effect]
                moved[0, 2] = 1.0  # the whole path but its start is displaced
                cells.update({f"{key}:O0F1": moved, f"{key}:O1F0": path(), f"{key}:O1F1": moved})
                cells.update({f"only:{key}:0.5": path(), f"only:{key}:1.5": moved})
            for dose in (0.5, 1.5):
                cells[f"only:target:{dose}"] = path(0.03 * dose * (follow + target))
                cells[f"only:arm:{dose}"] = path(0.03 * dose * follow)
            cells.update({"only:random": path(), "own": path(), "roundtrip": path(), "own:target": path(0.03 * own)})
            cells["only:early"], cells["only:late"] = path(lag=lambda t: min(2 * t, 1)), path(lag=lambda t: max(0, 2 * t - 1))
            cells["only:slow"] = path(lag=lambda t: t / 2)
            for seed in (0, 1):
                arrays.update({f"{seed}/{cell}/eef": value for cell, value in cells.items()})
            arrays["script/T0A0/eef"], arrays["script/T1A1/eef"] = path(), path(0.03)
            sizes = {"T1A1": 0.10, "T0A1": 0.09, "table": 0.10, "wall": 0.10}
            sizes.update({f"{k}:{d}": d * v for k, v in (("target", 0.10), ("arm", 0.09), ("table", 0.1), ("wall", 0.1))
                          for d in (0.5, 1.5)})
            write_npz(folder / "cells/fastwam" / f"{name}.npz", arrays)
            write_json(folder / "cells/fastwam" / f"{name}.json", {
                "unit": name, "task": task, "steps": steps, "seeds": [0, 1],
                "latent_change": {k: {"all": v} for k, v in sizes.items()}})
    write_json(folder / "cells/fastwam/t9_s19.json", {"unit": "t9_s19", "skipped": "moving the target can hardly be seen"})


def competence(folder, follows=0.9, table=1.0, turned_side=20.0):
    for task in TASKS:
        for state in STATES:
            mug = task in (4, 6, 9)
            for kind in ("plain", "target", "table", "wall", *(["turned"] if mug else [])):
                shift = 0.03 * SIDE if kind == "target" else np.zeros(2)
                spot = np.array([0.3, 0.1]) + shift
                handle = np.array([1.0, 0.0]) * (-1 if kind == "turned" else 1)
                angle = np.radians(40 + (180 + turned_side if kind == "turned" else 0))
                hand = spot + 0.04 * np.array([np.cos(angle), np.sin(angle)]) - (1 - follows) * shift
                far = {"step": 3, "hand": [0.9, 0.9, 1.0], "objects": [[0, 0, 0], [*spot, 0.9]]}
                solved = not (kind == "table" and (state % 8) / 8 >= table)
                write_json(folder / "competence/fastwam" / kind / f"t{task}_s{state}.json", {
                    "task": task, "success": solved, "objects": ["plate", "thing"], "condition": kind,
                    "closings": [far, {"step": 60, "hand": [*hand, 1.0], "objects": [[0, 0, 0], [*spot, 0.9]]}],
                    "change": {"target": "thing", "side": SIDE, "moved": {"moved_m": [*shift, 0.0]},
                               **({"geometry": {"handle": handle, "middle": spot}} if mug else {})}})


def grasps(folder, follow=0.8):
    for task in (4, 6, 9):
        for state in STATES:
            at = lambda degrees, depth, far=0.04: {"degrees": degrees, "below_rim_m": depth, "from_middle_m": far, "closes_at": 9}
            side = {}
            for name, degrees, depth in (("beside_deep", -72, 0.031), ("beside_shallow", -72, 0.018),
                                         ("opposite_deep", 72, 0.031), ("opposite_shallow", 72, 0.018)):
                side[f"script/{name}"] = at(degrees, depth)
                for seed in (0, 1):
                    side[f"{seed}/{name}"] = at(follow * degrees, 0.02 + 0.5 * (depth - 0.02))
            for seed in (0, 1):
                side.update({f"{seed}/own": at(30, 0.02), f"{seed}/own:turned": at(35, 0.02, 0.04 if state % 2 else 0.3)})
            write_json(folder / "grasp/fastwam" / f"t{task}_s{state}.json", {
                "unit": f"t{task}_s{state}", "task": task, "seeds": [0, 1], "side": side,
                "held": {key: True for key in side if not key.startswith("script")}})


def success(folder):
    """The table tint loses 10 of the 80 episodes in distribution, the arm offset wins 4 and loses 4; one is left out."""
    for i in range(80):
        for kind, solved in (("unedited", i % 4 > 0), ("table", i % 4 > 0 and i % 8 != 1), ("arm", i % 4 > 0)):
            if kind == "arm" and i < 8:
                solved = not solved if i in (0, 4) or i in (1, 5) else solved
            write_json(folder / "success/fastwam" / kind / f"t{i % 10}_s{5 + i // 10}.json", {
                "success": solved, "episode": {"task": i % 10}, "future": {"latent_change": 0.1 if kind != "unedited" else None}})
    for kind in ("unedited", "table"):
        write_json(folder / "success/fastwam" / kind / "v5_42.json", {"success": True, "episode": {"task": 1, "variant": 5},
                                                                    "future": {"latent_change": None}})
        write_json(folder / "success/fastwam" / kind / "v6_42.json", {"skipped": "the scene cannot be opened",
                                                                      "episode": {"task": 1, "variant": 6}})


def near(ci, value, by=0.03):
    assert ci["low"] <= value + by and ci["high"] >= value - by and abs(ci["mean"] - value) < by, (ci, value)


def test_known_effects(tmp_path):
    one_chunk(tmp_path), competence(tmp_path), grasps(tmp_path), success(tmp_path)
    out = results.read(tmp_path, strict=True)["fastwam"]
    target = out["one_chunk"]["target"]
    near(target["coherent"], 0.79), near(target["target alone"], 0.02), near(target["arm alone"], 0.77)
    near(target["live view"], 0.0), near(target["own future, target really moved"], 0.9)
    assert out["one_chunk"]["starts"] == 64 and out["one_chunk"]["left out"] == ["t9_s19"]
    table = out["one_chunk"]["unimportant"]["table"]
    near(table["both edited"], 0.015, 0.001), near(table["both edited, mm"], 3.75, 0.1), near(table["live view only"], 0.0)
    timing = out["one_chunk"]["timing"]["scripted reach"]
    near(timing["early minus late"], 1.0), near(timing["half speed minus normal"], -0.25), near(timing["normal"], 0.5)
    near(out["grasps"]["side"], 0.8), near(out["grasps"]["depth, beside"], 0.5)
    assert out["grasps"]["at the mug"]["own"] == 1 and out["grasps"]["at the mug"]["own:turned"] == 0.5
    assert out["grasps"]["own future, mug turned: change of side in degrees"] == pytest.approx(5)
    checks = out["competence"]
    near(checks["target"]["grasp moves with the target"], 0.9)
    assert checks["turned"]["change of side in degrees"] == pytest.approx(20) and checks["turned"]["episodes"] == 24
    assert all(checks[k]["passed"] for k in ("target", "table", "wall", "turned"))
    rows = out["success"]["in distribution"]
    assert rows["unedited"] == {"episodes": 80, "success": 0.75}
    assert (rows["table"]["lost"], rows["table"]["won"], rows["arm"]["lost"], rows["arm"]["won"]) == (10, 0, 2, 2)
    assert rows["table"]["mcnemar_p"] == pytest.approx(2 / 2 ** 10) and rows["arm"]["mcnemar_p"] == 1
    near(rows["table"]["difference"], -0.125, 0.001)
    assert out["success"]["out of distribution"]["table"]["episodes"] == 1
    words = {k: v["verdict"] for k, v in out["verdicts"].items()}
    assert words == {"coherent": "sensitive", "target alone": "not sensitive", "table": "ignores, selective",
                     "wall": "ignores, selective", "grasp side": "sensitive"}
    lines = results.text_of("fastwam", out)
    assert any("target alone" in x for x in lines) and not any("could not be read" in x for x in lines)
    (tmp_path / "competence/fastwam/target/t0_s5.json").write_text("{}")  # one stage broken: the others are still there
    broken = results.read(tmp_path)["fastwam"]
    assert broken["competence"] is None and broken["one_chunk"] == out["one_chunk"] and len(broken["errors"]) == 1


def verdict(folder, key, **what):
    one_chunk(folder, **{k: v for k, v in what.items() if k in ("arm", "target", "wall", "table", "own")})
    if "competence" in what:
        competence(folder, **what["competence"])
    return results.read(folder, strict=True)["fastwam"]["verdicts"][key]["verdict"]


@pytest.mark.parametrize("key, what, expected", [
    ("wall", {"wall": 0.08, "competence": {}}, "responds"),
    ("table", {"competence": {"table": 0.5}}, "no claim, competence failed (it would be: ignores, selective)"),
    ("coherent", {"competence": {"follows": 0.3}}, "no claim, competence failed (it would be: sensitive)"),
    ("coherent", {"arm": 0.0, "target": 0.0, "competence": {}}, "not sensitive"),
    ("target alone", {"target": -0.3, "competence": {}}, "responds the opposite way"),
    ("target alone", {"target": -0.05, "competence": {}}, "not sensitive"),
    ("target alone", {"target": -0.3, "own": 0.05, "competence": {}}, "responds the opposite way"),
    ("coherent", {"arm": 0.0, "target": 0.0, "own": 0.05, "competence": {}},
     "inconclusive (it does not follow a real move within this window either)"),
    ("wall", {"arm": 0.0, "target": 0.0, "competence": {}}, "ignores"),  # but the moved target does no more
    ("coherent", {}, "sensitive (competence not known yet)")])
def test_verdicts(tmp_path, key, what, expected):
    assert verdict(tmp_path, key, **what) == expected


def test_statistics():
    assert results.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert results.paired([1, 0, 0, 1], [1, 1, 1, 0]) == {"lost": 2, "won": 1, "mcnemar_p": 1.0}
    rng = np.random.default_rng(1)
    tasks = np.repeat(np.arange(8), 20)
    values = 0.3 + rng.normal(0, 0.1, 8)[tasks] + rng.normal(0, 0.2, 160)
    ci = results.boot(values, tasks, 0.1)
    # the spread between tasks is in the interval: about 2 x 0.1 / sqrt(8), much more than 2 x 0.2 / sqrt(160)
    assert 0.09 < ci["high"] - ci["low"] < 0.22 and ci["p"] < 0.01 and ci["n"] == 160
    assert results.boot([np.nan, np.nan], [0, 1]) is None
    assert results.turn(190) == -170 and results.turn(-181) == 179
