"""The analysis and the plan of part 3 on made-up results whose answer is known."""
import json

import numpy as np
import pytest

from e1e3 import more, moreresults, stages, views
from e1e3.common import protocol, write_json, write_npz

SIDE = np.array([0.0, 1.0])


def fake_start(folder, name, task, weights, own=0.9, steps=30, noise=0.001, rng=None, late=True):
    """A start whose arm ends where target, arm and live view (weights: t, a, l) pull it."""
    arrays, reach = {"side": SIDE}, np.linspace(0, 1, 33)[:, None] * np.array([0.2, 0.0, -0.1])
    drift = lambda y: reach + np.linspace(0, 1, 33)[:, None] * np.array([0, y * 32 / steps, 0])
    for t in (0, 1):
        for a in (0, 1):
            arrays[f"script/T{t}A{a}/eef"] = drift(0.03 * a)
            for l in (0, 1):
                for seed in (0, 1):
                    y = 0.03 * (weights[0] * t + weights[1] * a + weights[2] * l)
                    arrays[f"{seed}/L{l}T{t}A{a}/eef"] = drift(y + rng.normal(0, noise))
    for seed in (0, 1):
        arrays[f"{seed}/own/eef"], arrays[f"{seed}/own:target/eef"] = drift(0), drift(0.03 * own + rng.normal(0, noise))
    write_npz((folder / f"{name}.json").with_suffix(".npz"), arrays)
    write_json(folder / f"{name}.json", {"unit": name, "task": task, "steps": steps, "seeds": [0, 1], "latent_change": {}})


@pytest.mark.parametrize("weights, own, words", [
    ((0.0, 0.9, 0.0), 0.9, ("sensitive", "not sensitive")), ((0.6, 0.3, 0.0), 0.9, ("sensitive", "sensitive")),
    ((-0.4, 0.9, 0.0), 0.9, ("sensitive", "responds the opposite way")),
    ((0.0, 0.9, 0.0), 0.0, ("sensitive", "inconclusive (it does not follow a real move within this window either)"))])
def test_later_target(tmp_path, weights, own, words):
    rng = np.random.default_rng(0)
    for task in (0, 1, 3, 4, 5):
        for state in range(5, 9):
            name = f"t{task}_s{state}"
            fake_start(tmp_path / "late" / "fastwam", name, task, weights, own, rng=rng)
            fake_start(tmp_path / "cells" / "fastwam", name, task, (0.0, 0.5, 0.0), 0.2, steps=32, rng=rng)
    write_json(tmp_path / "late" / "fastwam" / "t6_s5.json", {"unit": "t6_s5", "task": 6, "skipped": "the hand touches it"})
    out = moreresults.late(tmp_path, "fastwam")
    assert out["starts"] == 20 and list(out["left out"]) == ["t6_s5"]
    assert out["target"]["target alone"]["mean"] == pytest.approx(weights[0], abs=0.03)
    assert out["target"]["arm alone"]["mean"] == pytest.approx(weights[1], abs=0.03)
    change = out["later minus earlier, same starts"]
    assert change["coherent"]["n"] == 20 and change["coherent"]["mean"] == pytest.approx(sum(weights[:2]) - 0.5, abs=0.03)
    got = [out["verdicts"][k]["verdict"].replace(" (competence not known here)", "") for k in ("coherent", "target alone")]
    assert tuple(got) == words
    assert "1  Target position" in "\n".join(moreresults.text_of("fastwam", {"late": out, "views": None, "errors": []}))


def fake_views(folder, chance, seeds=(42, 43, 44, 45, 46), rng=None, extra=None):
    """Episodes on the real list of variants. chance: {condition: chance of success}, the same draw for all conditions."""
    proto = protocol()
    for key, v in proto["full"]["variants"].items():
        if v["category"] not in proto["more"]["views"]["categories"]:
            continue
        for seed in seeds:
            luck, name = rng.random(), f"v{key}_{seed}"
            row = {"name": name, "variant": int(key), "seed": seed, "task": v["task"], "category": v["category"]}
            some = {**chance, **(extra if extra and v["category"] == "Light Conditions" else {})}
            for condition, p in some.items():
                future = {"brighter_by": 0.1} if condition in views.REPAIRS else None
                write_json(folder / condition / f"{name}.json", {"success": bool(luck < p), "episode": row, "future": future})


@pytest.mark.parametrize("chance, word", [
    ((0.5, 0.92, 0.5, 0.95), "the imagination fails"), ((0.5, 0.5, 0.9, 0.95), "the action side fails"),
    ((0.5, 0.75, 0.75, 0.95), "both sides fail"), ((0.5, 0.5, 0.5, 0.95), "one normal view does not help, it takes both"),
    ((0.9, 0.9, 0.9, 0.9), "no clear loss to explain")])
def test_which_side_fails(tmp_path, chance, word):
    fake_views(tmp_path / "views" / "fastwam", dict(zip(moreresults.WAYS, chance)), rng=np.random.default_rng(1),
               extra={"decoded": 0.5, "matched": 0.9})
    out = moreresults.views(tmp_path, "fastwam")
    table = out["kinds"]["all four kinds"]
    assert out["episodes"] == table["episodes"] == 400 and table["loss"]["n"] == 80
    assert table["reading"] == word
    assert all(out["kinds"][k]["episodes"] == 100 for k in moreresults.KINDS)
    assert out["repairs"]["matched minus decoded"]["low"] > 0 and out["repairs"]["decoded minus both_shifted"]["episodes"] == 100
    assert out["repairs"]["imagined frames brighter by"] == pytest.approx(0.1)
    text = "\n".join(moreresults.text_of("fastwam", {"late": None, "views": out, "errors": []}))
    assert word in text and "colours matched" in text


def test_unfinished_episodes_are_left_out(tmp_path):
    fake_views(tmp_path / "views" / "openwam", dict.fromkeys(moreresults.WAYS, 0.5), seeds=(42,), rng=np.random.default_rng(2))
    sorted((tmp_path / "views" / "openwam" / "both_normal").glob("*.json"))[0].unlink()
    assert moreresults.views(tmp_path, "openwam")["episodes"] == 79
    out = moreresults.read(tmp_path, strict=True)
    assert set(out) == {"openwam"} and out["openwam"]["late"] is None


def test_plan(tmp_path, monkeypatch):
    """Every job of the plan, its order, and what is left after some of it is done."""
    from e1e3 import late, morecheck

    for module in (more, stages, late, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setenv("STAGES", "late views")
    monkeypatch.delenv("MODELS", raising=False)
    proto = protocol()
    for model in stages.NAMES:
        for name in proto["more"]["late"]["starts"][model][:3]:
            path = tmp_path / "results" / "competence" / model / "plain" / f"{name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
    counts = {(s, m): len(more.units(proto, s, m)) for s in ("late", "views") for m in stages.NAMES}
    assert [counts["late", m] for m in stages.NAMES] == [3, 3, 3]
    assert counts["views", "fastwam"] == 400 * 4 + 100 * 2 and counts["views", "openwam"] == counts["views", "lingbot_va"] == 640
    plan = more.jobs([str(i) for i in range(8)])
    names, order = [job.group for job in plan], {"late": ("lingbot_va", "openwam", "fastwam"),
                                                 "views": ("fastwam", "openwam", "lingbot_va")}
    every = [(stage, model) for stage in order for model in order[stage]]
    assert names[:7] == ["scenes-views", *[f"check-{s}-{m}" for s, m in every]]
    assert list(dict.fromkeys(names[7:])) == [f"{s}-{m}" for s, m in every]
    assert all(job.after == (f"check-{job.group}",) for job in plan[7:])
    assert [job.after for job in plan[1:7]] == [()] * 3 + [("scenes-views?",)] * 3
    assert {job.python for job in plan if job.group.endswith("openwam")} == {"openwam"}
    for path in more.units(proto, "late", "openwam"):
        write_json(path, {"seconds": 1})
    write_json(tmp_path / "results" / "check3" / "views_openwam.json", {"passed": True, "checks": {}})
    names = [job.group for job in more.jobs(["0"])]
    assert not {"late-openwam", "check-late-openwam", "check-views-openwam"} & set(names) and names.count("views-openwam") == 1
    row = next(r for r in more.progress(proto) if r[:2] == ("late", "openwam"))
    assert row[2:4] == (3, 3)
    monkeypatch.setenv("STAGES", "late")
    monkeypatch.setenv("MODELS", "fastwam")
    assert {job.group for job in more.jobs(["0"])} == {"check-late-fastwam", "late-fastwam"}


def test_episode_lists():
    """All conditions of an episode follow each other, seeds come one after the other, and the kinds of change take turns."""
    proto = protocol()
    rows = views.rows_of(proto, "fastwam")
    assert [r["category"] for r in rows[:4]] == proto["more"]["views"]["categories"]
    assert [r["seed"] for r in rows] == sorted(r["seed"] for r in rows) and len({r["name"] for r in rows}) == 400
    units = views.episodes_of(proto, "fastwam")
    assert [c for _, c, _ in units[:6]] == [*views.SIDES, *views.REPAIRS] and [c for _, c, _ in units[6:10]] == list(views.SIDES)
    assert len({n for n, _, _ in units}) == len(units)
    assert all(json.dumps(r) for r in rows)
