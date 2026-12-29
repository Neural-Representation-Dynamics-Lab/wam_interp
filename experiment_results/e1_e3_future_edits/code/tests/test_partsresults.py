"""The analysis and the plan of part 4 on made-up results whose answer is known."""
import json

import numpy as np
import pytest

from e1e3 import late, more, morecheck, moreresults, partchunk, parts, partsresults, stages, views
from e1e3.common import protocol, write_json, write_npz


def fake(folder, model, chance, rng):
    """Episodes on the real lists. chance: {condition: chance of success}, the same draw for all conditions of an episode."""
    proto, luck = protocol(), {}
    for name, condition, row in parts.episodes_of(proto, model):
        u = luck.setdefault(row["name"], rng.random())
        write_json(folder / "parts" / model / f"{name}.json", {"success": bool(u < chance.get(condition, 0.9)), "episode": row,
                                                               "stood_still": condition == "all_frozen" and u > 0.95})
    if model != "openwam":
        for row in {row["name"]: row for _, _, row in parts.episodes_of(proto, model)}.values():
            path = folder / "success" / model / "unedited" / f"{row['name']}.json"
            write_json(path, {"success": bool(luck[row["name"]] < chance["unedited"]), "episode": row})


@pytest.mark.parametrize("model", ["fastwam", "openwam"])
@pytest.mark.parametrize("chance, words", [
    # only the arm's motion counts
    ({"unedited": .95, "no_objects": .93, "no_arm": .3, "arm_frozen": .2, "objects_frozen": .93, "all_frozen": .2},
     {"the objects": "not needed", "the arm": "needed", "the arm's motion": "needed, and it costs more than the contradiction",
      "the contradiction": "does not hurt"}),
    # any contradiction is fatal, a still picture is fine
    ({"unedited": .95, "no_objects": .5, "no_arm": .5, "arm_frozen": .2, "objects_frozen": .2, "all_frozen": .93},
     {"the objects": "needed", "the arm": "needed", "the arm's motion": "not needed", "the contradiction": "hurts"}),
    # nothing matters
    ({k: .95 for k in ("unedited", *parts.EDITS)},
     {"the objects": "not needed", "the arm": "not needed", "the arm's motion": "not needed", "the contradiction": "does not hurt"})])
def test_verdicts(tmp_path, model, chance, words):
    fake(tmp_path, model, chance, np.random.default_rng(3))
    out = partsresults.full(tmp_path, model)
    assert {k: v["verdict"] for k, v in out["verdicts"].items()} == words
    assert out["cross"]["episodes"] == {"fastwam": 200, "openwam": 100}[model]
    assert ("LIBERO-Plus" in out) == (model == "fastwam") and out["LIBERO-10"]["no_arm"]["episodes"] == 200
    text = "\n".join(moreresults.text_of(model, {**dict.fromkeys(("late", "views", "partchunk")), "parts": out, "errors": []}))
    assert "A still arm costs" in text and "still picture" in text


def test_quiet_rule_for_part_2(tmp_path):
    """An old episode that the new rule would have ended counts as not solved."""
    folder, episode = tmp_path / "success", {"episode": {"task": 0}}
    still, moving = np.zeros((400, 3)), np.cumsum(np.full((400, 3), 0.001), 0)
    for name, eef in (("t0_s5", np.r_[still, moving]), ("t0_s6", moving)):
        write_json(folder / f"{name}.json", {**episode, "success": True})
        write_npz(folder / f"{name}.npz", {"eef": eef})
    quiet = protocol()["more"]["parts"]["quiet"]
    for model in ("fastwam", "lingbot_va"):
        assert [r["success"] for r in partsresults.rows(folder, quiet, model).values()] == [False, True]
    assert all(r["success"] for r in partsresults.rows(folder).values())


def test_one_chunk_table(tmp_path):
    rng, cells = np.random.default_rng(0), [*partchunk.CLIPS, "own"]
    true = {"plain": 0.9, "no_arm": 0.4, "no_objects": 0.88, "arm_frozen": 0.1, "objects_frozen": 0.85, "all_frozen": 0.15, "own": 1.0}
    for point in partchunk.POINTS:
        for task in (0, 1, 3, 4):
            for state in range(5, 10):
                write_json(tmp_path / "partchunk" / "fastwam" / point / f"t{task}_s{state}.json", {
                    "unit": f"t{task}_s{state}", "task": task, "cells": cells, "way": {c: true[c] + rng.normal(0, 0.02) for c in cells}})
    write_json(tmp_path / "partchunk" / "fastwam" / "carry" / "t5_s5.json", {"unit": "t5_s5", "task": 5, "skipped": "lifts nothing"})
    out = partsresults.chunk(tmp_path, "fastwam")
    assert out["carry"]["starts"] == 20 and out["carry"]["left out"] == {"t5_s5": "lifts nothing"}
    assert out["carry"]["a still arm"]["mean"] == pytest.approx(0.75, abs=0.03)
    assert out["carry"]["the contradiction"]["mean"] == pytest.approx(0.05, abs=0.03) and "a still arm" not in out["reach"]
    assert "while something is carried" in "\n".join(partsresults.text_of(out, None))


def test_plan(tmp_path, monkeypatch):
    for module in (more, stages, late, views, morecheck, partchunk, parts):
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setenv("STAGES", "late views partchunk parts")  # as in part 4
    monkeypatch.delenv("MODELS", raising=False)
    proto = protocol()
    for model in stages.NAMES:
        for name in proto["more"]["partchunk"]["starts"][model][:3]:
            path = tmp_path / "results" / "competence" / model / "plain" / f"{name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
    counts = {m: len(more.units(proto, "parts", m)) for m in stages.NAMES}
    assert counts == {"fastwam": 1560, "lingbot_va": 350, "openwam": 1300}
    assert {m: len(more.units(proto, "partchunk", m)) for m in stages.NAMES} == dict.fromkeys(stages.NAMES, 6)
    for stage in ("late", "views"):  # part 3 is done: nothing of it runs again
        for model in stages.NAMES:
            for path in more.units(proto, stage, model):
                write_json(path, {"seconds": 1})
    plan = more.jobs([str(i) for i in range(8)])
    assert {job.group for job in plan} == {f"{c}{s}-{m}" for c in ("check-", "") for s in ("partchunk", "parts") for m in stages.NAMES}
    assert sum(job.group == "parts-lingbot_va" for job in plan) == 8 and plan[-1].group == "parts-lingbot_va"
    assert json.dumps([job.name for job in plan])
