"""Part 4 (the arm or the objects) on the real simulator and tiny random models. Needs LIBERO-Plus and its assets."""
import importlib.metadata as metadata
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import tiny
from e1e3 import late, partchunk, parts, success
from e1e3.clips import open_scene
from e1e3.closedloop import SETTINGS, episode, standing
from e1e3.common import protocol
from e1e3.scenes import FORMATS, Edits, tasks_of
from e1e3.sim import CAMERAS

NEW = int(metadata.version("transformers").split(".")[0]) >= 5  # the OpenWAM environment
MODELS = ["openwam"] if NEW else ["fastwam", "lingbot_va"]
DATA = Path(__file__).parent / "data"
RECORDED = {"fastwam": "t4_s5", "lingbot_va": "t0_s5", "openwam": "t4_s5"}
ROW = {"name": "t0_s5", "task": 0, "index": 0, "trial": 5, "seed": 42, "side": 1}


@pytest.fixture(scope="module")
def world():
    proto = protocol()
    return proto, tasks_of(proto)


@pytest.fixture(scope="module")
def policies():
    return {model: tiny.build(model) for model in MODELS}


@pytest.fixture
def work(tmp_path, monkeypatch):
    for model, name in RECORDED.items():
        folder = tmp_path / "results" / "competence" / model / "plain"
        folder.mkdir(parents=True)
        shutil.copy(DATA / f"{model}_{name}.npz", folder / f"{name}.npz")
    for module in (late, partchunk, parts):
        monkeypatch.setattr(module, "WORK", tmp_path)
    return tmp_path


def test_missing_and_frozen_parts(world):
    """With a mug in the hand and on its way: what is left out is gone, what is frozen is where it was, all frozen is the old
    picture to the last pixel, and nothing of this leaves a trace."""
    proto, tasks = world
    old = np.load(DATA / "fastwam_t4_s5.npz")
    scene = open_scene(proto, tasks, 4, 5)
    try:
        lifted, let_go = partchunk.carried({k: old[k].astype(float) for k in old.files}, scene.objects, 0.04)[1:]
        scene.load(Edits(proto, scene, 4, 5).bases["plain"].after)
        commands, now, later = old["commands"].astype(float), {}, {}
        looks = {"plain": {}, "no_arm": {"hide": "arm"}, "no_objects": {"hide": "objects"}}
        for i, command in enumerate(commands[:lifted + 13]):
            scene.remember = i == lifted
            shoot = {lifted: lambda: now.update(scene.shots({k: (v, 256) for k, v in looks.items()}))}.get(i)
            if i == lifted + 12:
                places = scene.drawn
                more = {k: {"freeze": (k, places)} for k in ("arm", "objects", "all")}
                ids = {}

                def shoot():
                    later.update(scene.shots({k: (v, 256) for k, v in {**looks, **more}.items()}))
                    for key, look in {**looks, **more}.items():
                        with scene.look(**look):
                            ids[key] = scene.geom_ids(256)
                    later["again"] = scene.shots({"x": ({}, 256)})["x"]
            scene.step(command, shoot)
        arm, things = scene.part_geoms("arm"), scene.part_geoms("objects")
        assert len(arm) > 50 and len(things) > 50 and not set(arm) & set(things)
        seen = lambda key, geoms: np.isin(ids[key], geoms).mean()
        assert seen("plain", arm) > 0.02 and seen("plain", things) > 0.02
        assert seen("no_arm", arm) == 0 and seen("no_arm", things) >= seen("plain", things)
        assert seen("no_objects", things) == 0 and seen("no_objects", arm) >= seen("plain", arm)
        same = lambda a, b: all(np.array_equal(a[c], b[c]) for c in CAMERAS)
        apart = lambda a, b: min((a[c] != b[c]).any(-1).mean() for c in CAMERAS)
        assert same(later["all"], now["plain"]) and same(later["again"], later["plain"])
        assert all(apart(later[a], later[b]) > 0.005 for a, b in (("arm", "plain"), ("objects", "plain"), ("arm", "all"),
                                                                  ("objects", "all"), ("arm", "objects"), ("plain", "all")))
    finally:
        scene.close()


@pytest.mark.parametrize("model", MODELS)
def test_futures_of_an_episode(world, policies, model):
    """Every condition runs. A render that is not acted on leaves no trace. As long as nothing is touched the objects do not
    move, so freezing them changes nothing, and freezing the arm or everything is the same. (The random LingBot-VA model
    knocks things over in its first 12 steps.)"""
    proto, tasks = world
    policy, replan, made = policies[model], SETTINGS[model]["replan"], {}
    two = 28 if model == "lingbot_va" else 2 * replan  # steps of the first two calls

    def play(future, limit=two):
        scene, seed = success.open_episode(proto, tasks, {}, ROW, model)
        scene.remember = isinstance(future, parts.PartsFuture)
        clips = []
        if future is not None:
            render = future.clip
            future.clip = lambda *a: clips.append(render(*a)) or clips[-1]
        try:
            summary, arrays = episode(policy, scene, scene.warm, seed, future=future, limit=limit)
        finally:
            scene.close()
        return summary, arrays, clips

    _, normal, _ = play(None)
    _, silent, _ = play(parts.PartsFuture(freeze="arm", replan=replan, execute="own"))
    for key in ("commands", "eef", "objects", "turns"):
        assert np.array_equal(silent[key], normal[key]), key
    moves = model == "lingbot_va" and np.abs(normal["objects"][:13] - normal["objects"][0]).max() > 1e-3
    for name, edit in {"unedited": {}, **parts.EDITS}.items():
        summary, arrays, made[name] = play(parts.PartsFuture(**edit, replan=replan, measure=bool(edit)))
        assert summary["steps"] == two and len(made[name]) == 2 + bool(edit)  # one more to measure the edit
        change = summary["future"]["latent_change"]
        assert change is None if name == "unedited" else (change > 0) == (name != "objects_frozen" or moves)
    first = {name: clips[-2] for name, clips in made.items()}  # the first call: all of them start from the same state
    same = lambda a, b: all(np.array_equal(first[a][c], first[b][c]) for c in CAMERAS)
    assert same("objects_frozen", "unedited") == same("arm_frozen", "all_frozen") == (not moves)
    assert not same("arm_frozen", "unedited") and not same("arm_frozen", "objects_frozen")
    for camera in CAMERAS:
        assert all(np.array_equal(frame, first["all_frozen"][camera][0]) for frame in first["all_frozen"][camera])
        assert np.array_equal(first["all_frozen"][camera][0], first["unedited"][camera][0])
        assert not np.array_equal(first["no_arm"][camera][0], first["unedited"][camera][0])


def test_nothing_moves(world, policies):
    """An episode in which the hand stands still ends early and counts as not solved."""
    assert not standing([np.zeros(3)] * 20, {"steps": 20, "metres": 0.01})
    assert standing([np.zeros(3)] * 21, {"steps": 20, "metres": 0.01})
    assert not standing([np.array([0, 0, 0.0006 * i]) for i in range(40)], {"steps": 20, "metres": 0.01})
    proto, tasks = world
    model = MODELS[0]
    scene, seed = success.open_episode(proto, tasks, {}, ROW, model)
    still = parts.PartsFuture(freeze="arm")
    still.decide = lambda *a: np.tile(np.r_[np.zeros(6), -1.0], (32, 1))
    try:
        summary, _ = episode(policies[model], scene, scene.warm, seed, future=still, limit=200, quiet={"steps": 40, "metres": 0.01})
        assert summary["stood_still"] and not summary["success"] and 40 <= summary["steps"] <= 60
        summary, _ = episode(policies[model], scene, scene.warm, seed, future=still, limit=60)
        assert "stood_still" not in summary and summary["steps"] == 60
    finally:
        scene.close()


def test_carry_windows():
    height = np.zeros((101, 2, 3))
    height[30:80, 1, 2] = 0.1
    commands = np.full((100, 7), -1.0)
    commands[25:80, 6] = 1.0
    assert partchunk.carried({"objects": height, "commands": commands}, ["a", "b"], 0.04) == ("b", 30, 80)
    assert partchunk.carried({"objects": height * 0, "commands": commands}, ["a", "b"], 0.04) is None
    rules = protocol()["more"]["partchunk"]
    assert partchunk.carry_window("fastwam", 30, 80, rules) == (39, 0, 32)
    assert partchunk.carry_window("openwam", 30, 50, rules) == (30, 0, 20)
    for lifted in range(5, 90, 7):
        for length in range(20, 160, 9):
            start, chunk, steps = partchunk.carry_window("lingbot_va", lifted, lifted + length, rules)
            assert start == late.chunk_start(chunk) and lifted <= start and steps == min(32, lifted + length - start)
            start, _, steps = partchunk.carry_window("fastwam", lifted, lifted + length, rules)
            assert lifted <= start and steps == min(32, length) and start + steps <= lifted + length


@pytest.mark.parametrize("point", partchunk.POINTS)
@pytest.mark.parametrize("model", MODELS)
def test_one_chunk(world, policies, work, model, point):
    proto, tasks = world
    name, policy = RECORDED[model], policies[model]
    start = partchunk.PartStart(proto, tasks, name, model, point)
    try:
        assert start.skipped is None, start.skipped
        count = len(start.clips["plain"]["wrist"])
        assert set(start.clips) == set(partchunk.CLIPS) and count == (33 if model == "lingbot_va" else 9)
        until = start.steps + 1 if model == "lingbot_va" else start.steps // 4 + 1  # frames before the first touch
        same = lambda a, b: all(np.array_equal(start.clips[a][c][:until], start.clips[b][c][:until]) for c in CAMERAS)
        assert same("arm_frozen", "all_frozen") == same("objects_frozen", "plain") == (point == "reach")
        for camera in CAMERAS:
            still = start.clips["all_frozen"][camera]
            assert all(np.array_equal(frame, still[0]) for frame in still)
            assert np.array_equal(still[0], start.lives["plain"]["shots"][-1]["live"][camera])
        old = late.recorded(model, name)
        there = start.start + start.steps
        assert np.abs(start.scripts["plain"][start.steps] - old["eef"][there]).max() < 1e-6
    finally:
        start.close()
    out = work / "results" / "partchunk" / model / point / f"{name}.json"
    partchunk.run_start(policy, tasks, proto, point, name, out)
    row = json.loads(out.read_text())
    assert row["checks"]["putback"] == 0 and set(row["way"]) == {*partchunk.CLIPS, "own"}
    if point == "reach" and model != "lingbot_va":  # its clip goes on for some steps after the touch
        assert row["way"]["arm_frozen"] == row["way"]["all_frozen"] and row["way"]["objects_frozen"] == row["way"]["plain"]
    assert all(0 < v["all"] for k, v in row["latent_change"].items() if k in ("no_arm", "no_objects", "arm_frozen"))
