"""Part 3 on the real simulator and tiny random models. Needs LIBERO-Plus and its assets.

The two recorded episodes in tests/data are from the full run of 24 December. Their commands must lead to the same place
here, to the last bit."""
import importlib.metadata as metadata
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import tiny
from e1e3 import late, morecheck, views
from e1e3.clips import open_scene
from e1e3.closedloop import SETTINGS, episode, episode_seed, small
from e1e3.common import protocol, write_json, write_npz
from e1e3.models import observation
from e1e3.scenes import FORMATS, Edits, tasks_of
from e1e3.sim import CAMERAS, Scene
from e1e3.success import variants

NEW = int(metadata.version("transformers").split(".")[0]) >= 5  # the OpenWAM environment
MODELS = ["openwam"] if NEW else ["fastwam", "lingbot_va"]
DATA = Path(__file__).parent / "data"
RECORDED = {"fastwam": "t4_s5", "lingbot_va": "t0_s5", "openwam": "t4_s5"}


@pytest.fixture(scope="module")
def world():
    proto = protocol()
    return proto, tasks_of(proto), variants(proto)


@pytest.fixture(scope="module")
def policies():
    return {model: tiny.build(model) for model in MODELS}


@pytest.fixture
def work(tmp_path, monkeypatch):
    """An empty work folder with one recorded normal episode per model."""
    for model, name in RECORDED.items():
        folder = tmp_path / "results" / "competence" / model / "plain"
        folder.mkdir(parents=True)
        shutil.copy(DATA / f"{model}_{name}.npz", folder / f"{name}.npz")
    for module in (late, views):
        monkeypatch.setattr(module, "WORK", tmp_path)
    return tmp_path


def variant(proto, key):
    row = proto["full"]["variants"][key]
    return {"name": f"v{key}_42", "variant": int(key), "index": int(key), "trial": 0, "seed": 42, "task": row["task"],
            "category": row["category"]}


# --- the normal twin -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["689", "1493"])  # another camera, sensor noise: these need no extra scene files
def test_normal_view_is_the_original_scene(world, key):
    """The twin's pictures of the changed scene are those of the original scene in which the same commands ran, pixel by
    pixel. Drawing them changes nothing in the changed scene."""
    proto, tasks, plus = world
    row = variant(proto, key)
    scene, _ = views.open_pair(proto, tasks, plus, row, "fastwam")
    alone = Scene(tasks[row["task"]][0], plus[key][1]()[0], warmup=30, seed=scene.seeds[0], episode_seed=scene.seeds[1])
    try:
        assert scene.twin.apart == {"metres": 0.0, "pixels": 0.0, "still": 0.0}
        rng = np.random.default_rng(1)
        plan = np.concatenate([np.clip(np.cumsum(rng.normal(0, 0.1, (12, 6)), 0), -0.6, 0.6), -np.ones((12, 1))], 1)
        for command in plan:
            one, two = {}, {}
            scene.step(command, lambda: one.update(scene.shots({"n": (views.NORMAL, 128), "c": ({}, 128)})))
            alone.step(command, lambda: two.update(alone.shots({"x": ({}, 128)})))
            for camera in CAMERAS:
                assert np.array_equal(one["n"][camera], two["x"][camera]), camera
            assert np.array_equal(scene.eef(), alone.eef())
            assert np.array_equal(scene.object_positions(), alone.object_positions())
        noisy = scene.spoil(one["c"], 3)
        assert (noisy["agentview"] != one["n"]["agentview"]).any(-1).mean() > 0.2
        assert np.array_equal(noisy["wrist"], one["n"]["wrist"])
    finally:
        scene.close()
        alone.close()


@pytest.mark.parametrize("model", MODELS)
def test_two_views(world, policies, model):
    """Two equal views give the normal episode, and the normal view on both sides gives the original scene's episode."""
    proto, tasks, plus = world
    two, original = morecheck.same_paths(policies[model], proto, tasks, plus, variant(proto, "689"), calls=3)
    assert two == 0 and original == 0


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("condition", ["imagination_normal", "action_normal"])
def test_each_side_sees_its_view(world, policies, model, condition):
    """The video is what the policy imagines when it lives in the one scene (and does what was really done), and the
    commands are what it makes of that video when it lives in the other."""
    proto, tasks, plus = world
    policy, row, replan, calls = policies[model], variant(proto, "689"), SETTINGS[model]["replan"], 3
    scene, seed = views.open_pair(proto, tasks, plus, row, model)
    dreams = []

    class Watched(views.TwoViews):
        def decide(self, policy, *args):
            inner = policy.run

            def run(*a, **k):
                out = inner(*a, **k)
                if not {"future", "imagined"} & set(k):
                    dreams.append(out.used)
                return out

            policy.run = run
            try:
                return super().decide(policy, *args)
            finally:
                del policy.run

    acts, future = views.looks_of(condition)
    size = FORMATS[policy.form][0]
    try:
        assert views.looks_of(condition)[1].look == future.look != acts
        _, arrays = episode(policy, scene, scene.warm, seed, look=acts, future=Watched(future.look), limit=calls * replan)
        # the same commands again; what does each side see on the way?
        at = [0, *(late.chunk_start(i) for i in (1, 2))] if model == "lingbot_va" else [i * replan for i in range(calls)]
        both = {"dream": future.look, "act": acts}
        done = late.repeat(scene, scene.warm, arrays["commands"][:at[-1]], both, size, True)
        words = scene.instruction
    finally:
        scene.close()
    see = lambda key, step: observation(done["shots"][step][key], done["states"][step], words)
    for call, step in enumerate(at):
        extra = {"chunk": call, "video_seed": seed + call} if model == "lingbot_va" else {}
        side = {}
        for key in both:
            if model == "lingbot_va":
                policy.recall(late.relive(policy, [see(key, s) for s in range(step + 1)], arrays["commands"], call))
            seen = see(key, step)
            ready = seen if model == "lingbot_va" else policy.observe(seen.cameras, seen.state, seen.instruction)
            if key == "dream":
                side[key] = policy.run(ready, seed + call, **extra)
            else:
                video = {"imagined" if model == "openwam" else "future": side["dream"].used}
                side[key] = policy.run(ready, seed + call, **video, **extra)
        a, b = (x if isinstance(x, list) else [x] for x in (side["dream"].used, dreams[call]))
        assert len(a) == len(b) and all((p == q).all() for p, q in zip(a, b)), call
        end = min(step + len(side["act"].commands), len(arrays["commands"]), at[call + 1] if call + 1 < len(at) else 10**6)
        assert np.array_equal(side["act"].commands[:end - step], arrays["commands"][step:end]), call
        assert not np.array_equal(side["act"].commands, side["dream"].commands)


def test_colours_are_matched():
    """A clip that only drifted in colour comes back to the live frame, although an arm moves through it. A clip that did not
    drift stays as it is."""
    rng = np.random.default_rng(0)
    first = np.kron(rng.integers(40, 200, (28, 56, 3)), np.ones((8, 8, 1))).astype(np.float64)
    clip = np.stack([first] * 9)
    for i in range(1, 9):
        clip[i, 60:160, 8 * i:8 * i + 50] = 128 + 5 * rng.normal(size=(100, 50, 3))  # the arm
    clip = np.clip(np.rint(clip), 0, 255)
    drift = np.stack([np.tile([1.12, 1.05, 0.9], (224, 1)), np.tile([0.8, 1.0, 1.2], (224, 1))]).reshape(448, 3)  # per camera
    changed = np.array(clip)
    changed[1:] *= drift
    back, factors = views.matched(np.clip(np.rint(changed), 0, 255).astype(np.uint8))
    assert np.array_equal(back[0], clip[0]) and factors.shape == (8, 2, 3)
    assert np.allclose(factors, 1 / drift[[0, -1]], atol=0.01)
    assert np.abs(back[1:].astype(float) - clip[1:]).mean() < 0.7 < 5 < np.abs(changed[1:] - clip[1:]).mean()
    same, factors = views.matched(clip.astype(np.uint8))
    assert np.array_equal(same, clip) and np.allclose(factors, 1, atol=1e-3)


@pytest.mark.skipif(NEW, reason="Fast-WAM only")
@pytest.mark.parametrize("condition", views.REPAIRS)
def test_repaired_futures(world, policies, condition):
    proto, tasks, plus = world
    policy = policies["fastwam"]
    scene, seed = views.open_pair(proto, tasks, plus, variant(proto, "1493"), "fastwam", twin=False)
    try:
        acts, future = views.looks_of(condition)
        summary, arrays = episode(policy, scene, scene.warm, seed, look=acts, future=future, limit=20)
        assert summary["steps"] == 20 and arrays["colours"].shape == (2, 9, 2, 3)
        assert ("factors" in arrays) == (condition == "matched") and np.isfinite(summary["future"]["brighter_by"])
    finally:
        scene.close()


# --- the later start ----------------------------------------------------------------------------------------------------------
def test_windows():
    rules = protocol()["more"]["late"]
    assert late.window("fastwam", 47, rules) == (14, 0, 32) and late.window("openwam", 20, rules) == (0, 0, 19)
    assert [late.chunk_start(i) for i in range(5)] == [0, 12, 28, 44, 60]
    assert late.window("lingbot_va", 71, rules) == (44, 3, 26)
    assert late.window("lingbot_va", 30, rules) == (0, 0, 28) and late.window("lingbot_va", 33, rules) == (12, 1, 20)
    for touch in range(33, 120):
        start, chunk, steps = late.window("lingbot_va", touch, rules)
        assert start == late.chunk_start(chunk) and 20 <= steps <= 32 and touch - 4 <= start + steps < touch


@pytest.mark.parametrize("model", MODELS)
def test_later_start(world, policies, work, model):
    """The recorded episode leads to the same start as on our side; every cell runs; the clips differ only as they should."""
    proto, tasks, _ = world
    name, policy = RECORDED[model], policies[model]
    start = late.LateStart(proto, tasks, name, model)
    try:
        wanted = {"fastwam": (47, 14, 32), "lingbot_va": (71, 44, 26)}.get(model)
        assert start.skipped is None and start.meta["arm_apart_m"] == start.meta["others_apart_m"] == 0
        assert wanted is None or (start.meta["touch"], start.start, start.steps) == wanted
        assert abs(start.meta["arm_shift_m"] - 0.03) < 0.002
        clips, count = start.clips, 33 if model == "lingbot_va" else 9
        assert all(len(clip[c]) == count for clip in clips.values() for c in CAMERAS)
        for camera in CAMERAS:  # what is seen first: the live view of each target place (settled, so equal but for a few pixels)
            assert np.array_equal(clips["T0A0"][camera][0], start.lives["plain"]["shots"][-1]["live"][camera])
            assert np.array_equal(clips["T1A1"][camera][0], start.lives["target"]["shots"][-1]["live"][camera])
            for drawn, real in (("T1A0", "T1A1"), ("T0A1", "T0A0")):
                assert (clips[drawn][camera][0] != clips[real][camera][0]).any(-1).mean() < 0.002
        assert np.array_equal(start.scripts["T0A0"], start.scripts["T1A0"])
        assert np.array_equal(start.scripts["T0A1"], start.scripts["T1A1"])
        old = late.recorded(model, name)
        assert np.abs(start.scripts["T0A0"][:start.steps + 1] - old["eef"][start.start:start.start + start.steps + 1]).max() < 1e-6
    finally:
        start.close()
    out = work / "results" / "late" / model / f"{name}.json"
    late.run_start(policy, tasks, proto, name, out)
    row = json.loads(out.read_text())
    assert row["checks"]["putback"] == 0 and set(row["response"]) >= {"coherent", "target alone", "own future, target really moved"}
    with np.load(out.with_suffix(".npz")) as data:
        assert {f"{s}/{c}/eef" for s in proto["seeds"] for c in (*late.CELLS, "own", "own:target")} <= set(data.files)
        assert all(data[k].shape == (33, 3) for k in data.files if k.endswith("/eef"))
        first = data["0/L0T0A0/eef"][0]
        assert all(np.allclose(data[k][0], first, atol=1e-6) for k in data.files if k.endswith("/eef"))
        assert not np.array_equal(data["0/L0T0A0/eef"], data["0/L0T1A1/eef"])


@pytest.mark.parametrize("model", MODELS)
def test_recorded_episode_goes_on(world, policies, work, model):
    """An episode that this (tiny) model played itself: repeated up to its third call, it goes on exactly as recorded."""
    proto, tasks, _ = world
    policy, name = policies[model], "t4_s5"
    scene = open_scene(proto, tasks, 4, 5)
    try:
        base = Edits(proto, scene, 4, 5).bases["plain"]
        _, arrays = episode(policy, scene, base, episode_seed(42, 4, 5), limit=3 * SETTINGS[model]["replan"] + 4)
    finally:
        scene.close()
    write_npz(work / "results" / "competence" / model / "plain" / f"{name}.npz", small(arrays))
    assert morecheck.same_as_recorded(policy, proto, tasks, name) < 1e-6
