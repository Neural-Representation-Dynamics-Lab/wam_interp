"""The scripted look (parts 5 and 6) on the real simulator and tiny random models, and its analysis on made-up results. Needs LIBERO-Plus and its assets."""
import importlib.metadata as metadata
import json

import numpy as np
import pytest

import tiny
from e1e3 import more, morecheck, scripted, scriptedresults, stages, views
from e1e3.closedloop import SETTINGS, episode
from e1e3.common import protocol, write_json
from e1e3.models import observation
from e1e3.scenes import FORMATS, tasks_of
from e1e3.sim import CAMERAS, Scene
from e1e3.success import variants

NEW = int(metadata.version("transformers").split(".")[0]) >= 5  # the OpenWAM environment
MODEL = "openwam" if NEW else "fastwam"
CLOSE = 1e-9  # another CPU may round the last digits differently


@pytest.fixture(scope="module")
def world():
    proto = protocol()
    return proto, tasks_of(proto), variants(proto)


@pytest.fixture(scope="module")
def policy():
    return tiny.build(MODEL)


def camera_row(proto, key="689"):
    row = proto["full"]["variants"][key]
    return {"name": f"v{key}_42", "variant": int(key), "index": int(key), "trial": 0, "seed": 42, "task": row["task"],
            "category": row["category"]}


@pytest.mark.parametrize("key", ["689", "1493"])  # another camera, sensor noise: these need no extra scene files
def test_only_the_look_differs(world, policy, key):
    """In all four conditions the motion is the plan from the normal look. Every clip and live view is the one it should be, and
    the actions are what the policy makes of exactly these."""
    proto, tasks, plus = world
    row, replan, size = camera_row(proto, key), SETTINGS[MODEL]["replan"], FORMATS[policy.form][0]
    steps = [s for s in FORMATS[policy.form][1] if s]
    # what everything looks like, made here in two separate scenes
    state = plus[str(row["variant"])][1]()[0]
    changed, seed = views.open_pair(proto, tasks, plus, row, MODEL, twin=False)
    words, seeds = changed.instruction, changed.seeds
    first, clips, plan = {}, {}, None
    for name in ("normal", "changed"):
        scene = changed if name == "changed" else Scene(tasks[row["task"]][0], state, warmup=30, seed=seeds[0], episode_seed=seeds[1])
        try:
            got, robot = scene.observe(scene.warm, {"x": ({}, size)})
            noisy = scene.spoil if name == "changed" else lambda images, seed: images
            first[name] = noisy(got["x"], seed + 7919)
            if name == "normal":
                plan = policy.run(policy.observe(first[name], robot, words), seed).commands
            frames = [first[name]]
            scene.load(scene.warm.after)
            for i, command in enumerate(plan, 1):
                scene.step(command, (lambda: frames.append(scene.shots({"x": ({}, size)})["x"])) if i in steps else None)
            frames[1:] = [noisy(f, seed + 104729 * (k + 1)) for k, f in enumerate(frames[1:])]
            clips[name] = {c: np.stack([f[c] for f in frames]) for c in CAMERAS}
        finally:
            scene.close()
    same = lambda a, b: (a != b).any(-1).mean() < 1e-4
    assert not same(clips["normal"]["agentview"], clips["changed"]["agentview"])
    results = {}
    for condition, (video, live) in scripted.CONDITIONS.items():
        scene, seed = views.open_pair(proto, tasks, plus, row, MODEL)
        future = scripted.ScriptedLook(video, live)
        made, render = [], future.clip
        future.clip = lambda *a: made.append(render(*a)) or made[-1]
        try:
            summary, arrays = episode(policy, scene, scene.warm, seed, look=live, future=future, limit=2 * replan)
        finally:
            scene.close()
        assert summary["steps"] == 2 * replan and summary["calls"] == 2 and len(made) == 3  # one more to compare the looks
        name = lambda look: "normal" if look else "changed"
        for camera in CAMERAS:
            assert same(made[0][camera], clips[name(video)][camera]), (condition, camera)
            other = "changed" if video else "normal"
            assert same(made[1][camera], clips[other][camera]), (condition, camera)
        assert np.abs(arrays["own"][0] - plan[:replan]).max() < CLOSE
        shown = policy.run(policy.observe(first[name(live)], robot_at(tasks, row, state, seeds), words), seed,
                           future=policy.encode(clips[name(video)])).commands
        assert np.abs(arrays["commands"][:replan] - shown[:replan]).max() < 1e-3, condition
        assert summary["future"]["latent_change"] > 0
        results[condition] = arrays["commands"]
    assert all(np.abs(results[a] - results[b]).max() > 0 for a in results for b in results if a < b)


def robot_at(tasks, row, state, seeds):
    scene = Scene(tasks[row["task"]][0], state, warmup=30, seed=seeds[0], episode_seed=seeds[1])
    try:
        return scene.observe(scene.warm, {})[1]
    finally:
        scene.close()


def test_check_and_episode_files(world, policy, tmp_path, monkeypatch):
    proto, tasks, plus = world
    for module in (scripted, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    row = camera_row(proto)
    write_json(tmp_path / "scenes" / "views" / "v689.json", {"variant": 689})
    monkeypatch.setitem(proto["more"]["scripted"], "categories", ["Camera Viewpoints"])
    monkeypatch.setattr(morecheck, "usable", lambda *_: [row])
    checks = morecheck.check_scripted(policy, proto, tasks)
    assert len(checks) == 1 + 4 + 2 and all(checks.values()), checks
    write_json(tmp_path / "scenes" / "views" / "v689.json", {"variant": 689, "error": "no such file"})
    scripted.run_episode(policy, proto, tasks, plus, "changed/v689_42", "changed", row, tmp_path / "x")
    assert "cannot be used" in json.loads((tmp_path / "x" / "changed" / "v689_42.json").read_text())["skipped"]


# --- lists, plan and analysis ---------------------------------------------------------------------------------------------
def test_lists_and_plan(tmp_path, monkeypatch):
    for module in (more, stages, scripted, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setenv("STAGES", "scripted")
    monkeypatch.delenv("MODELS", raising=False)
    monkeypatch.delenv("E1E3_TINY", raising=False)
    proto = protocol()
    units = scripted.episodes_of(proto, "fastwam")
    assert len(units) == len({n for n, _, _ in units}) == 40 * 5 * 4 and len(scripted.episodes_of(proto, "openwam")) == 40 * 2 * 4
    assert scripted.episodes_of(proto, "lingbot_va") == [] and [c for _, c, _ in units[:4]] == list(scripted.CONDITIONS)
    assert {r["seed"] for _, _, r in units[:160]} == {42}
    old = {n.split("/")[1] for n, _, _ in views.episodes_of(proto, "fastwam")}
    assert {n.split("/")[1] for n, _, _ in units} <= old  # the same episodes as in run 2
    plan = more.jobs([str(i) for i in range(8)])
    assert [j.name for j in plan[:3]] == ["scenes-views", "check-scripted-fastwam", "check-scripted-openwam"]
    assert [j.group for j in plan[3:]] == ["scripted-fastwam"] * 8 + ["scripted-openwam"] * 8
    assert [r[:4] for r in more.progress(proto)] == [("scripted", "fastwam", 800, 0), ("scripted", "openwam", 320, 0)]


def fake(folder, chance, names, seeds=(42, 43, 44, 45, 46), rng=None):
    for key, v in protocol()["full"]["variants"].items():
        if v["category"] in scriptedresults.KINDS[:2]:  # part 5 had light and camera
            for seed in seeds:
                luck = rng.random()
                for name, p in zip(names, chance):
                    write_json(folder / name / f"v{key}_{seed}.json", {"success": bool(luck < p), "future": {"latent_change": 0.3},
                               "episode": {"variant": int(key), "task": v["task"], "category": v["category"]}})


@pytest.mark.parametrize("chance, mismatch, look", [
    ((0.9, 0.3, 0.3, 0.95), "costs success", "costs less than 10 points"), ((0.4, 0.4, 0.95, 0.95), "costs less than 10 points", "costs success"),
    ((0.9, 0.9, 0.9, 0.9), "costs less than 10 points", "costs less than 10 points"), ((0.3, 0.9, 0.9, 0.95), "raises success", "costs success")])
def test_analysis(tmp_path, monkeypatch, chance, mismatch, look):
    monkeypatch.delenv("E1E3_TINY", raising=False)
    rng = np.random.default_rng(3)
    fake(tmp_path / "scripted" / "fastwam", chance, scriptedresults.WAYS, rng=rng)
    fake(tmp_path / "views" / "fastwam", (0.8, 0.3, 0.98, 1.0), scriptedresults.OWN.values(), rng=rng)
    sorted((tmp_path / "scripted" / "fastwam" / "normal").glob("*.json"))[0].unlink()  # an episode that is not finished
    out = scriptedresults.scripted(tmp_path, "fastwam")
    assert sum(t["episodes"] for t in out["kinds"].values()) == 199
    c, v, l, n = chance
    for t in out["kinds"].values():
        assert t["scenes"] == 20 and t["mismatch"]["mean"] == pytest.approx((v + l - c - n) / 2, abs=0.12)
        words = [t["verdicts"][k]["verdict"] for k in ("mismatch", "changed look on both, against normal on both")]
        assert words[0] == mismatch and words[1] in (look, "costs success", "not settled")
        assert t["own video"]["mismatch"]["mean"] == pytest.approx((0.3 + 0.98 - 0.8 - 1.0) / 2, abs=0.12)
    text = "\n".join(scriptedresults.text_of(out))
    assert "Light Conditions, scripted motion" in text and "run 2, its own video" in text and mismatch in text
    assert scriptedresults.scripted(tmp_path, "openwam") is None
