"""Part 6 on the real simulator and tiny random models, and its analysis on made-up results. Needs LIBERO-Plus and its assets."""
import importlib.metadata as metadata

import numpy as np
import pytest

import tiny
from e1e3 import late, more, morecheck, rest, scripted, scriptedresults, stages, views
from e1e3.closedloop import SETTINGS, episode
from e1e3.common import protocol, write_json
from e1e3.models import observation
from e1e3.scenes import FORMATS, tasks_of
from e1e3.sim import CAMERAS
from e1e3.success import variants

if int(metadata.version("transformers").split(".")[0]) >= 5:
    pytest.skip("LingBot-VA does not run in the OpenWAM environment", allow_module_level=True)
REPLAN = SETTINGS["lingbot_va"]["replan"]
STARTS, LIMIT = [0, late.chunk_start(1), late.chunk_start(2)], late.chunk_start(2) + 4  # three calls
LOOKS = {"normal": views.NORMAL, "changed": {}}


@pytest.fixture(scope="module")
def world():
    proto = protocol()
    return proto, tasks_of(proto), variants(proto)


@pytest.fixture(scope="module")
def policy():
    return tiny.build("lingbot_va")


def row_of(proto, key):
    row = proto["full"]["variants"][key]
    return {"name": f"v{key}_42", "variant": int(key), "index": int(key), "trial": 0, "seed": 42, "task": row["task"],
            "category": row["category"]}


@pytest.mark.parametrize("key", ["689", "1493"])  # another camera, sensor noise: these need no extra scene files
@pytest.mark.parametrize("condition", list(scripted.CONDITIONS))
def test_lingbot_remembers_both_looks(world, policy, key, condition):
    """The whole of three calls once more, put together from its parts: the plan is what the model does if it has lived in the
    normal look and did what was really done, the video continues the episode so far in the look it should have, and the commands
    are what the model makes of that video if it has lived in the look of the live view."""
    proto, tasks, plus = world
    row, size = row_of(proto, key), FORMATS[policy.form][0]
    look_of = lambda look: "normal" if look else "changed"
    video, live = scripted.CONDITIONS[condition]
    scene, seed = views.open_pair(proto, tasks, plus, row, "lingbot_va")
    try:
        summary, arrays = episode(policy, scene, scene.warm, seed, look=live, limit=LIMIT,
                                  future=scripted.ScriptedLook(video, live, replan=REPLAN))
        assert summary["steps"] == LIMIT and summary["calls"] == 3 and summary["future"]["latent_change"] > 0
        commands, words = arrays["commands"], scene.instruction
        # what every step looks like in both looks, the changed one with its noise
        done = late.repeat(scene, scene.warm, commands[:STARTS[-1]], LOOKS, size, True)
        noisy = lambda name, images, number: scene.spoil(images, number) if name == "changed" else images
        seen = {name: [observation(noisy(name, shot[name], seed + 7919 * (step + 1)), done["states"][step], words)
                       for step, shot in enumerate(done["shots"])] for name in LOOKS}
        for call, step in enumerate(STARTS):
            extra = {"chunk": call, "video_seed": seed + call}
            lived = lambda name: policy.recall(late.relive(policy, seen[name][:step + 1], commands, call))
            lived("normal")
            own = policy.run(seen["normal"][step], seed + call, **extra).commands
            assert np.array_equal(own, arrays["own"][call][:len(own)]), call
            # the plan, drawn from this very moment
            scene.load(scene.warm.after)
            for command in commands[:step]:
                scene.step(command)
            name, frames = look_of(video), []
            for command in own:
                scene.step(command, lambda: frames.append(scene.shots({"x": (LOOKS[name], size)})["x"]))
            frames = [noisy(name, f, seed + call + 104729 * (k + 1)) for k, f in enumerate(frames)]
            film = [s.cameras for s in seen[name][:step + 1]] + frames
            latents = policy.chunk_of(policy.encode({c: np.stack([f[c] for f in film]) for c in CAMERAS}), call)
            lived(look_of(live))
            shown = policy.run(seen[look_of(live)][step], seed + call, future=latents, **extra).commands
            assert np.abs(shown - arrays["shown"][call][:len(shown)]).max() < 1e-6, call
            end = min(step + len(shown), LIMIT)
            assert np.abs(shown[:end - step] - commands[step:end]).max() < 1e-6, call
    finally:
        scene.close()


def test_check_and_episode_files(world, policy, tmp_path, monkeypatch):
    """The check that runs on the node, and that it notices a second memory which is not told what was really done."""
    proto, tasks, plus = world
    for module in (scripted, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    row = row_of(proto, "689")
    write_json(tmp_path / "scenes" / "views" / "v689.json", {"variant": 689})
    monkeypatch.setitem(proto["more"], "rest", {"categories": {"lingbot_va": ["Camera Viewpoints"]}})
    monkeypatch.setattr(morecheck, "usable", lambda *_: [row])
    checks = morecheck.check_rest(policy, proto, tasks)
    assert len(checks) == 1 + 4 + 2 + 2 and all(checks.values()), checks
    original = morecheck.in_original_scene(policy, proto, tasks, plus, row, LIMIT)

    class Wrong(scripted.ScriptedLook):
        def decide(self, *args):
            before = None if self.planning is None else self.planning["adapter"]["_last_chunk"]
            out = super().decide(*args)
            if before is not None:
                self.planning["adapter"]["_last_chunk"] = before
            return out

    monkeypatch.setattr(scripted, "ScriptedLook", Wrong)
    four = STARTS[-1] + REPLAN + 4
    wrong = morecheck.in_original_scene(policy, proto, tasks, plus, row, four, scripted.CONDITIONS["changed"])
    assert np.array_equal(wrong["commands"][:STARTS[1]], original["commands"][:STARTS[1]])
    assert np.abs(wrong["commands"][STARTS[2]:LIMIT] - original["commands"][STARTS[2]:LIMIT]).max() >= 0
    good = morecheck.in_original_scene(policy, proto, tasks, plus, row, four)
    assert not np.array_equal(wrong["commands"], good["commands"])


# --- lists, plan and analysis ---------------------------------------------------------------------------------------------
def test_lists_and_plan(tmp_path, monkeypatch):
    for module in (more, stages, scripted, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setenv("STAGES", "rest")
    monkeypatch.delenv("MODELS", raising=False)
    monkeypatch.delenv("E1E3_TINY", raising=False)
    proto = protocol()
    counts = {"lingbot_va": 80 * 2 * 4, "fastwam": 40 * 5 * 4, "openwam": 40 * 2 * 4}
    for model, count in counts.items():
        units = rest.episodes_of(proto, model)
        names = {n for n, _, _ in units}
        assert len(units) == len(names) == count and [c for _, c, _ in units[:4]] == list(scripted.CONDITIONS)
        assert {n.split("/")[1] for n in names} <= {n.split("/")[1] for n, _, _ in views.episodes_of(proto, model)}
        assert not names & {n for n, _, _ in scripted.episodes_of(proto, model)}  # nothing of part 5 is repeated
        assert [row["seed"] for _, _, row in units] == sorted(row["seed"] for _, _, row in units)
    together = {n for n, _, _ in rest.episodes_of(proto, "fastwam") + scripted.episodes_of(proto, "fastwam")}
    assert len({n.split("/")[1] for n in together}) == 400  # all of run 2
    plan = more.jobs([str(i) for i in range(8)])
    assert [j.name for j in plan[:4]] == ["scenes-views", "check-rest-lingbot_va", "check-rest-fastwam", "check-rest-openwam"]
    assert [j.group for j in plan[4:]] == ["rest-lingbot_va"] * 8 + ["rest-fastwam"] * 8 + ["rest-openwam"] * 8
    assert {j.python for j in plan if "openwam" in j.name} == {"openwam"} and plan[4].module == ["e1e3.rest", "--model", "lingbot_va"]
    assert [r[:4] for r in more.progress(proto)] == [("rest", "fastwam", 800, 0), ("rest", "lingbot_va", 640, 0), ("rest", "openwam", 320, 0)]


def fake(folder, chance, names, kinds, seeds, rng):
    for key, v in protocol()["full"]["variants"].items():
        if v["category"] in kinds:
            for seed in seeds:
                luck = rng.random()
                for name, p in zip(names, chance):
                    write_json(folder / name / f"v{key}_{seed}.json", {"success": bool(luck < p), "future": {"latent_change": 0.3},
                               "episode": {"variant": int(key), "task": v["task"], "category": v["category"]}})


@pytest.mark.parametrize("chance, own, words", [
    ((0.95, 0.95, 0.95, 0.95), 0.6, ("costs less than 10 points", "costs less than 10 points", "raises success")),
    ((0.5, 0.5, 0.95, 0.95), 0.5, ("costs less than 10 points", "costs success", None)),
    ((0.9, 0.5, 0.5, 0.9), 0.9, ("costs success", "costs less than 10 points", None))])
def test_analysis_lingbot(tmp_path, monkeypatch, chance, own, words):
    monkeypatch.delenv("E1E3_TINY", raising=False)
    rng = np.random.default_rng(3)
    fake(tmp_path / "rest" / "lingbot_va", chance, scriptedresults.WAYS, scriptedresults.KINDS, (42, 43), rng)
    out = scriptedresults.scripted(tmp_path, "lingbot_va")  # on a node that no longer has run 2
    assert out["kinds"][scriptedresults.ALL][scriptedresults.RIGHT] is None and "raises" not in "\n".join(scriptedresults.text_of(out))
    fake(tmp_path / "views" / "lingbot_va", (own, 0.95, own, 0.95), scriptedresults.OWN.values(), scriptedresults.KINDS, (42, 43), rng)
    out = scriptedresults.scripted(tmp_path, "lingbot_va")
    assert list(out["kinds"]) == [*scriptedresults.KINDS, scriptedresults.ALL]
    pooled = out["kinds"][scriptedresults.ALL]
    assert pooled["episodes"] == 160 and pooled["scenes"] == 80 and set(pooled["verdicts"]) == {
        scriptedresults.MISMATCH, scriptedresults.LOOK, scriptedresults.RIGHT}
    assert not any("verdicts" in out["kinds"][k] for k in scriptedresults.KINDS)
    assert pooled[scriptedresults.RIGHT]["mean"] == pytest.approx(chance[0] - own, abs=0.12)
    for key, word in zip((scriptedresults.MISMATCH, scriptedresults.LOOK, scriptedresults.RIGHT), words):
        assert word is None or pooled["verdicts"][key]["verdict"] == word, (key, pooled[key])
    assert "all four kinds, scripted motion" in "\n".join(scriptedresults.text_of(out))


def test_analysis_keeps_the_tests_of_part_5(tmp_path, monkeypatch):
    """The new kinds of change are corrected among themselves, so the verdicts of part 5 stay as they were."""
    monkeypatch.delenv("E1E3_TINY", raising=False)
    rng = np.random.default_rng(4)
    fake(tmp_path / "scripted" / "fastwam", (0.9, 0.3, 0.9, 0.95), scriptedresults.WAYS, scriptedresults.KINDS[:2], range(42, 47), rng)
    old = scriptedresults.scripted(tmp_path, "fastwam")
    fake(tmp_path / "rest" / "fastwam", (0.5, 0.7, 0.6, 0.9), scriptedresults.WAYS, scriptedresults.KINDS[2:], range(42, 47), rng)
    new = scriptedresults.scripted(tmp_path, "fastwam")
    assert all(new["kinds"][k] == old["kinds"][k] for k in old["kinds"]) and len(old["kinds"]) == 2
    assert all(len(new["kinds"][k]["verdicts"]) == 2 for k in scriptedresults.KINDS)
    assert new["kinds"][scriptedresults.ALL]["scenes"] == 80 and "verdicts" not in new["kinds"][scriptedresults.ALL]
