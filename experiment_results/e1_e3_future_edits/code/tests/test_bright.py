"""Part 7 on the real simulator and a tiny random Fast-WAM, and its analysis on made-up results. Needs LIBERO-Plus and its assets."""
import numpy as np
import pytest

import tiny
from e1e3 import bright, brightresults, more, morecheck, scripted, stages, views
from e1e3.closedloop import episode
from e1e3.common import protocol, write_json
from e1e3.scenes import tasks_of
from e1e3.success import variants

KEY = "2278"  # half as bright as the normal scene


@pytest.fixture(scope="module")
def world():
    proto = protocol()
    return proto, tasks_of(proto), variants(proto)


@pytest.fixture(scope="module")
def policy():
    return tiny.build("fastwam")


def row_of(proto):
    row = proto["full"]["variants"][KEY]
    return {"name": f"v{KEY}_42", "variant": int(KEY), "index": int(KEY), "trial": 0, "seed": 42, "task": row["task"], "category": row["category"]}


def test_lit():
    dark, normal = {"a": np.full((4, 4, 3), 60, np.uint8)}, {"a": np.full((4, 4, 3), 120, np.uint8)}
    step = bright.step_of(dark, normal)
    assert step == {"a": 0.5} and bright.lit(dark, step, 0) is dark
    assert bright.lit(dark, step, 1)["a"].max() == 120 and bright.lit(dark, step, -1)["a"].max() == 30
    assert bright.lit(normal, step, 1)["a"].max() == 240 and bright.lit({"a": normal["a"] + 100}, step, 1)["a"].min() == 255
    assert bright.step_of(normal, dark) == {"a": 1.0} and bright.step_of({"a": dark["a"] // 60}, normal) == {"a": bright.MOST}


def test_what_the_policy_gets(world, policy):
    """The policy is given exactly the pictures the table says, for the video and the live view, at both calls."""
    proto, tasks, plus = world
    kept = {}
    for condition, (look, video, live) in bright.CONDITIONS.items():
        scene, seed = views.open_pair(proto, tasks, plus, row_of(proto), "fastwam")
        future, calls = bright.Brightness(look, video, live), []
        encode, observe = policy.encode, policy.observe
        try:
            policy.encode = lambda clip: calls.append(("video", clip)) or encode(clip)
            policy.observe = lambda cameras, *a: calls.append(("live", cameras)) or observe(cameras, *a)
            summary, arrays = episode(policy, scene, scene.warm, seed, look=look, future=future, limit=20)
        finally:
            del policy.encode, policy.observe
            scene.close()
        assert summary["calls"] == 2 and [k for k, _ in calls] == ["live", "video", "video", "live", "live", "video", "live"]
        kept[condition] = [x for _, x in calls], arrays, future.step
    dark, normal, step = kept["matched"][0], kept["normal"][0], kept["matched"][2]
    assert 0.4 < step["agentview"] < 0.6
    for condition, (look, video, live) in bright.CONDITIONS.items():
        got, arrays, mine = kept[condition]
        base = normal if look else dark
        assert mine == step
        for c in ("agentview", "wrist"):
            assert np.array_equal(got[0][c], normal[0][c])  # the plan always comes from the normal look
            want = lambda x, by: x if by == 0 else np.clip(np.rint(x * step[c] ** -by), 0, 255).astype(np.uint8)
            assert np.array_equal(got[1][c], want(base[1][c], video)) and np.array_equal(got[2][c], base[1][c])
            assert np.array_equal(got[3][c], want(base[3][c], live))
            assert np.array_equal(got[1][c][0], want(base[3][c], video))  # the clip starts with the present
        assert np.array_equal(arrays["own"][0], kept["matched"][1]["own"][0])
    ends = [kept[c][1]["commands"] for c in kept]
    assert all(not np.array_equal(a, b) for i, a in enumerate(ends) for b in ends[:i])


def test_check(world, policy, tmp_path, monkeypatch):
    proto, tasks, plus = world
    for module in (bright, scripted, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    write_json(tmp_path / "scenes" / "views" / f"v{KEY}.json", {"variant": int(KEY)})
    monkeypatch.setattr(morecheck, "usable", lambda *_: [row_of(proto)])
    checks = morecheck.check_bright(policy, proto, tasks)
    assert len(checks) == 1 + 8 + 1 + 2 + 2 and all(checks.values()), checks


def test_lists_and_plan(tmp_path, monkeypatch):
    for module in (more, stages, bright, views, morecheck):
        monkeypatch.setattr(module, "WORK", tmp_path)
    monkeypatch.setenv("STAGES", "bright")
    monkeypatch.setenv("MODELS", "fastwam")
    monkeypatch.delenv("E1E3_TINY", raising=False)
    proto = protocol()
    units = bright.episodes_of(proto, "fastwam")
    assert len(units) == len({n for n, _, _ in units}) == 20 * 5 * 8 and [c for _, c, _ in units[:8]] == list(bright.CONDITIONS)
    assert {r["seed"] for _, _, r in units[:160]} == {42} and bright.episodes_of(proto, "openwam") == []
    assert {n.split("/")[1] for n, _, _ in units} <= {n.split("/")[1] for n, _, _ in scripted.episodes_of(proto, "fastwam")}
    assert [j.name for j in more.jobs([str(i) for i in range(8)])] == ["scenes-views", "check-bright-fastwam"] + [
        f"bright-fastwam#{i}" for i in range(1, 9)]
    assert [r[:4] for r in more.progress(proto)] == [("bright", "fastwam", 800, 0)]


@pytest.mark.parametrize("chance, words", [
    ((0.92, 0.3, 0.92, 0.92, 0.92, 0.95, 0.95, 0.95), ("costs success", "costs less than 10 points", "costs less than 10 points", "costs less than 10 points")),
    ((0.92, 0.3, 0.4, 0.4, 0.92, 0.95, 0.3, 0.95), ("costs success",) * 4)])
def test_analysis(tmp_path, monkeypatch, chance, words):
    monkeypatch.delenv("E1E3_TINY", raising=False)
    rng = np.random.default_rng(3)
    for key, v in protocol()["full"]["variants"].items():
        if v["category"] == "Light Conditions":
            for seed in range(42, 47):
                luck = rng.random()
                for name, p in zip(bright.CONDITIONS, chance):
                    write_json(tmp_path / "bright" / "fastwam" / name / f"v{key}_{seed}.json", {"success": bool(luck < p), "future": {"latent_change": 0.3},
                               "episode": {"variant": int(key), "task": v["task"], "category": v["category"]}})
    next((tmp_path / "bright" / "fastwam" / "normal").glob("*.json")).unlink()
    out = brightresults.bright(tmp_path, "fastwam")
    assert out["episodes"] == 99 and out["scenes"] == 20
    assert tuple(v["verdict"] for v in out["verdicts"].values()) == words, out["tests"]
    assert "costs success" in "\n".join(brightresults.text_of(out)) and brightresults.bright(tmp_path, "openwam") is None
