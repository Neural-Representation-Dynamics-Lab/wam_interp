"""The full run's episodes on the real simulator and tiny random models. Needs LIBERO-Plus and its assets."""
import numpy as np
import pytest

import tiny
from e1e3 import success
from e1e3.closedloop import SETTINGS, episode
from e1e3.common import protocol
from e1e3.scenes import FORMATS, tasks_of
from e1e3.sim import CAMERAS

ROW = {"name": "t0_s5", "task": 0, "index": 0, "trial": 5, "seed": 42, "side": 1}
TINT = {"tint": (["living_room_table"], 0.4)}


@pytest.fixture(scope="module")
def world():
    proto = protocol()
    return proto, tasks_of(proto)


@pytest.mark.parametrize("model", ["fastwam", "lingbot_va"])
def test_replacing_leaves_no_trace(world, model):
    """Its own video put back at every call gives the normal episode, step by step. So does an episode in which edited
    renders of the plan are made, encoded and shown, but not acted on."""
    proto, tasks = world
    policy, replan, paths = tiny.build(model), SETTINGS[model]["replan"], {}
    for name in ("normal", "putback", "own"):
        scene, seed = success.open_episode(proto, tasks, {}, ROW, model)
        try:
            future = None if name == "normal" else success.PlanFuture(
                look=TINT, offset=np.array([0.0, 0.03]), replan=replan, measure=name == "own", execute=name)
            summary, paths[name] = episode(policy, scene, scene.warm, seed, future=future, limit=3 * replan)
        finally:
            scene.close()
        if name == "own":
            assert summary["future"]["latent_change"] > 0
            assert not np.array_equal(paths[name]["own"], paths[name]["shown"])  # the clips did change the plan
    for name in ("putback", "own"):
        for key in ("commands", "eef", "objects", "turns"):
            assert np.array_equal(paths[name][key], paths["normal"][key]), (name, key)


def test_clips_show_the_plan(world):
    """The unedited clip is what the policy would really see if it followed its plan; the arm offset ends 3 cm to the
    side; the drawn shift of an object touches nothing else."""
    proto, tasks = world
    scene, seed = success.open_episode(proto, tasks, {}, ROW, "fastwam")
    try:
        policy = type("P", (), {"form": "256", "name": "fastwam"})
        rng = np.random.default_rng(0)
        plan = np.concatenate([np.cumsum(rng.normal(0, 0.05, (32, 3)), 0), np.zeros((32, 3)), -np.ones((32, 1))], 1)
        zero = scene.observe(scene.warm, {"x": ({}, 256)})[0]["x"]
        scene.load(scene.warm.after)
        before = scene.save()
        make = lambda look, offset: success.PlanFuture(look=look, offset=offset).clip(
            policy, scene, plan, zero, seed, look, offset)
        clip = make({}, None)
        run = scene.run(scene.warm, plan, {"x": ({}, 256)}, FORMATS["256"][1])
        for camera in CAMERAS:
            assert np.array_equal(clip[camera], run["frames"]["x"][camera])
        # the arm offset: along the plan, ending 3 cm to the side
        scene.load(before)
        moved = success.shifted(scene, plan, np.array([0.0, 0.03]), 16)
        other = scene.run(scene.warm, moved)
        apart = other["eef"] - run["eef"]
        assert np.allclose(apart[-1], [0, 0.03, 0], atol=0.004) and np.linalg.norm(apart[1]) < 0.003
        assert np.abs(apart[:, [0, 2]]).max() < 0.004
        # an object drawn elsewhere
        name = "orange_juice_1"
        scene.load(before)
        plain = scene.images(256)["agentview"]
        ids = scene.geom_ids(256)
        with scene.look(shift=(name, (0.0, 0.03))):
            shown, new_ids = scene.images(256)["agentview"], scene.geom_ids(256)
        assert np.array_equal(scene.images(256)["agentview"], plain)
        geoms = scene.object_geoms(name)
        columns = lambda x: np.nonzero(np.isin(x, geoms))[1].mean()
        assert (plain != shown).any(-1).mean() > 0.005 and abs(columns(new_ids) - columns(ids)) > 3
    finally:
        scene.close()


def test_noise_variant(world):
    """Sensor noise reaches the front camera only, repeats with its seed, and leaves the global random state alone."""
    proto, tasks = world
    key, row = next((k, r) for k, r in proto["full"]["variants"].items() if r["category"] == "Sensor Noise")
    plus = success.variants(proto)
    scene, _ = success.open_episode(proto, tasks, plus, {"variant": int(key), "index": int(key), "trial": 0,
                                                         "seed": 42}, "fastwam")
    try:
        images = scene.images(256)
        state = np.random.get_state()[1].copy()
        a, b = scene.spoil(images, 5), scene.spoil(images, 5)
        assert np.array_equal(a["agentview"], b["agentview"]) and np.array_equal(a["wrist"], images["wrist"])
        assert not np.array_equal(a["agentview"], images["agentview"])
        assert np.array_equal(np.random.get_state()[1], state)
    finally:
        scene.close()


@pytest.mark.parametrize("key", ["689", "NOISE"])
def test_variant_episode_same_as_repository(world, key):
    """A LIBERO-Plus episode (other camera, or blurred front camera) through our loop and through the repository's:
    the same commands and the same path."""
    from wam_interp.evaluations._libero_rollout import run_libero_episode
    from wam_interp.evaluations.LIBERO_PLUS import LiberoPlusEvalConfig
    from wam_interp.evaluations.LIBERO.environment import (create_libero_environment, reset_to_initial_state,
                                                           step_libero)

    proto, tasks = world
    if key == "NOISE":  # a blur without random draws, so that both loops blur alike
        level = lambda name: int(name.rsplit("_noise_", 1)[1])
        key = next(k for k, r in proto["full"]["variants"].items()
                   if r["category"] == "Sensor Noise" and 10 < level(r["name"]) <= 30)
    plus, policy, rules, limit = success.variants(proto), tiny.build("fastwam"), SETTINGS["fastwam"], 24
    row = {"variant": int(key), "index": int(key), "trial": 0, "seed": 42}
    scene, seed = success.open_episode(proto, tasks, plus, row, "fastwam")
    try:
        _, ours = episode(policy, scene, scene.warm, seed, limit=limit)
    finally:
        scene.close()
    task, states = plus[key][0], plus[key][1]()
    seen, commands = [], []

    def step(env, action, **kwargs):
        result = step_libero(env, action, **kwargs)
        seen.append(result.observation.state["eef_position"].copy())
        commands.append(np.array(action, np.float64))
        return result

    env = create_libero_environment(task, 256, success.episode_seed(42, int(key), 0))
    config = LiberoPlusEvalConfig(task_suite_name="libero_10", seed=42, action_horizon=rules["horizon"],
                                  replan_steps=rules["replan"], num_steps_wait=rules["wait"], max_steps=limit,
                                  camera_resolution=256, inference_options=rules["options"])
    try:
        run_libero_episode(model=policy.adapter, env=env, task=task, task_id=int(key), trial_index=0,
                           initial_state_index=0, initial_state=states[0], config=config, seed=seed, max_steps=limit,
                           reset_fn=reset_to_initial_state, step_fn=step, environment="libero")
    finally:
        env.close()
    assert np.array_equal(np.array(commands[rules["wait"]:]), ours["commands"])
    assert np.array_equal(np.array(seen[rules["wait"] - 1:]), ours["eef"])
