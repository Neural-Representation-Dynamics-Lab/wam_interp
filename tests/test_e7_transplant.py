"""E7 scripted-future transplant: the recipients' calls and the policy's window, on tiny models without a simulator."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
for package in ("mujoco", "diffusers", "robosuite", "libero"):
    pytest.importorskip(package)
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts")]

import e7_scripted_transplant as transplant  # noqa: E402
from test_lingbot_repeat import tiny_runtime  # noqa: E402
from test_longwam import build_tiny_longwam, libero_data_config, libero_stats  # noqa: E402
from wam_interp.models.lingbot_va.libero_plus_adapter import LingBotVALiberoPlusAdapter  # noqa: E402
from wam_interp.models.longwam.libero_plus_adapter import LongWAMLiberoPlusAdapter  # noqa: E402
from wam_interp.types import EnvironmentObservation, InferenceRequest  # noqa: E402

SIZE = 32


def images(step, count=1):
    """Agentview and wrist images of consecutive steps."""
    rng = np.random.default_rng(step)
    return [tuple(rng.integers(0, 256, (2, SIZE, SIZE, 3), dtype=np.uint8)) for _ in range(count)]


def observation(step):
    (agentview, wrist), = images(step)
    return EnvironmentObservation(
        cameras={"agentview": agentview, "wrist": wrist},
        state={"eef_position": np.zeros(3), "eef_quaternion": np.array([0.0, 0.0, 0.0, 1.0]),
               "gripper_position": np.zeros(2)}, instruction="task", metadata={})


def longwam_spec():
    model = build_tiny_longwam()
    adapter = LongWAMLiberoPlusAdapter(model, data_config=libero_data_config((224, 224)), dataset_stats=libero_stats())
    return SimpleNamespace(adapter=adapter, executed=lambda actions: actions[:10].float()), 32, "idm"


def lingbot_spec():
    adapter = LingBotVALiberoPlusAdapter(tiny_runtime())
    return SimpleNamespace(adapter=adapter, executed=lambda actions: actions.float()), 8, "video"


SPECS = {"longwam": longwam_spec, "lingbot_va": lingbot_spec}


class Episode:
    """One model in an episode of random images, up to a call after the given number of chunks."""

    def __init__(self, name, chunks):
        torch.manual_seed(0)
        self.name = name
        self.spec, self.horizon, self.condition = SPECS[name]()
        self.adapter, self.step = self.spec.adapter, 0
        self.recipient = transplant.RECIPIENTS[name](self.adapter)
        self.adapter.begin_episode(observation(0))
        for _ in range(chunks):
            self.execute(self.adapter.predict_action(self.request()))

    def request(self):
        prepared = self.adapter.prepare_observation(observation(self.step))
        return InferenceRequest(prepared, condition=self.condition, action_horizon=self.horizon,
                                num_inference_steps=2, seed=self.step)

    def execute(self, result):
        commands = self.adapter.postprocess_actions(result.actions, environment="libero_plus")
        for action in commands[:10]:
            self.step += 1
            self.adapter.observe_step(observation(self.step), action)

    def donor(self, seed):
        return self.recipient.donor(self.request(), observation(self.step).cameras,
                                    images(seed, len(self.recipient.frame_steps())))


@pytest.mark.parametrize("name", list(SPECS))
@pytest.mark.parametrize("chunks", [0, 1, 3])
def test_a_donor_replaces_the_future_of_its_call_only(name, chunks):
    episode, plain = Episode(name, chunks), Episode(name, chunks)
    recipient, request = episode.recipient, episode.request()
    recipient.observed()
    normal, generated = recipient.predict(request)
    donor = episode.donor(500)
    assert recipient.latents(donor).shape == generated.shape
    moved, again = recipient.predict(request, donor)
    assert torch.equal(again, generated)
    assert not torch.equal(moved.actions, normal.actions)
    repeated, _ = recipient.predict(request, episode.donor(500))
    assert torch.equal(repeated.actions, moved.actions)
    back, _ = recipient.predict(request)
    assert torch.equal(back.actions, normal.actions)
    # The calls above leave nothing behind: what follows is what follows a single call.
    expected = plain.adapter.predict_action(plain.request())
    assert torch.equal(normal.actions, expected.actions)
    episode.execute(normal)
    plain.execute(expected)
    assert torch.equal(recipient.predict(episode.request())[0].actions,
                       plain.adapter.predict_action(plain.request()).actions)


@pytest.mark.parametrize("chunks,steps", [(0, 4), (1, 8)])
def test_lingbot_first_chunk_is_one_frame_group_shorter(chunks, steps):
    episode = Episode("lingbot_va", chunks)
    observed = episode.recipient.observed()
    assert observed is None if chunks == 0 else observed.shape[2] == 2  # the first latent frame and the chunk's one
    generated = episode.recipient.predict(episode.request())[1]
    assert list(episode.recipient.frame_steps()) == list(range(1, steps + 1))
    if chunks == 0:
        donor = episode.recipient.latents(episode.donor(500))
        assert torch.equal(donor[:, :, :1], generated[:, :, :1])


def test_longwam_video_is_the_generated_future_without_its_noise():
    episode = Episode("longwam", 1)
    request, recipient = episode.request(), episode.recipient
    _, generated = recipient.predict(request)
    noise = transplant.longwam.start_noise(generated, request.seed)
    rebuilt = transplant.longwam.noised(recipient.model, recipient.video(request, generated), noise)
    torch.testing.assert_close(rebuilt, generated, rtol=0, atol=1e-5)


class Script:
    """Stands in for PickPlace: places the object at the live episode's call in placed_at."""

    built = []

    def __init__(self, env, goal, rim_grasp="beside"):
        self.env, self.obj = env, goal[1]
        self.built.append(rim_grasp)

    def placed(self):
        return bool(getattr(self.env, "placed", False))

    def distance(self):
        return 0.5

    def carried(self, name):
        return False

    def action(self):
        return np.zeros(7)


class Scene:
    def __init__(self):
        self.env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(forward=lambda: None)))

    def drive(self, command, steps, keep):
        assert max(keep) == steps and len(command(0, np.zeros(3))) == 7
        return np.arange(len(keep))

    def render(self, states, noise_seed):
        return images(500 + noise_seed, len(states))

    def close(self):
        pass


def play(monkeypatch, tmp_path, name, future, after=None, calls=3, begin_at=None, placed_at=None):
    """The executed actions and records of an episode's calls under the policy."""
    monkeypatch.setattr(transplant, "PickPlace", Script)
    Script.built = []
    torch.manual_seed(0)
    spec, horizon, condition = SPECS[name]()
    policy = transplant.TransplantPolicy(spec, transplant.RECIPIENTS[name](spec.adapter), directory=tmp_path / "futures",
                                         future=future, base_seed=1, suite=None, resolution=SIZE)
    live = SimpleNamespace(env=SimpleNamespace(_eval_predicate=lambda goal: live.begun), begun=False)
    policy.episode = SimpleNamespace(live=live, scene=Scene(), goal=("in", "soup_1", "basket"), placed=False,
                                     after=after, started=after is None, calls=0, name="seed1_7_0", futures=[])
    policy.begin_episode(observation(0))
    step, actions, records = 0, [], []
    for call in range(calls):
        live.begun, live.placed = begin_at is not None and call >= begin_at, call == placed_at
        prepared = policy.prepare_observation(observation(step))
        result = policy.predict_action(InferenceRequest(prepared, condition=condition, action_horizon=horizon,
                                                        num_inference_steps=2, seed=step))
        actions.append(result.actions)
        records.append(result.metadata["scripted"])
        for action in policy.postprocess_actions(result.actions, environment="libero_plus")[:10]:
            step += 1
            policy.observe_step(observation(step), action)
    policy.finish()
    return actions, records


@pytest.mark.parametrize("name", list(SPECS))
def test_native_runs_the_normal_episode_and_saves_its_futures(monkeypatch, tmp_path, name):
    episode = Episode(name, 0)
    actions, records = play(monkeypatch, tmp_path, name, "native")
    for ours in actions:
        expected = episode.adapter.predict_action(episode.request())
        assert torch.equal(ours, expected.actions)
        episode.execute(expected)
    assert all(not record["replaced"] and "shown" in record for record in records)
    saved = torch.load(tmp_path / "futures/seed1_7_0.pt")
    assert len(saved) == 3 and all(torch.isfinite(call["video"]).all() for call in saved)
    assert (saved[0]["observed"] is None) == (name == "lingbot_va")


@pytest.mark.parametrize("name", list(SPECS))
def test_the_script_is_shown_from_the_first_step_until_the_object_is_placed(monkeypatch, tmp_path, name):
    native, _ = play(monkeypatch, tmp_path / "native", name, "native", calls=2)
    actions, records = play(monkeypatch, tmp_path, name, "correct", after=("turnon", "stove"), calls=5, begin_at=1,
                            placed_at=3)
    assert records[0] == {"replaced": False, "waiting": True} and torch.equal(actions[0], native[0])
    assert all(record["replaced"] and record["action_abs_diff"] > 0 for record in records[1:3])
    assert not torch.equal(actions[1], native[1])
    assert records[3] == records[4] == {"replaced": False}  # also once the object has moved again
    assert not (tmp_path / "futures").exists()


def test_opposite_changes_only_the_rim_grasp(monkeypatch, tmp_path):
    for future, grasp in (("correct", "beside"), ("opposite", "opposite")):
        play(monkeypatch, tmp_path, "lingbot_va", future, calls=1)
        assert set(Script.built) == {grasp}
