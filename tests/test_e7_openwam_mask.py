"""E7 masks and injection on a tiny random OpenWAM, through the E7 script, without a GPU or simulator."""

import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
for package in ("mujoco", "robosuite", "libero"):
    pytest.importorskip(package)
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts")]

import e7_future_mask as e7_mask  # noqa: E402
from test_openwam import _libero_observation, tiny_libero, tiny_vae  # noqa: E402, F401
from wam_interp.evaluations._libero_rollout import _episode_seed, _request_for_call  # noqa: E402
from wam_interp.models.openwam import loader  # noqa: E402
from wam_interp.types import InferenceRequest  # noqa: E402

CONFIG = SimpleNamespace(action_horizon=32, inference_options={"condition": "joint"})


@pytest.fixture
def spec(tiny_libero, monkeypatch):  # noqa: F811
    root, _ = tiny_libero
    monkeypatch.setattr(loader, "load_openwam", partial(loader.load_openwam, device="cpu"))
    return e7_mask.OpenWAM(root)


def request(spec, scene=0, seed=0, call=0, **options):
    prepared = spec.adapter.prepare_observation(_libero_observation(np.random.default_rng(scene)))
    made = _request_for_call(CONFIG, spec.adapter, prepared, seed, call)
    return InferenceRequest(**{**vars(made), **options})


def actions(spec, mask, **kwargs):
    spec.ablation.condition = mask
    try:
        return spec.adapter.predict_action(request(spec, **kwargs)).actions
    finally:
        spec.ablation.condition = "normal"


@pytest.fixture
def other_future(spec, monkeypatch):
    """Switches the noise the generated frames start from, leaving the observed frame and the action noise."""
    backbone = spec.adapter.architecture.video_backbone
    prepare, state = backbone.preprocess_input_for_inference, SimpleNamespace(on=False)

    def preprocess(**kwargs):
        inputs = prepare(**kwargs)
        if state.on:
            inputs["latents"] = inputs["latents"].clone()
            inputs["latents"][:, :, 1:] = inputs["latents"][:, :, 1:].flip(-1)
        return inputs

    monkeypatch.setattr(backbone, "preprocess_input_for_inference", preprocess)
    return state


def test_normal_is_the_unhooked_model_and_masks_change_the_action(spec):
    normal = actions(spec, "normal")
    hook, spec.adapter.attention_mask_hook = spec.adapter.attention_mask_hook, None
    np.testing.assert_array_equal(normal, spec.adapter.predict_action(request(spec)).actions)
    spec.adapter.attention_mask_hook = hook
    masked = [actions(spec, name) for name in ("future_mask", "future_mask_50", "current_mask", "current_mask_50")]
    for index, first in enumerate([normal, *masked]):
        assert all(not np.array_equal(first, second) for second in masked[index:])


def test_future_mask_is_upstreams_mode_where_the_action_sees_only_the_first_frame(spec):
    np.testing.assert_array_equal(actions(spec, "future_mask"), actions(spec, "normal", condition="video_sees_action"))


def test_no_generated_frame_reaches_the_action_under_the_full_future_mask(spec, other_future):
    before = {name: actions(spec, name) for name in ("normal", "future_mask", "future_mask_50", "current_mask")}
    other_future.on = True
    for name, chunk in before.items():
        assert np.array_equal(chunk, actions(spec, name)) == (name == "future_mask"), name


def test_no_observed_frame_reaches_the_action_under_the_full_current_mask(spec):
    """Where the action cannot see the generated frames either, it no longer depends on the image."""
    first, other = (request(spec, scene=scene, condition="isolated") for scene in (0, 1))
    second = replace(first, observation=replace(first.observation, image=other.observation.image))
    chunks = {}
    for name in ("normal", "current_mask"):
        spec.ablation.condition = name
        chunks[name] = [spec.adapter.predict_action(r).actions for r in (first, second)]
    assert not np.array_equal(*chunks["normal"])
    np.testing.assert_array_equal(*chunks["current_mask"])


def test_every_call_gets_its_episodes_seed(spec):
    seeds = [request(spec, seed=_episode_seed(base, 3, 1), call=call).seed for base in (42, 43) for call in (0, 1)]
    assert seeds == [42 + 3 * 1_000_003 + 1, 42 + 3 * 1_000_003 + 2, 43 + 3 * 1_000_003 + 1, 43 + 3 * 1_000_003 + 2]
    assert spec.adapter.predict_action(request(spec, seed=9)).metadata["seed"] == 9
    assert not np.array_equal(actions(spec, "normal", seed=42), actions(spec, "normal", seed=43))


@pytest.mark.parametrize("mask", ["future_mask_71", "current_mask_71"])
def test_recorded_change_is_the_masks_and_injecting_it_gives_the_masked_steps(spec, tmp_path, mask):
    made = request(spec)
    normal, masked = actions(spec, "normal"), actions(spec, mask)
    result = e7_mask.ChangeRecorder(spec, mask).predict_action(made)
    np.testing.assert_array_equal(result.actions, normal)
    assert spec.ablation.condition == "normal"
    change = result.metadata["future_mask_change"]
    assert np.shape(change) == (10, 10)
    unused = np.setdiff1d(np.arange(80), spec.channels)
    assert len(unused) == 70 and not normal[:, unused].any() and not masked[:, unused].any()

    report = {"config": {"seed": 42}, "trials": [{"task_id": 0, "trial_index": 0, "inference_metadata": [
        json.loads(json.dumps(result.metadata))]}]}
    (tmp_path / "bank.json").write_text(json.dumps(report))
    policy = e7_mask.ChangeInjection(spec, e7_mask.load_bank([tmp_path / "bank.json"]))
    policy.begin_episode(None)
    injected = policy.predict_action(made)
    np.testing.assert_allclose(injected.actions[:10], masked[:10], atol=1e-6)
    np.testing.assert_array_equal(injected.actions[10:], normal[10:])
    assert injected.metadata["injected_change"] == {"bank_index": 0, "shape": [10, 10]}
    commands = policy.postprocess_actions(injected.actions, environment="libero_plus")
    assert commands.shape == (32, 7) and np.isfinite(commands).all()


@pytest.mark.parametrize("model, condition", [("openwam", "past_mask_71"), ("longwam", "current_mask"),
                                              ("lingbot_va", "current_mask_50"), ("openwam", "future_mask_0")])
def test_the_script_refuses_a_mask_the_model_does_not_have(monkeypatch, capsys, model, condition):
    monkeypatch.setattr(sys, "argv", ["e7_future_mask.py", "run", "--model", model, "--arm", "id", "--condition",
                                      condition, "--checkpoint", "none", "--output-dir", "none"])
    with pytest.raises(SystemExit):
        e7_mask.main()
    assert f"{model} has no {condition!r} condition" in capsys.readouterr().err
