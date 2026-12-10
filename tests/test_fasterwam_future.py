"""CPU checks for the stage-3 imagined-future tools (FutureRunner, retiming, regions, closed-loop adapters).

End-to-end checks run real FasterWAM/SparseMoT code with tiny random weights.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from wam_interp.experiments.fasterwam_future import (
    RETIME, FutureRunner, VideoSource, prefill_with_output, probe_action_attention)
from wam_interp.experiments.fasterwam_kv import (
    ClosedLoopKVAdapter, FutureControlAdapter, SwitchingAdapter, build_tiny_fasterwam)
from wam_interp.experiments.photometric import SEVERITIES, perturb_image
from wam_interp.models.fasterwam.adapter import FasterWAMAdapter
from wam_interp.models.fasterwam.kv_cache import (
    KVIntervention, average_caches, caches_equal, interpolate_cache, knockout_masks, region_token_mask,
    scale_cache, valid_region)
from wam_interp.types import InferenceRequest, PreparedObservation

ROOT = Path(__file__).resolve().parents[1]
COND = (0, 2, 4)
H, T, STEPS = 4, 9, 3


@pytest.fixture(scope="module")
def tiny():
    return build_tiny_fasterwam(seed=5, condition_layers=COND, num_layers=5)


@pytest.fixture(scope="module")
def runner(tiny):
    return FutureRunner(tiny, action_horizon=H, num_video_frames=T, num_inference_steps=STEPS)


def obs(seed=0, prompt="pick cup"):
    g = torch.Generator().manual_seed(seed)
    # 32x64: two 32x32 cameras side by side -> a 2x4 token grid per latent frame
    return PreparedObservation(torch.rand(3, 32, 64, generator=g) * 2 - 1, (torch.randn(8, generator=g) * 0.3)[None],
                               prompt)


def native(model, prepared, seed):
    req = InferenceRequest(prepared, condition="one_pass_future_cache", action_horizon=H, num_video_frames=T,
                           num_inference_steps=STEPS, seed=seed)
    return FasterWAMAdapter(model).predict_action(req).actions


# ---------------------------------------------------------------- FutureRunner


def test_runner_defaults_are_bit_identical_to_native(tiny, runner):
    o = obs()
    for seed in (0, 7):
        ref = native(tiny, o, seed)
        assert torch.equal(runner.run(o, seed=seed).actions, ref)
        assert torch.equal(runner.run(o, seed=seed, want_x0=True, probe_attention=True).actions, ref)
        assert torch.equal(runner.native(o, seed=seed), ref)
        for source in (VideoSource(seed=seed), VideoSource(denoise_steps=0), VideoSource(average_seeds=(seed,)),
                       VideoSource(future_x0=torch.randn(1, 4, 2, 4, 8), sigma=1.0)):
            assert torch.equal(runner.run(o, seed=seed, source=source).actions, ref), source


def test_video_seed_is_separate_from_action_seed(runner):
    o = obs()
    base = runner.run(o, seed=1)
    other_video = runner.run(o, seed=1, source=VideoSource(seed=2))
    assert not torch.equal(base.actions, other_video.actions)
    # same cache, so a different video seed only acts through the cache
    replay = runner.run(o, seed=1, cache_override=other_video.cache)
    assert torch.equal(replay.actions, other_video.actions)
    assert not caches_equal(base.cache, other_video.cache)


def test_prefill_with_output_returns_the_native_cache(tiny, runner):
    o = obs()
    plain = runner.video(o, action_seed=3)["cache"]
    with_x0 = runner.video(o, action_seed=3, want_x0=True)
    assert caches_equal(plain, with_x0["cache"])
    x0 = with_x0["x0"]
    assert x0.shape == (1, 4, 3, 4, 8)
    first = runner.first_frame_latents(o).float()
    assert torch.equal(x0[:, :, :1], first)
    assert prefill_with_output is not None


def test_denoising_and_injection_change_the_cache(runner):
    o = obs()
    base = runner.run(o, seed=0)
    for source in (VideoSource(denoise_steps=1), VideoSource(denoise_steps=2),
                   VideoSource(future_x0=torch.zeros(1, 4, 2, 4, 8), sigma=0.5)):
        assert not caches_equal(base.cache, runner.run(o, seed=0, source=source).cache)
    with pytest.raises(ValueError):
        runner.run(o, seed=0, source=VideoSource(denoise_steps=STEPS))
    with pytest.raises(ValueError):
        runner.run(o, seed=0, source=VideoSource(future_x0=torch.zeros(1, 4, 1, 4, 8), sigma=0.5))


def test_average_caches_mean(runner):
    o = obs()
    a, b = runner.run(o, seed=0).cache, runner.run(o, seed=0, source=VideoSource(seed=9)).cache
    avg = average_caches([a, b])
    layer = COND[1]
    assert torch.allclose(avg[layer]["k"], (a[layer]["k"] + b[layer]["k"]) / 2)
    assert caches_equal(average_caches([a, a]), a)
    via_source = runner.run(o, seed=0, source=VideoSource(average_seeds=(0, 9))).cache
    assert caches_equal(via_source, avg)


def test_step_transform_applies_only_at_chosen_steps(runner):
    o = obs()
    base = runner.run(o, seed=0)
    donor = runner.run(o, seed=0, source=VideoSource(seed=4)).cache
    every = runner.run(o, seed=0, step_transform=lambda i, used: donor)
    assert torch.equal(every.actions, runner.run(o, seed=0, cache_override=donor).actions)
    none = runner.run(o, seed=0, step_transform=lambda i, used: used)
    assert torch.equal(none.actions, base.actions)
    some = runner.run(o, seed=0, step_transform=lambda i, used: donor if i == 0 else used)
    assert not torch.equal(some.actions, base.actions) and not torch.equal(some.actions, every.actions)


def test_attention_probe_is_a_distribution_and_respects_knockout(runner):
    o = obs()
    out = runner.run(o, seed=0, probe_attention=True)
    assert set(out.attention) == set(COND)
    for probs in out.attention.values():
        assert probs.shape == (2, out.video_seq_len + H)
        assert np.allclose(probs.sum(-1), 1.0, atol=1e-5)
    tokens = region_token_mask("future", out.video_seq_len, out.tokens_per_frame)
    ko = runner.run(o, seed=0, probe_attention=True, mask_transform=lambda m, v: knockout_masks(
        m, video_seq_len=v, tokens=tokens, layers=COND))
    for probs in ko.attention.values():
        assert np.all(probs[:, :out.video_seq_len][:, tokens] == 0)


def test_probe_cleans_up_after_errors(tiny):
    sink = {}
    with pytest.raises(RuntimeError):
        with probe_action_attention(tiny.mot, COND, sink):
            raise RuntimeError("boom")
    assert "_mixed_attention_with_num_heads" not in vars(tiny.mot)


def test_generate_encode_decode_shapes(runner):
    o = obs()
    latents = runner.generate_video(o, seed=0)
    frames = runner.decode(latents)
    assert latents.shape == (1, 4, 3, 4, 8) and frames.shape == (T, 32, 64, 3) and frames.dtype == np.uint8
    assert runner.encode_frames(frames).shape == latents.shape


# ---------------------------------------------------------------- retime / regions / scaling


def test_retime_identity_and_controls(runner):
    o = obs()
    base = runner.run(o, seed=0)
    tpf = base.tokens_per_frame
    same = runner.retime(base.cache, RETIME["rerope_identity"], tokens_per_frame=tpf)
    for layer in COND:
        assert torch.equal(same[layer]["v"], base.cache[layer]["v"])
        assert torch.allclose(same[layer]["k"], base.cache[layer]["k"], atol=1e-6)
    permuted = runner.run(o, seed=0, cache_override=runner.retime(base.cache, RETIME["slot_permute"], tokens_per_frame=tpf))
    assert torch.allclose(permuted.actions, base.actions, atol=1e-5)
    # Relabelling the two future frames' times equals moving their content across slots with re-rotation:
    # the action queries see the same set of (K, V) pairs.
    relabel = runner.run(o, seed=0, cache_override=runner.retime(base.cache, RETIME["swap12"], tokens_per_frame=tpf))
    moved = runner.run(o, seed=0, cache_override=runner.retime(base.cache, {1: (2, 1), 2: (1, 2)}, tokens_per_frame=tpf))
    assert torch.allclose(relabel.actions, moved.actions, atol=1e-5)
    assert not torch.allclose(relabel.actions, base.actions, atol=1e-5)


def test_swap12_changes_only_future_temporal_channels_of_k(runner):
    o = obs()
    base = runner.run(o, seed=0)
    tpf = base.tokens_per_frame
    out = runner.retime(base.cache, RETIME["swap12"], tokens_per_frame=tpf, layers=(COND[-1],))
    temporal = int(runner.model.video_expert.freqs[0].shape[1])
    layer = COND[-1]
    k0, k1 = base.cache[layer]["k"], out[layer]["k"]
    assert torch.equal(out[layer]["v"], base.cache[layer]["v"])
    assert torch.equal(k1[:, :tpf], k0[:, :tpf])            # current frame untouched
    per_head = k0.shape[-1] // 2
    k0h, k1h = k0.reshape(1, -1, 2, per_head), k1.reshape(1, -1, 2, per_head)
    assert torch.equal(k1h[..., 2 * temporal:], k0h[..., 2 * temporal:])   # spatial RoPE channels untouched
    assert not torch.equal(k1h[:, tpf:, :, :2 * temporal], k0h[:, tpf:, :, :2 * temporal])
    assert out[COND[0]] is base.cache[COND[0]]


def test_spatial_qualifiers_partition_tokens():
    seq, tpf, width = 24, 8, 4
    agent = region_token_mask("future@agent", seq, tpf, grid_w=width)
    wrist = region_token_mask("future@wrist", seq, tpf, grid_w=width)
    future = region_token_mask("future", seq, tpf)
    assert not np.any(agent & wrist) and np.array_equal(agent | wrist, future)
    assert np.array_equal(region_token_mask("all@agent", seq, tpf) & ~future, region_token_mask("first_frame@agent", seq, tpf))
    pos = region_token_mask("future@pos3", seq, tpf)
    assert pos.sum() == 2 and np.flatnonzero(pos).tolist() == [11, 19]
    assert valid_region("frame2@wrist") and not valid_region("future@left") and not valid_region("past")


def test_head_and_region_restricted_swap(runner):
    o = obs()
    a, b = runner.run(o, seed=0).cache, runner.run(o, seed=0, source=VideoSource(seed=3)).cache
    tpf = 8
    out = interpolate_cache(a, b, KVIntervention(COND, "kv", 1.0, "future@wrist", heads=(1,)), first_frame_tokens=tpf,
                            num_heads=2)
    mask = torch.as_tensor(region_token_mask("future@wrist", 24, tpf))
    layer = COND[0]
    for key in ("k", "v"):
        new, old, don = out[layer][key], a[layer][key], b[layer][key]
        half = new.shape[-1] // 2
        assert torch.equal(new[:, :, :half], old[:, :, :half])            # head 0 untouched
        assert torch.equal(new[:, ~mask, half:], old[:, ~mask, half:])    # outside region untouched
        assert torch.equal(new[:, mask, half:], don[:, mask, half:])      # head 1 in region = donor


def test_scale_cache(runner):
    o = obs()
    a = runner.run(o, seed=0).cache
    assert caches_equal(scale_cache(a, COND, "future", first_frame_tokens=8), a)
    out = scale_cache(a, COND, "future", k_scale=0.0, first_frame_tokens=8)
    layer = COND[1]
    assert torch.equal(out[layer]["v"], a[layer]["v"]) and torch.equal(out[layer]["k"][:, :8], a[layer]["k"][:, :8])
    assert torch.count_nonzero(out[layer]["k"][:, 8:]) == 0


def test_knockout_bool_mask_equals_slice():
    masks = [torch.ones(28, 28, dtype=torch.bool) for _ in range(5)]
    tokens = np.zeros(24, dtype=bool)
    tokens[8:] = True
    a = knockout_masks(masks, video_seq_len=24, tokens=slice(8, 24), layers=COND)
    b = knockout_masks(masks, video_seq_len=24, tokens=tokens, layers=COND)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


# ---------------------------------------------------------------- closed-loop adapters


class Base:
    """Minimal LIBERO-style adapter around the tiny model (raw observation = PreparedObservation)."""

    name = "tiny"

    def __init__(self, model):
        self.model, self.inner = model, FasterWAMAdapter(model)

    def inference_defaults(self):
        return {"num_video_frames": T}

    def prepare_observation(self, observation):
        return observation

    def predict_action(self, request, recorder=None):
        return self.inner.predict_action(request, recorder)

    def postprocess_actions(self, actions, *, environment):
        return np.asarray(actions)


def request(o, seed=0):
    return InferenceRequest(o, condition="one_pass_future_cache", action_horizon=H, num_video_frames=T,
                            num_inference_steps=STEPS, seed=seed)


def test_future_control_adapter_defaults_and_staleness(tiny, runner):
    base = Base(tiny)
    a, b = obs(0), obs(1)
    plain = FutureControlAdapter(base, runner)
    assert torch.equal(plain.predict_action(request(a)).actions, native(tiny, a, 0))
    stale = FutureControlAdapter(base, runner, stale_every=2)
    stale.begin_episode(None)
    first = stale.predict_action(request(a, 0))
    second = stale.predict_action(request(b, 1))          # reuses a's cache
    expected = runner.run(b, seed=1, cache_override=runner.run(a, seed=0).cache).actions
    assert torch.equal(second.actions, expected) and not second.metadata["future_control"]["fresh_cache"]
    third = stale.predict_action(request(b, 2))
    assert torch.equal(third.actions, native(tiny, b, 2)) and first.metadata["future_control"]["fresh_cache"]
    avg = FutureControlAdapter(base, runner, average_n=2)
    expected = runner.run(a, seed=0, source=VideoSource(average_seeds=(0, 1000))).actions
    assert torch.equal(avg.predict_action(request(a)).actions, expected)


def test_future_control_adapter_eyes(tiny, runner):
    from dataclasses import replace

    from wam_interp.experiments.fasterwam_future import rgb_to_image

    base, a, b, c = Base(tiny), obs(0), obs(1), obs(2)
    with pytest.raises(ValueError):
        FutureControlAdapter(base, runner, eyes="dream")                       # needs eyes_frame
    with pytest.raises(ValueError):
        FutureControlAdapter(base, runner, eyes="frozen", stale_every=2)
    frozen = FutureControlAdapter(base, runner, eyes="frozen")
    frozen.begin_episode(None)
    first = frozen.predict_action(request(frozen.prepare_observation(a), 0))
    assert torch.equal(first.actions, native(tiny, a, 0)) and first.metadata["eye_gap"] is None
    second = frozen.predict_action(request(frozen.prepare_observation(b), 1))
    assert torch.equal(second.actions, native(tiny, replace(b, image=a.image), 1))
    assert second.metadata["eye_gap"]["all"] == pytest.approx(float((a.image - b.image).abs().mean()) * 127.5, rel=1e-5)
    delayed = FutureControlAdapter(base, runner, eyes="delayed")
    delayed.begin_episode(None)
    delayed.predict_action(request(delayed.prepare_observation(a), 0))
    second = delayed.predict_action(request(delayed.prepare_observation(b), 1))
    assert torch.equal(second.actions, native(tiny, replace(b, image=a.image), 1))
    third = delayed.predict_action(request(delayed.prepare_observation(c), 2))
    assert torch.equal(third.actions, native(tiny, replace(c, image=b.image), 2))   # one replan old, not the first image
    assert third.metadata["eye_gap"]["all"] == pytest.approx(float((b.image - c.image).abs().mean()) * 127.5, rel=1e-5)
    dream = FutureControlAdapter(base, runner, eyes="dream", eyes_frame=2)
    dream.begin_episode(None)
    dream.predict_action(request(dream.prepare_observation(a), 0))
    seen = rgb_to_image(runner.decode(runner.generate_video(a, seed=0))[2], a.image)
    second = dream.predict_action(request(dream.prepare_observation(b), 1))
    assert torch.equal(second.actions, native(tiny, replace(b, image=seen), 1)) and not torch.equal(seen, b.image)
    chained = rgb_to_image(runner.decode(runner.generate_video(replace(b, image=seen), seed=1))[2], a.image)
    third = dream.predict_action(request(dream.prepare_observation(c), 2))
    assert torch.equal(third.actions, native(tiny, replace(c, image=chained), 2))    # dreams chain: eyes stay closed
    dream.begin_episode(None)
    assert torch.equal(dream.prepare_observation(c).image, c.image)               # a new episode opens the eyes


def test_switching_adapter_switches_after_steps(tiny):
    base = Base(tiny)
    first, second = ClosedLoopKVAdapter(base), ClosedLoopKVAdapter(base, recipient_prompt="other")
    switch = SwitchingAdapter(first, second, switch_step=2)
    switch.begin_episode(None)
    assert switch.prepare_observation(obs()).prompt == "pick cup"
    switch.observe_step(None, None)
    switch.observe_step(None, None)
    assert switch.prepare_observation(obs()).prompt == "other"
    assert switch.predict_action(request(obs())).metadata["switch"]["phase"] == "after"


def test_shifted_observation_with_clean_cache_restores_clean_action(tiny):
    from wam_interp.types import EnvironmentObservation

    class ImageBase(Base):
        def prepare_observation(self, observation):
            image = torch.as_tensor(np.concatenate([observation.cameras["agentview"], observation.cameras["wrist"]],
                                                   axis=1)).permute(2, 0, 1).float() * (2 / 255) - 1
            return PreparedObservation(image, torch.zeros(1, 8), observation.instruction)

    rng = np.random.default_rng(0)
    raw = EnvironmentObservation({k: rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for k in ("agentview", "wrist")},
                                 {}, "pick cup", {})
    base = ImageBase(tiny)
    clean = native(tiny, base.prepare_observation(raw), 0)
    shifted = ClosedLoopKVAdapter(base, observation_shift=("brightness", 4))
    shifted_actions = shifted.predict_action(request(shifted.prepare_observation(raw))).actions
    assert not torch.equal(shifted_actions, clean)
    restored = ClosedLoopKVAdapter(base, KVIntervention(COND, "kv", 1.0, "all"), donor="clean",
                                   observation_shift=("brightness", 4))
    assert torch.equal(restored.predict_action(request(restored.prepare_observation(raw))).actions, clean)


def test_stronger_severities_exist():
    image = np.full((8, 8, 3), 120, dtype=np.uint8)
    for kind, levels in SEVERITIES.items():
        assert len(levels) == 5
        perturb_image(image, kind, 5, seed=0)


# ---------------------------------------------------------------- CLI


def test_closed_loop_condition_grammar():
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_kv_sweep as kv

    assert kv.split_condition("none|prompt=9#20") == (None, "none|prompt=9", None, 20)
    assert kv.split_condition("switch@60:none|prompt=9=>swap:Lall/kv/future@task|prompt=9") == (
        60, "none|prompt=9", "swap:Lall/kv/future@task|prompt=9", None)
    with pytest.raises(ValueError):
        kv.split_condition("none=>none")
    parsed = kv.parse_closed_loop_condition("swap:Lall/kv/future@clean|shift=noise:4", COND)
    assert parsed["donor"] == "clean" and parsed["observation_shift"] == ("noise", 4)
    assert kv.parse_closed_loop_condition("stale:3", COND)["future_control"] == {"stale_every": 3}
    assert kv.parse_closed_loop_condition("eyes:dream", COND) == {"future_control": {"eyes": "dream"}}
    assert kv.parse_closed_loop_condition("avgseed:4|prompt=2", COND) == {
        "future_control": {"average_n": 4}, "recipient_task": 2}
    assert kv.parse_closed_loop_condition("joint", COND) == {"joint": True}
    named = kv.parse_closed_loop_condition("swap:Lall/kv/future@task8:0.75", COND)
    assert named["donor"] == "prompt" and named["donor_task"] == 8 and named["spec"].alpha == 0.75
    assert "donor_task" not in kv.parse_closed_loop_condition("swap:Lall/kv/future@task:0.5|prompt=3", COND)
    assert kv.parse_closed_loop_condition("denoise:0|move=y:6", COND) == {
        "future_control": {"denoise_steps": 0}, "object_shift": (0.0, 0.06, 0.0)}
    with pytest.raises(KeyError):
        kv.parse_closed_loop_condition("none|move=w:6", COND)


def test_future_cli_smoke(tmp_path):
    out = tmp_path / "future"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/experiments/fasterwam_future_sweep.py"), "--smoke-test",
                           "--experiment", "future", "heads", "axes", "frames", "scrub", "text", "--output", str(out)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["checks_failed"] == {} and summary["units"] > 0
    experiments = {json.loads(line)["experiment"] for line in (out / "rows.jsonl").read_text().splitlines()}
    assert {"oracle", "video_depth", "seed_average", "time_order", "heads", "positions", "camera", "scaling",
            "proprio", "language", "action_steps", "video_frames", "denoise_steps", "frames", "scrub", "text"} <= experiments
    assert any(p.name.endswith("__future.npz") for p in (out / "arrays").iterdir())
    with np.load(next(p for p in (out / "arrays").iterdir() if p.name.endswith("__frames.npz"))) as z:
        frames = sorted(k for k in z.files if k.startswith("swap__frame"))
        assert frames and all(z[k].shape == z["base"].shape for k in frames)
    content = tmp_path / "content"
    cli = [sys.executable, str(ROOT / "scripts/experiments/fasterwam_future_sweep.py"), "--smoke-test", "--experiment",
           "content", "scripted", "grip", "tk", "speed", "jump", "pshift", "present", "late", "layer", "head", "headko",
           "capture", "rot",
           "--ko-heads", "1", "0", "--camera-split",
           "--camera-fight",
           "--output", str(content)]
    proc = subprocess.run(cli + ["--action-seeds", "1"], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert json.loads((content / "summary.json").read_text())["checks_failed"] == {}
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__scripted.npz"))) as z:
        assert {"base", "target__scripted__px"} <= set(z.files) and z["target__scripted__px"].shape == z["base"].shape
        assert {"quat__rot_rz_v0.1", "scripted__rot_rx_v0.2__s0.5"} <= set(z.files)
        assert np.allclose(z["target__scripted__rot_rz_v0.1"][:, 3:6], [0, 0, 0.1]) and np.allclose(
            z["target__scripted__rot_rz_v0.1"][:, :3], 0)
        assert any(k.startswith("scripted__px__s") for k in z.files) and any(k.startswith("donor__") for k in z.files)
        assert {"object__tk_pz", "target__scripted__tk_still"} <= set(z.files) and any(
            k.startswith("scripted__tk_pz__s") for k in z.files)
        assert {"eef__pz_v0.45", "target__scripted__py_v0.1"} <= set(z.files) and np.allclose(
            z["target__scripted__pz_v0.45"][:, 2], 0.45)
        assert {"target__scripted__still", "scripted__pz_v0.45@agent__s0.5", "scripted__py_v0.1@wrist__s0.5"} <= set(
            z.files) and np.array_equal(z["target__scripted__pz_v0.45@wrist"], z["target__scripted__pz_v0.45"])
        assert {"scripted__ny_v0.1__s0.5", "scripted__ny_v0.45@fight__s0.5"} <= set(z.files) and np.array_equal(
            z["target__scripted__py_v0.2@fight"], z["target__scripted__py_v0.2"])
        assert {"jump__jump_py18", "jump__jump_0", "scripted__jump_ny6__s0.5"} <= set(z.files)
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__pshift.npz"))) as z:
        assert {"native__action__d0", "jump_py12__video__d3", "jump_0__action__d-1.5", "base"} <= set(z.files)
        assert not np.array_equal(z["jump_0__action__d3"], z["jump_0__action__d-3"])   # the proprio shift is read
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__present.npz"))) as z:
        assert {"native__seen", "native__hidden", "jump_py18__hidden", "jump_0__seen", "jump_ny6__blind_hidden"} <= set(
            z.files)
        assert not np.array_equal(z["jump_py18__hidden"], z["jump_py18__seen"])         # the knockout bites
        assert not np.array_equal(z["jump_py18__blind"], z["jump_py18__seen"])          # so does the video-side mask
        assert {"pz_v0.45__blind", "py_v0.1__seen"} <= set(z.files)                    # speed renders when "speed" runs
        assert {"late_py6__blind", "late_0__seen", "late_ny12__hidden"} <= set(z.files)  # late renders when "late" runs
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__layer.npz"))) as z:
        layers = sorted({int(k.rsplit("__L", 1)[1]) for k in z.files if "__only__L" in k})
        assert len(layers) >= 2 and {"jump_0__all", "jump_py12__all", "jump_py12__direct"} <= set(z.files)
        assert not np.array_equal(z[f"jump_ny18__only__L{layers[0]}"], z[f"jump_ny18__drop__L{layers[0]}"])
        assert not np.array_equal(z["jump_py12__all"], z["jump_0__all"])                 # the swap carries the render
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__head.npz"))) as z:
        layer = next(k.rsplit("__L", 1)[1] for k in z.files if k.startswith("jump_0__L"))
        heads = sorted({int(k.rsplit("__h", 1)[1]) for k in z.files if "__h" in k and "drop" not in k})
        assert len(heads) >= 2 and {f"jump_py12__L{layer}", "jump_ny18__h0", "jump_ny18__drop_h0"} <= set(z.files)
        assert not np.array_equal(z["jump_ny18__h0"], z["jump_ny18__drop_h0"])
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__capture.npz"))) as z:
        assert {"p0__real", "p0__x0", "p0__task", "p1__real"} <= set(z.files)
        assert z["p0__real"].shape == z["p0__x0"].shape and z["p0__task"] != z["p1__task"]
    with np.load(next(p for p in (content / "arrays").iterdir() if p.name.endswith("__headko.npz"))) as z:
        assert {"jump_py12__full", "jump_py12__minus_h1", "pz_v0.45__minus_h0", "jump_0__full"} <= set(z.files)
        assert not np.array_equal(z["pz_v0.45__minus_h1"], z["pz_v0.45__full"])         # the head swap bites
        assert np.array_equal(z["jump_0__minus_h1"], z["jump_0__full"])                 # still into still: no-op
    proc = subprocess.run(cli + ["--action-seeds", "0"], capture_output=True, text=True, timeout=600)
    assert proc.returncode != 0 and "capture-seed" in proc.stderr + proc.stdout          # seed-matched content refused
    pytest.importorskip("matplotlib")                                                    # plots need the libero extra
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/experiments/plot_future.py"), str(out)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert (out / "figures").is_dir()


def test_closed_loop_conditions_end_to_end_with_fake_simulator(monkeypatch, tmp_path):
    """Every stage-3 closed-loop condition type runs through the real episode loop (fake LIBERO)."""
    from types import SimpleNamespace

    from wam_interp.evaluations.LIBERO import runner as libero_runner
    from wam_interp.types import EnvironmentObservation

    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_kv_sweep as kv

    rng = np.random.default_rng(0)

    def observation(*args, **kwargs):
        cams = {k: rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for k in ("agentview", "wrist")}
        state = {"eef_position": rng.normal(size=3) * 0.1, "eef_quaternion": np.array([0, 0, 0, 1.0]),
                 "gripper_position": np.array([0.02, 0.02])}
        return EnvironmentObservation(cams, state, "task zero", {})

    tasks = [SimpleNamespace(language=f"task {i}", name=f"task_{i}") for i in range(3)]
    suite = SimpleNamespace(n_tasks=3, get_task=lambda i: tasks[i])
    steps_seen = []

    def step(env, action, **kwargs):
        steps_seen.append(np.asarray(action).copy())
        return SimpleNamespace(observation=observation(), reward=0.0, done=False, success=False, info={})

    monkeypatch.setattr(libero_runner, "_get_suite", lambda name: suite)
    monkeypatch.setattr(libero_runner, "initial_states_for_task", lambda *a: [0])
    monkeypatch.setattr(libero_runner, "create_libero_environment", lambda *a: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(libero_runner, "reset_to_initial_state", lambda *a, **k: observation())
    monkeypatch.setattr(libero_runner, "step_libero", step)
    monkeypatch.setattr(kv, "suite_instructions", lambda suites: {s: [t.language for t in tasks] for s in suites})

    conditions = ["none#1", "joint", "none|prompt={told}", "swap:Lall/kv/future@task|prompt={told}",
                  "swap:Lall/kv/future@task{told}:0.5", "swap:L4/kv/future@clean|shift={shift}", "stale:2", "avgseed:2|prompt=2", "denoise:1", "eyes:dream", "eyes:frozen", "eyes:delayed",
                  "switch@4:none|prompt={told}=>swap:Lall/kv/future@task|prompt={told}#2",
                  "knockout:future@L4"]
    args = kv.parse_args(["--smoke-test", "--experiment", "none", "--suites", "libero_goal", "--task-ids", "0",
                          "--closed-loop-trials", "1", "--closed-loop-max-steps", "12", "--prefix-steps", "4",
                          "--action-horizon", "8", "--steps", "3", "--num-steps-wait", "1", "--told", "libero_goal:0=1",
                          "--calibrate-shifts", "noise:5", "blur:5", "--calibrate-trials", "1",
                          "--calibrate-keep", "1", "--closed-loop-conditions", *conditions])
    args.device, args.dtype = "cpu", "float32"
    adapter, _ = kv.load_adapter(args)
    summaries = kv.run_closed_loop(args, adapter, [], tmp_path)
    assert [s["condition"] for s in summaries][:2] == ["none#1", "joint"]
    assert len(summaries) == len(conditions)
    assert summaries[-2]["trials"] == 2 and "1" in summaries[2]["condition"]
    assert summaries[4]["condition"] == "swap:Lall/kv/future@task1:0.5"          # named donor after {told}
    assert any("shift=noise:5" in s["condition"] or "shift=blur:5" in s["condition"] for s in summaries)
    assert json.loads((tmp_path / "closed_loop_calibration.json").read_text())[0]["calibration"]
    switch = json.loads(Path(summaries[-2]["result_path"]).read_text())
    phases = [m["switch"]["phase"] for t in switch["tasks"] for e in t["trials"] for m in e["inference_metadata"]]
    assert phases[0] == "before" and phases[-1] == "after"
    for eyes in ("eyes:dream", "eyes:frozen", "eyes:delayed"):
        run = json.loads(Path(next(s["result_path"] for s in summaries if s["condition"] == eyes)).read_text())
        gaps = [m["eye_gap"] for t in run["tasks"] for e in t["trials"] for m in e["inference_metadata"]]
        assert gaps[0] is None and len(gaps) == 3 and all(g["all"] > 0 for g in gaps[1:])


def test_empty_prompt_reaches_both_experts(runner):
    seen = []
    original = runner.context

    def spy(prompt, proprio):
        seen.append(prompt)
        return original(prompt, proprio)

    runner.context = spy
    try:
        runner.run(obs(), seed=0, prompt="")
    finally:
        del runner.context
    assert seen == ["", ""]          # action expert, then video expert


def test_closed_loop_scale_matches_scale_cache(tiny, runner):
    base = Base(tiny)
    o = obs()
    adapter = ClosedLoopKVAdapter(base, scale=("future", "v", 2.0))
    expected = runner.run(o, seed=0, cache_transform=lambda c: scale_cache(c, COND, "future", v_scale=2.0,
                                                                            first_frame_tokens=8)).actions
    assert torch.equal(adapter.predict_action(request(o)).actions, expected)
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_kv_sweep as kv
    assert kv.parse_closed_loop_condition("scale:future/v/1.5|prompt=2", COND) == {
        "scale": ("future", "v", 1.5), "recipient_task": 2}


def test_content_unit_separates_content_and_instruction():
    import zlib

    from wam_interp.experiments.future_units import ContentPlan, _swap, run_content_unit

    model = build_tiny_fasterwam(seed=5, condition_layers=COND, num_layers=5)

    def encode(prompt):  # prompt-dependent text, unlike the tiny default
        g = torch.Generator().manual_seed(zlib.crc32(prompt.encode()))
        return torch.randn(1, 2, 16, generator=g), torch.ones(1, 2, dtype=torch.bool)

    model.encode_prompt = encode
    r = FutureRunner(model, action_horizon=H, num_video_frames=T, num_inference_steps=STEPS)
    p, a = obs(0, "pick cup"), "open drawer"
    g = torch.Generator().manual_seed(1)
    real = {q: torch.randn(r.latent_shape(p), generator=g) for q in (p.prompt, a)}
    edited = {(q, "light_half"): torch.randn(r.latent_shape(p), generator=g) for q in (p.prompt, a)}
    out = run_content_unit(r, p, unit={"unit_id": "u"}, seed=0, donors=[a], real=real, edited=edited,
                           plan=ContentPlan(sigmas=(0.5,)), decode=None, prefix_steps=2)
    assert out.checks["matches_native"] and out.checks["sigma1_encB_is_native"]
    assert out.checks["sigma1_encA_is_future_transplant"]
    rows = {row["condition"]: row for row in out.rows}
    assert rows["p1/native_a"]["steer"] == pytest.approx(1.0)
    x = out.arrays
    assert not np.array_equal(x["p1/real/s1/contentB/encA"], x["p1/real/s1/contentB/encB"])      # text reaches future
    assert not np.array_equal(x["p1/real/s0.5/contentA/encB"], x["p1/real/s0.5/contentB/encB"])  # content does too
    base = r.run(p, seed=0)
    donor = r.run(p, seed=0, prompt=a, source=VideoSource(prompt=a))
    swap = r.run(p, seed=0, cache_override=_swap(base.cache, donor.cache, r.condition_layers, "future",
                                                 base.tokens_per_frame))
    assert np.array_equal(x["p1/real/s1/contentB/encA"], swap.actions)                         # = future-only transplant
    assert sum(row["experiment"] == "content" for row in out.rows) == 6 + 18 + 2 + 3 * 2       # + edits x 3 sigmas
    assert not np.array_equal(x["p1/real@light_half/s0.5/contentB/encB"], x["p1/real/s0.5/contentB/encB"])


def test_late_scripts_move_only_in_the_second_half():
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep

    s = sweep.late_scripts(32)
    assert set(s) == {"late_0", "late_py6", "late_py12", "late_ny6", "late_ny12"}
    assert not s["late_py12"][:16, :3].any() and np.allclose(s["late_py12"][16:28, 1], 0.3)
    assert not s["late_py12"][28:, :3].any() and np.allclose(s["late_ny6"][16:22, 1], -0.3)


def test_content_plan_subset():
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep

    p = sweep.content_plan(sweep.parse_args(["--sigmas", "1.0", "0.5", "--content-sources", "real", "gen"]))
    assert p.sigmas == (0.5,) and p.sources == ("real", "gen") and not p.round_trip
    full = sweep.content_plan(sweep.parse_args([]))                      # default: X1's full grid
    assert full.sources == ("real", "gen", "x0") and full.round_trip and full.sigmas == (0.9, 0.7, 0.5, 0.3, 0.1)


def test_camera_hybrid_moves_only_one_camera():
    """--camera-split: the hybrid frame is the moving render inside one camera and the still render in the other."""
    from types import SimpleNamespace

    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep
    import fasterwam_kv_sweep as kv

    args = sweep.parse_args(["--smoke-test"])
    args.device, args.dtype = "cpu", "float32"
    adapter, _ = kv.load_adapter(args)

    def frame(agent, wrist):          # model frame from constant camera images
        cams = {"agentview": np.full((64, 64, 3), agent, np.uint8), "wrist": np.full((64, 64, 3), wrist, np.uint8)}
        return sweep.model_rgb(adapter, SimpleNamespace(cameras=cams))[None]

    assert np.array_equal(sweep.camera_hybrid(adapter, frame(255, 255), frame(0, 0), "agent"), frame(255, 0))
    assert np.array_equal(sweep.camera_hybrid(adapter, frame(255, 255), frame(0, 0), "wrist"), frame(0, 255))


def test_collect_captures_real_futures_from_the_exact_state(monkeypatch, tmp_path):
    """Real futures start from the unit's own state (snapshot / restore), on a MuJoCo stand-in with robosuite-like
    Python-side state; a restore that skips that state is flagged."""
    mujoco = pytest.importorskip("mujoco")
    from types import SimpleNamespace

    from wam_interp.evaluations.LIBERO import environment, runner as libero_runner

    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep
    import fasterwam_kv_sweep as kv

    xml = """<mujoco><asset>
    <texture name="texplane" type="2d" builtin="checker" rgb1=".8 .8 .8" rgb2=".3 .3 .3" width="32" height="32"/>
    <texture name="tex-table" type="cube" builtin="flat" rgb1=".6 .4 .2" width="32" height="32"/>
    <texture name="tex-wall" type="2d" builtin="flat" rgb1=".9 .9 .85" width="32" height="32"/>
    <material name="floorplane" texture="texplane" texrepeat="2 2" texuniform="true"/>
    <material name="table_texture" texture="tex-table"/>
    <material name="walls_mat" texture="tex-wall"/></asset>
    <worldbody><light name="light1" pos="0 0 3" diffuse=".8 .8 .8"/>
    <geom type="plane" size="2 2 .1" material="floorplane"/>
    <geom type="box" pos="0 0 .1" size=".3 .3 .1" material="table_texture" contype="0" conaffinity="0"/>
    <body pos="0 0 .3"><joint name="h" type="hinge" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/></body>
    <body name="bowl" pos="0 .2 .05"><freejoint name="bowl_joint0"/><geom type="sphere" size=".04" rgba="0 0 1 1"/></body>
    <camera name="agentview" pos="1.2 0 1.2" xyaxes="0 1 0 -.7 0 .7"/></worldbody>
    <actuator><motor joint="h" gear="5"/></actuator></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    renderer = mujoco.Renderer(model, 64, 64)

    class Inner:
        def __init__(self):
            d = mujoco.MjData(model)
            self.sim = SimpleNamespace(model=SimpleNamespace(_model=model), data=SimpleNamespace(
                _data=d, get_joint_qpos=lambda n: d.joint(n).qpos.copy(),
                set_joint_qpos=lambda n, v: d.joint(n).qpos.__setitem__(slice(None), v),
                set_joint_qvel=lambda n, v: d.joint(n).qvel.__setitem__(slice(None), v)),
                forward=lambda: mujoco.mj_forward(model, d))
            self.objects_dict = {"akita_black_bowl_1": SimpleNamespace(joints=["bowl_joint0"])}
            self.obj_of_interest = ["akita_black_bowl_1"]
            self.robots = [SimpleNamespace(controller=SimpleNamespace(goal=np.zeros(1)),
                                           gripper=SimpleNamespace(current_action=np.zeros(1)))]
            self._observables, self.timestep = {}, 0

        def _get_observations(self, force_update=False):
            d = self.sim.data._data
            renderer.update_scene(d, camera="agentview")
            img = renderer.render().copy()
            return {"agentview_image": img, "robot0_eye_in_hand_image": img[::-1].copy(),
                    "robot0_eef_pos": np.r_[d.qpos[0], d.qvel[0], 0.0], "robot0_eef_quat": np.r_[0, 0, 0, 1.0],
                    "robot0_gripper_qpos": np.zeros(2)}

        def step(self, a):
            r, d = self.robots[0], self.sim.data._data
            # Outside MuJoCo, like robosuite's gripper / controller state. Large enough that a missed restore moves
            # the scene visibly (as a missed controller goal does in LIBERO), above GPU repeat-render noise.
            r.gripper.current_action = r.gripper.current_action + 0.5 * np.sign(a[-1])
            d.ctrl[:] = a[0] + r.gripper.current_action
            for _ in range(5):
                mujoco.mj_step(model, d)
            return self._get_observations(), 0.0, False, {}

    class Env:
        def __init__(self, *a):
            self.env = Inner()

        def reset(self):
            mujoco.mj_resetData(model, self.env.sim.data._data)

        def set_init_state(self, q):
            self.env.sim.data._data.qpos[:len(q)] = q
            mujoco.mj_forward(model, self.env.sim.data._data)
            return self.env._get_observations()

        def step(self, a):
            return self.env.step(np.asarray(a, np.float64))

        def check_success(self):
            return False

        def close(self):
            pass

    tasks = [SimpleNamespace(language=f"task {i}", name=f"task_{i}") for i in range(3)]
    monkeypatch.setattr(libero_runner, "_get_suite", lambda name: SimpleNamespace(get_task=lambda i: tasks[i]))
    monkeypatch.setattr(environment, "initial_states_for_task", lambda *a: [np.array([0.2])])
    monkeypatch.setattr(environment, "create_libero_environment", Env)
    monkeypatch.setattr(sweep, "object_pixels", lambda *a: {})
    monkeypatch.setattr(kv, "suite_instructions", lambda suites: {s: [t.language for t in tasks] for s in suites})
    args = sweep.parse_args(["--smoke-test", "--task-ids", "0", "--init-states", "0", "--unit-init-states", "0",
                             "--num-steps-wait", "3", "--action-horizon", "8", "--steps", "3"])
    args.device, args.dtype = "cpu", "float32"
    adapter, _ = kv.load_adapter(args)
    r = FutureRunner(adapter.model, action_horizon=8, num_video_frames=9, num_inference_steps=3)
    args.edits = ["table_as_floor", "light_half"]
    observations, futures, _ = sweep.collect(args, adapter, r, tmp_path / "ok", capture=True)
    (obs_id, obs), = observations
    plain = {k: f for k, f in futures.items() if len(k) == 2}
    edited = {k: f for k, f in futures.items() if len(k) == 3}
    assert len(plain) == 3 and all(f["reproduces_observation"] for f in plain.values())
    first = sweep.model_rgb(adapter, obs)
    assert all(np.array_equal(f["frames"][0], first) for f in plain.values())
    assert len(edited) == 6 and all(f["physics_identical"] and f["pixel_change"] > 1.0 for f in edited.values())
    assert not np.array_equal(edited[(obs_id, obs.instruction, "light_half")]["frames"][0], first)
    args.edits = []
    args.experiment, args.drive_replans = ["drive"], 2               # closed-loop scripted-future drive
    sweep.collect(args, adapter, r, tmp_path / "drive", capture=True)
    with np.load(tmp_path / "drive" / "drive" / f"{obs_id}.npz") as z:
        assert set(z.files) == {"native__eef", "pz__eef", "py__eef", "nx__eef"}
        assert z["pz__eef"].shape == (1 + 2 * min(args.prefix_steps, args.action_horizon), 3)
    args.experiment, args.rescue_shifts, args.rescue_replans, args.rescue_max_steps = ["rescue"], [0.0, 6.0], 2, 20
    sweep.collect(args, adapter, r, tmp_path / "rescue", capture=True)  # moved object, four closed-loop arms
    with np.load(tmp_path / "rescue" / "rescue" / f"{obs_id}__d6.npz") as z, \
            np.load(tmp_path / "rescue" / "rescue" / f"{obs_id}__d0.npz") as z0:
        assert np.isclose(z["after"][1] - z["before"][1], 0.06, atol=0.01) and np.isclose(z0["after"][1], z0["before"][1])
        assert {f"{a}__{k}" for a in sweep.RESCUE_ARMS for k in ("success", "steps", "renders", "eef", "commands")} \
            <= set(z.files)
        assert int(z["native__renders"]) == 0 and int(z["still__renders"]) == 2   # still never reaches its target
        assert all(int(z[f"{a}__steps"]) == 20 and not z[f"{a}__success"] for a in sweep.RESCUE_ARMS)
        assert z["correct__eef"].shape == (21, 3) and z["correct__commands"].shape == (20, 7)
    monkeypatch.setattr(Env, "check_success", lambda self: True)       # success ends the episode at its first step
    sweep.collect(args, adapter, r, tmp_path / "rescue_ok", capture=True)
    with np.load(tmp_path / "rescue_ok" / "rescue" / f"{obs_id}__d6.npz") as z:
        assert all(bool(z[f"{a}__success"]) and int(z[f"{a}__steps"]) == 1 for a in sweep.RESCUE_ARMS)
    monkeypatch.setattr(Env, "check_success", lambda self: False)
    # render-only object offset in the native chunk; 20 cm because the fixture's bowl rests inside the table box (hidden)
    # and shows only once moved past the table edge (y 0.2 -> 0.4)
    args.experiment, args.obj_shifts = ["objy"], [0.0, 20.0]
    _, oy, _ = sweep.collect(args, adapter, r, tmp_path / "objy", capture=True)
    zero, moved = oy[(obs_id, "scripted:objy_0")], oy[(obs_id, "scripted:objy_20")]
    assert np.array_equal(zero["eef"], moved["eef"]) and np.array_equal(zero["commands"], moved["commands"])
    assert np.array_equal(zero["frames"][0], moved["frames"][0])
    assert not np.array_equal(zero["frames"][1:], moved["frames"][1:])
    assert np.allclose(moved["object"], [0, 0.2, 0]) and zero["frames"].shape == moved["frames"].shape
    args.experiment = ["tk"]                                          # telekinesis: only the bowl moves
    _, tk, _ = sweep.collect(args, adapter, r, tmp_path / "tk", capture=True)
    still, pz = tk[(obs_id, "scripted:tk_still")], tk[(obs_id, "scripted:tk_pz")]
    assert np.allclose(pz["object"][-1], [0, 0, sweep.TK_DIST]) and np.array_equal(pz["commands"], still["commands"])
    assert pz["frames"].shape == still["frames"].shape and np.array_equal(pz["frames"][0], still["frames"][0])
    assert not np.array_equal(pz["frames"][-1], still["frames"][-1])
    args.experiment, steps, step = ["speed"], [], environment.step_libero   # mid-episode units
    monkeypatch.setattr(environment, "step_libero", lambda *a, **k: steps.append(1) or step(*a, **k))
    c0 = r.calls
    _, start, _ = sweep.collect(args, adapter, r, tmp_path / "start", capture=True)
    n0, c1 = len(steps), r.calls
    args.advance_steps, args.prefix_steps = 5, 2                           # replans at steps 0, 2, 4
    got = sweep.collect(args, adapter, r, tmp_path / "mid", capture=True)
    (mid_id, mid), = got[0]
    assert len(steps) - n0 == n0 + 5 + 1 and r.calls - c1 == (c1 - c0) + 3        # + 1: the check re-steps
    assert mid_id == obs_id and mid.metadata["advance_steps"] == 5
    assert all(f["reproduces_observation"] for k, f in got[1].items() if not k[1].startswith("scripted:"))
    assert all(np.array_equal(f["frames"][0], sweep.model_rgb(adapter, mid)) for f in got[1].values())
    scripted = lambda fut: [f["commands"][:, 6] for k, f in fut.items() if k[1].startswith("scripted:")]  # noqa: E731
    assert all((g == -1).all() for g in scripted(start))                  # gripper held as after the warm-up
    held = np.concatenate(scripted(got[1]))
    assert len(scripted(got[1])) == 8 and np.unique(held).size == 1 and abs(held[0]) == 1
    monkeypatch.setattr(Env, "check_success", lambda self: True)           # episode ends during the advance
    assert sweep.collect(args, adapter, r, tmp_path / "done", capture=True)[0] == []
    monkeypatch.setattr(Env, "check_success", lambda self: False)
    args.advance_steps, args.prefix_steps = 0, 10
    args.camera_split = True                                               # one camera moving, the other still
    monkeypatch.setitem(sweep.SCRIPTED, "pz", (1.0, 0.0, 0.0))             # the fake arm only moves on command dim 0
    _, cams, _ = sweep.collect(args, adapter, r, tmp_path / "cams", capture=True)
    still, moving = cams[(obs_id, "scripted:still")]["frames"], cams[(obs_id, "scripted:pz_v0.45")]["frames"]
    a, w = (cams[(obs_id, f"scripted:pz_v0.45@{c}")]["frames"] for c in sweep.CAMERAS)
    assert ((a != still) | (w != still)).sum() == (moving != still).sum() > 0
    assert not ((a != still) & (w != still)).any() and (a != still).any() and (w != still).any()
    args.camera_split, args.camera_fight = False, True                    # agentview one way, wrist view the other
    monkeypatch.setitem(sweep.SCRIPTED, "py", (1.0, 0.0, 0.0))
    monkeypatch.setitem(sweep.SCRIPTED, "ny", (-1.0, 0.0, 0.0))
    _, fut, _ = sweep.collect(args, adapter, r, tmp_path / "fight", capture=True)
    py, ny, f = (fut[(obs_id, f"scripted:{n}")]["frames"] for n in ("py_v0.45", "ny_v0.45", "py_v0.45@fight"))
    assert np.array_equal(f, sweep.camera_hybrid(adapter, py, ny, "agent")) and (f != py).any() and (f != ny).any()
    assert np.array_equal(fut[(obs_id, "scripted:ny_v0.45@fight")]["commands"],
                          fut[(obs_id, "scripted:ny_v0.45")]["commands"])
    args.camera_fight, args.experiment = False, ["jump"]                  # the imagined arm is already displaced
    _, jf, _ = sweep.collect(args, adapter, r, tmp_path / "jump", capture=True)
    zero, far = jf[(obs_id, "scripted:jump_0")], jf[(obs_id, "scripted:jump_py18")]
    assert np.allclose(zero["jump"], 0) and np.abs(far["jump"]).max() > 0
    assert np.array_equal(far["frames"][0], zero["frames"][0]) and not np.array_equal(far["frames"][1], zero["frames"][1])
    assert np.array_equal(far["commands"], zero["commands"]) and len(jf) == 7 + 3
    args.jump_steps = [8, 12]                                              # pre-moves longer than the horizon (8)
    _, jl, _ = sweep.collect(args, adapter, r, tmp_path / "jumplong", capture=True)
    assert not np.allclose(jl[(obs_id, "scripted:jump_py12")]["jump"], jl[(obs_id, "scripted:jump_py8")]["jump"])
    args.jump_steps = [6, 12, 18]
    args.experiment = ["future"]

    def partial_restore(env, snap):            # MjData only: the gripper action leaks between captures
        mujoco.mj_copyData(env.env.sim.data._data, model, snap[0])

    monkeypatch.setattr(environment, "restore_state", partial_restore)
    _, bad, _ = sweep.collect(args, adapter, r, tmp_path / "bad", capture=True)
    assert not any(f["reproduces_observation"] for f in bad.values())


def test_appearance_edits_change_the_render_only():
    mujoco = pytest.importorskip("mujoco")
    from wam_interp.evaluations.LIBERO import appearance

    xml = """<mujoco><asset>
    <texture name="texplane" type="2d" builtin="checker" rgb1=".8 .8 .8" rgb2=".3 .3 .3" width="32" height="32"/>
    <texture name="tex-table" type="cube" builtin="flat" rgb1=".6 .4 .2" width="32" height="32"/>
    <texture name="tex-wall" type="2d" builtin="flat" rgb1=".9 .9 .85" width="32" height="32"/>
    <material name="floorplane" texture="texplane" texrepeat="2 2" texuniform="true"/>
    <material name="table_texture" texture="tex-table"/>
    <material name="walls_mat" texture="tex-wall" texrepeat="3 3" texuniform="true"/></asset>
    <worldbody><light name="light1" pos="1 1 4" diffuse=".8 .8 .8"/><light name="light2" pos="-3 -3 4" diffuse=".8 .8 .8"/>
    <geom type="plane" size="3 3 .1" material="floorplane"/>
    <geom type="box" pos="-2 0 1" size=".01 3 1" material="walls_mat" contype="0" conaffinity="0"/>
    <geom type="box" pos="0 0 .4" size=".4 .4 .4" material="table_texture"/>
    <body pos="0 0 1.2"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
    <body name="robot0_link1" pos="0 -.25 1"><joint type="hinge" axis="1 0 0"/>
      <geom type="box" size=".1 .1 .1" material="walls_mat" group="1" contype="0" conaffinity="0"/>
      <geom type="box" size=".1 .1 .1" rgba="0 .5 0 0" group="0"/>
      <body name="gripper0_hand" pos="0 .5 0"><geom type="box" size=".08 .08 .08" rgba=".2 .2 .9 1" group="1"/></body>
    </body>
    <camera name="c" pos="1.6 0 1.6" xyaxes="0 1 0 -.6 0 .8"/></worldbody></mujoco>"""
    m, fresh = mujoco.MjModel.from_xml_string(xml), mujoco.MjModel.from_xml_string(xml)
    d, d2 = mujoco.MjData(m), mujoco.MjData(fresh)
    renderer = mujoco.Renderer(m, 48, 48)

    def shot():
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera="c")
        return renderer.render().astype(np.int16)

    def seen():
        """Geom ids drawn by camera c."""
        mujoco.mj_forward(m, d)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(d, camera="c")
        seg = renderer.render()                                    # [H, W, 2] (object id, object type)
        renderer.disable_segmentation_rendering()
        return set(seg[..., 0][seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM].tolist())

    base, drawn = shot(), seen()
    for name in appearance.EDITS:
        undo = appearance.apply(m, name)
        assert np.abs(shot() - base).mean() > 1.0, name
        if appearance.EDITS[name][0] == "hide":
            hidden = set(appearance.hidden_geoms(m, name).tolist())
            assert hidden & drawn and not hidden & seen(), name      # drawn before, not after
        for _ in range(30):
            mujoco.mj_step(m, d)
            mujoco.mj_step(fresh, d2)
        assert np.array_equal(d.qpos, d2.qpos), name                 # physics untouched
        undo()
        mujoco.mj_resetData(m, d)
        mujoco.mj_resetData(fresh, d2)
        assert np.abs(shot() - base).mean() < 0.05, name            # undo restores it (EGL repeats differ by ~0.001)
    with pytest.raises(KeyError):
        appearance._material(m, "no_such_material")


def test_pooled_v_delta_recovers_a_per_frame_shift(runner):
    """future_v_delta of a cache whose future V is shifted by a constant per latent frame returns that shift, and
    add_future_v adds it back exactly; alpha 0 changes nothing and K is never touched."""
    from wam_interp.experiments.future_units import add_future_v, future_v_delta

    v = runner.video(obs(3), action_seed=0)
    still, tpf = v["cache"], v["tokens_per_frame"]
    frames = (v["video_seq_len"] - tpf) // tpf
    shift = {i: torch.randn(frames, e["v"].shape[-1]) for i, e in enumerate(still) if e is not None}
    moving = add_future_v(still, shift, 1.0, tpf)
    delta = future_v_delta(moving, still, tpf)
    assert set(delta) == set(shift) and all(torch.allclose(delta[i], shift[i], atol=1e-5) for i in shift)
    assert caches_equal(add_future_v(still, delta, 0.0, tpf), still)
    back = add_future_v(still, delta, 1.0, tpf)
    assert all(torch.allclose(b["v"], m["v"], atol=1e-5) and torch.equal(b["k"], s["k"])
               for b, m, s in zip(back, moving, still) if b is not None)
    assert all(torch.equal(b["v"][:, :tpf], s["v"][:, :tpf]) for b, s in zip(back, still) if b is not None)


def test_steer_and_mix_on_tiny_model(monkeypatch, tmp_path):
    """steer: deltas from init-0 scenes steer held-out init-2 scenes (other tasks only); each source and alpha
    changes the chunk. mix: alpha 0 / 1 are the two renders, 0.5 is neither, V-only differs from K/V."""
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep
    import fasterwam_kv_sweep as kv

    synth = kv.synthetic_observations

    def split(n):
        observations = synth(n)
        for i, (_, o) in enumerate(observations):
            o.metadata["init_state"] = 2 if i >= 2 else 0
        return observations

    monkeypatch.setattr(kv, "synthetic_observations", split)
    sweep.main(["--smoke-test", "--experiment", "steer", "mix", "--unit-init-states", "0", "2", "--action-seeds", "1",
                "--output", str(tmp_path)])
    assert json.loads((tmp_path / "summary.json").read_text())["checks_failed"] == {}
    steer = sorted((tmp_path / "arrays").glob("*__steer.npz"))
    assert len(steer) == 2
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert {r["steer_train_scenes"] for r in rows if r["experiment"] == "steer"} == {2}
    assert {r["init_state"] for r in rows if r["experiment"] == "steer"} == {2}
    with np.load(steer[0]) as z:
        assert {"still__direct", "py_v0.3__direct", "pz_v0.3__v_swap", "py_v0.3__lto__a1", "pz_v0.3__rand__a-1",
                "py_v0.3__own__native_a1", "delta_norm__py_v0.3"} <= set(z.files)
        assert not np.array_equal(z["py_v0.3__lto__a1"], z["still__direct"])            # the delta bites
        assert not np.array_equal(z["py_v0.3__lto__a2"], z["py_v0.3__lto__a1"])         # so does alpha
        assert not np.array_equal(z["py_v0.3__rand__a1"], z["py_v0.3__lto__a1"])        # and the source
        assert not np.array_equal(z["py_v0.3__lto__native_a1"], z["base"])
    with np.load(tmp_path / "arrays" / "steer_train_deltas.npz") as z:
        assert len(z.files) == 2 * 2 and all(z[k].ndim == 2 for k in z.files)
    mix = sorted((tmp_path / "arrays").glob("*__mix.npz"))
    assert len(mix) == 4
    with np.load(mix[0]) as z:
        assert np.array_equal(z["kv__a0"], z["pz_v0.3__direct"]) and np.array_equal(z["kv__a1"], z["py_v0.3__direct"])
        assert not np.array_equal(z["kv__a0.5"], z["kv__a0"]) and not np.array_equal(z["kv__a0.5"], z["kv__a1"])
        assert not np.array_equal(z["v__a1"], z["kv__a1"]) and "mid__direct" in z.files


def test_body_edits_on_tiny_model(tmp_path):
    """--body-edits: still and agentview-only renders with robot parts hidden are injected next to the plain ones;
    the edited agentview changes the chunk, the wrist half and the targets are the plain still render's / motion's."""
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep

    with pytest.raises(SystemExit):
        sweep.main(["--smoke-test", "--experiment", "speed", "--body-edits", "hide_links", "--output", str(tmp_path)])
    sweep.main(["--smoke-test", "--experiment", "speed", "--camera-split", "--body-edits", "hide_links", "hide_gripper",
                "--action-seeds", "1", "--sigmas", "1", "0.5", "--output", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["checks_failed"] == {}
    checks = json.loads((tmp_path / "checks.json").read_text())
    assert all({"body_hidden/hide_links", "body_physics_identical/hide_gripper"} <= set(c) for c in checks.values())
    with np.load(next((tmp_path / "arrays").glob("*__scripted.npz"))) as z:
        assert {"scripted__still~hide_links__s0.5", "scripted__py_v0.45@agent~hide_gripper__s0.5"} <= set(z.files)
        assert not np.array_equal(z["scripted__py_v0.1@agent~hide_links__s0.5"], z["scripted__py_v0.1@agent__s0.5"])
        assert np.array_equal(z["scripted__py_v0.1@agent~hide_links__s1"], z["base"])
        assert np.array_equal(z["target__scripted__py_v0.1@agent~hide_links"], z["target__scripted__py_v0.1"])


def test_dream_on_tiny_model(monkeypatch, tmp_path):
    """dream: chunks replanned at later states with the present image replaced. The real image reproduces the plain
    chunk; every other image changes it; one-camera dreams are the dream in that camera and the present in the other;
    the frozen image is the t = 0 frame of the executed capture chunk."""
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    import fasterwam_future_sweep as sweep

    from wam_interp.experiments import future_units

    with pytest.raises(SystemExit):
        sweep.main(["--smoke-test", "--experiment", "dream", "--dream-frames", "9", "--output", str(tmp_path)])
    seen, unit_fn = [], future_units.run_dream_unit

    def spy(runner, prepared, **kw):
        seen.append((kw["unit"], kw["images"]))
        return unit_fn(runner, prepared, **kw)

    monkeypatch.setattr(future_units, "run_dream_unit", spy)
    sweep.main(["--smoke-test", "--experiment", "dream", "--action-seeds", "1", "--output", str(tmp_path)])
    assert json.loads((tmp_path / "summary.json").read_text())["checks_failed"] == {}
    checks = json.loads((tmp_path / "checks.json").read_text())
    want = {"present_image_roundtrip", "present_matches_base", "dream_obs_matches_capture"}
    assert len(checks) == 4 * 3 and all(want <= set(c) for c in checks.values())
    files = sorted((tmp_path / "arrays").glob("*__dream.npz"))
    assert len(files) == 4 * 3 and len(seen) == 4 * 3
    with np.load(files[0]) as z:
        chunks = [z["base"]] + [z[f"dream__{n}"] for n in sweep.DREAM_IMAGES]
        assert all(not np.array_equal(x, y) for i, x in enumerate(chunks) for y in chunks[i + 1:])
        assert z["pixdiff__present"] == 0 and all(z[f"pixdiff__{n}"] > 0 for n in sweep.DREAM_IMAGES)
    for unit, im in seen:   # each pixel comes from the dream in one variant and from the present in the other
        a, w, d, p = (im[k] for k in ("dream@agent", "dream@wrist", "dream", "present"))
        assert (((a == d) & (w == p)) | ((a == p) & (w == d))).all()
        assert not np.array_equal(a, d) and not np.array_equal(a, p)
    by_scene = {}
    for unit, im in seen:
        by_scene.setdefault(unit["obs_id"], []).append(im)
    for ims in by_scene.values():   # one frozen frame per scene; frames 2 and 8 are in different latent frames
        assert all(np.array_equal(i["frozen"], ims[0]["frozen"]) for i in ims)
        assert not np.array_equal(ims[0]["dream"], ims[-1]["dream"])
