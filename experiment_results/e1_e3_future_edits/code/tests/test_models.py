"""The three model wrappers on tiny random models (CPU, no checkpoints): what we say we put in is what the action head
reads, putting a model's own video back changes nothing, and calls repeat exactly."""
import importlib.metadata as metadata

import numpy as np
import pytest
import torch

import tiny
from e1e3.gate import largest, putback, same
from e1e3.scenes import FORMATS

STATE = {"eef_position": np.array([0.1, -0.2, 1.0]), "eef_quaternion": np.array([0.0, 0.0, 0.0, 1.0]),
         "gripper_position": np.array([0.03, -0.03])}
NEW = int(metadata.version("transformers").split(".")[0]) >= 5
main_env = pytest.mark.skipif(NEW, reason="OpenWAM environment")
openwam_env = pytest.mark.skipif(not NEW, reason="main environment")


def clip(form, seed):
    size, steps = FORMATS[form]
    rng = np.random.default_rng(seed)
    small = lambda: rng.integers(0, 256, (len(steps), 8, 8, 3), dtype=np.uint8).repeat(size // 8, 1).repeat(size // 8, 2)
    return {"agentview": small(), "wrist": small()}


def close(a, b, by=1e-4):
    """Equal up to rounding: the same frames encoded in pieces of another size do not repeat to the last bit on every CPU."""
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return a.shape == b.shape and float((a.float() - b.float()).abs().max()) < by


def at(cameras, step):
    return {key: value[step] for key, value in cameras.items()}


@main_env
def test_fastwam(tmp_path):
    policy = tiny.fastwam(tmp_path)
    a, b = clip("256", 1), clip("256", 2)
    seen = policy.observe(at(a, 0), STATE, "put the bowl on the plate")
    own = policy.run(seen, 0)
    assert own.commands.shape == (32, 7) and same(policy.run(seen, 0).actions, own.actions)
    assert same(policy.run(seen, 0, **putback(policy, own)).actions, own.actions)
    assert not same(policy.run(seen, 1).actions, own.actions)
    videos = [policy.encode(x) for x in (a, b)]
    runs = [policy.run(seen, 0, future=v) for v in videos]
    assert not same(runs[0].actions, runs[1].actions)
    for video, run in zip(videos, runs):  # the action expert read our frames after the observed one
        assert torch.equal(run.used[:, :, 1:], video[:, :, 1:].to(run.used.dtype))
        assert torch.equal(run.used[:, :, :1], own.own[:, :, :1])
    # clip a starts at the observation, clip b does not
    assert largest(videos[0][:, :, :1], policy.anchor(own)) < 1e-5 < largest(videos[1][:, :, :1], policy.anchor(own))
    # the path E7 used gives the same latents
    from wam_interp.experiments.simulator_video import encode_reference_video
    frames = policy.frames(a)
    reference, _ = encode_reference_video(policy.model, frames, frames[0], own.own.float().numpy())
    assert np.array_equal(reference["future"][:, :, 1:], videos[0][:, :, 1:].float().numpy())
    # the round trip keeps the order of the frames, and re-timing changes it
    assert policy.own_frames(own).shape == (9, 224, 448, 3)
    early = policy.own_encoded(own, at(a, 0), [0, 2, 4, 6, 8, 8, 8, 8, 8])
    assert not torch.equal(early, policy.own_encoded(own, at(a, 0)))
    assert runs[0].own is None  # its own video denoising was skipped, and "putback" above still matched


@main_env
def test_lingbot_first_chunk_matches_lb1():
    """Our way in (the runtime's hook before the cache write) is the same as LB1's (clip_cache.lingbot_clip)."""
    from types import SimpleNamespace
    from wam_interp.experiments import clip_cache
    from wam_interp.types import InferenceRequest

    policy = tiny.lingbot_va()
    a = clip("128", 1)
    seen = policy.observe(at(a, 0), STATE, "put the bowl on the plate")
    policy.begin(seen)
    ours = policy.run(seen, 0, future=policy.chunk_of(policy.encode(a), 0))
    request = InferenceRequest(policy.adapter.prepare_observation(seen), action_horizon=16,
                               **dict(policy.adapter.inference_defaults(), seed=policy.video_seed))
    policy.begin(seen)
    with clip_cache.lingbot_clip(SimpleNamespace(owner=policy.model), request,
                                 policy.tensors({k: v[:13] for k, v in a.items()})):
        theirs = policy.adapter.predict_action(request, action_seed=0)
    assert close(ours.actions, theirs.actions.numpy(), 1e-3)


@main_env
def test_lingbot_two_chunks():
    policy = tiny.lingbot_va()
    a, b, real = clip("128", 1), clip("128", 2), clip("128", 3)
    text = "put the bowl on the plate"
    seen = policy.observe(at(a, 0), STATE, text)
    video_a, video_b = policy.encode(a), policy.encode(b)
    assert video_a.shape[2] == 8

    def episode(video, last):
        """First chunk with ``video``, the same really observed frames, then the second chunk's options."""
        policy.begin(seen)
        first = policy.run(seen, 0, future=None if video is None else policy.chunk_of(video, 0))
        for step, command in enumerate(first.commands, 1):
            policy.saw(policy.observe(at(real, step), STATE, text), command)
        now = policy.observe(at(real, 12), STATE, text)
        return first, now, policy.run(now, 0, chunk=1, **last)

    first, now, own = episode(None, {})
    assert first.commands.shape == (12, 7) and own.commands.shape == (16, 7)
    assert same(policy.run(now, 0, chunk=1).actions, own.actions)  # repeats in the second chunk too
    assert same(policy.run(now, 0, chunk=1, future=own.used).actions, own.actions)
    shown = policy.run(now, 0, chunk=1, future=policy.chunk_of(video_a, 1))
    assert torch.equal(shown.used, policy.chunk_of(video_a, 1).to(shown.used))
    assert not same(shown.actions, own.actions)
    policy.begin(seen)
    plain = policy.run(seen, 0)
    assert same(policy.run(seen, 0, **putback(policy, plain)).actions, plain.actions)
    run_b = policy.run(seen, 0, future=policy.chunk_of(video_b, 0))
    assert torch.equal(run_b.used[:, :, :1], plain.used[:, :, :1])  # the observed frame's latent stays
    assert largest(video_a[:, :, :1], policy.anchor(plain)) < 1e-5 < largest(video_b[:, :, :1], policy.anchor(plain))
    with pytest.raises(RuntimeError):
        policy.run(seen, 0, chunk=1)  # the second chunk needs the frames that were observed


@main_env
def test_lingbot_decoder():
    """Its imagined latents become frames and latents again; decoding in one go or after a history gives the same."""
    from e1e3.models import LingBotDecoder

    policy = tiny.lingbot_va()
    a = clip("128", 1)
    seen = policy.observe(at(a, 0), STATE, "put the bowl on the plate")
    policy.begin(seen)
    first = policy.run(seen, 0)
    whole = LingBotDecoder(policy).decode(first.own)
    assert len(whole) == 13 and whole[0].shape == (2, 3, 128, 128)
    decoder = LingBotDecoder(policy)
    decoder.follow(first.own[:, :, :2])
    later = decoder.decode(first.own[:, :, 2:])
    level = 2 / 255 + 1e-6  # frames are rounded to 8 bits
    assert len(later) == 8 and all(close(x, y, level) for x, y in zip(later, whole[5:]))
    assert all(torch.equal(x, y) for x, y in zip(decoder.decode(first.own[:, :, 2:]), later))  # stays where it was
    # encoding the next frames leaves the model's own encoder where it was, and depends on what was seen before
    frames = [policy.adapter.prepare_observation(policy.observe(at(a, i), STATE, "")).image for i in range(1, 13)]
    latents = policy.encode_next(frames)
    assert latents.shape[2] == 3 and torch.equal(latents, policy.encode_next(frames))
    assert close(latents, policy.encode({k: v[:13] for k, v in a.items()})[:, :, 1:])


@main_env
def test_lingbot_stream_is_the_models_own():
    """A clip that continues the unedited episode gets the latents that the model's own encoder gives it (E7.14's
    render), in the first chunk and later."""
    from e1e3.models import LingBotStream

    policy = tiny.lingbot_va()
    real, plan, text = clip("128", 3), clip("128", 4), "put the bowl on the plate"
    seen = policy.observe(at(real, 0), STATE, text)
    frames, ahead = policy.tensors(real), policy.tensors(plan)
    policy.begin(seen)
    own, stream = policy.run(seen, 0), LingBotStream(policy)
    assert close(stream.follow(frames[:1]), policy.model.init_latent)
    assert close(stream.ahead(ahead[1:13]), policy.encode_next(ahead[1:13]))
    for step, command in enumerate(own.commands, 1):
        seen = policy.observe(at(real, step), STATE, text)
        policy.saw(seen, command)
    policy.run(seen, 0, chunk=1)  # writes the observed frames, which moves the model's encoder past them
    stream.follow(frames[1:13])
    after = stream.ahead(ahead[13:29])
    assert close(after, policy.encode_next(ahead[13:29])) and torch.equal(after, stream.ahead(ahead[13:29]))
    other = LingBotStream(policy)
    other.follow(ahead[:1])
    assert not close(after, other.ahead(ahead[13:29]), 1e-2)  # what came before does matter


@main_env
def test_lingbot_long_episode_put_back():
    """Putting its own video back at every call gives the same episode, also once the cache is full and old frames are
    dropped (the video denoising steps are skipped in those calls)."""
    policy = tiny.lingbot_va()
    real, text = clip("128", 3), "put the bowl on the plate"

    def episode(back):
        seen, out = policy.observe(at(real, 0), STATE, text), []
        policy.begin(seen)
        for call in range(6):
            own = policy.run(seen, 0, chunk=call, video_seed=50 + call)
            run = policy.run(seen, 0, future=own.used, chunk=call, video_seed=50 + call) if back else own
            out.append(run.commands)
            for i, command in enumerate(run.commands):
                seen = policy.observe(at(real, (5 * call + i) % 29), STATE, text)
                policy.saw(seen, command)
        return np.concatenate(out)

    assert policy.model.config.attn_window < 24
    assert same(episode(False), episode(True))


def test_jolt():
    from e1e3.models import jolt, rms

    video = torch.randn(1, 4, 3, 8, 8)
    moved = jolt(video, 0.25, 3)
    assert abs(rms(moved, video) - 0.25) < 1e-6 and torch.equal(moved[:, :, :1], video[:, :, :1])
    assert torch.equal(moved, jolt(video, 0.25, 3)) and not torch.equal(moved, jolt(video, 0.25, 4))


@openwam_env
def test_openwam(tmp_path):
    from wam_interp.types import InferenceRequest

    with tiny.openwam(tmp_path) as policy:
        a, b = clip("256", 1), clip("256", 2)
        seen = policy.observe(at(a, 0), STATE, "put the bowl on the plate")
        own = policy.run(seen, 0)
        assert own.commands.shape == (32, 7) and len(own.used) == 10
        assert same(policy.run(seen, 0).actions, own.actions)
        assert same(policy.run(seen, 0, **putback(policy, own)).actions, own.actions)
        plain = policy.adapter.predict_action(InferenceRequest(seen, action_horizon=32,
                                                               **dict(policy.adapter.inference_defaults(), seed=0)))
        assert same(plain.actions, own.actions)  # watching the run does not change it
        videos = [policy.encode(x) for x in (a, b)]
        runs = [policy.run(seen, 0, future=v) for v in videos]
        assert not same(runs[0].actions, runs[1].actions)
        sigmas = [t / 1000 for t in policy.arch.video_scheduler.timesteps.tolist()]
        noise = own.used[0][:, :, 1:].float()
        for step, sigma in enumerate(sigmas):  # what the actions read at each step: our video at that noise level
            want = ((1 - sigma) * videos[1][:, :, 1:].float() + sigma * noise).to(own.used[0].dtype)
            assert torch.equal(runs[1].used[step][:, :, 1:], want)
            assert torch.equal(runs[1].used[step][:, :, :1], own.used[0][:, :, :1])
        assert sigmas[0] == 1.0 and all(x > y for x, y in zip(sigmas, sigmas[1:])) and sigmas[-1] > 0
        assert largest(videos[0][:, :, :1], policy.anchor(own)) < largest(videos[1][:, :, :1], policy.anchor(own))
        # its own video, decoded and encoded again: frame zero is the observation, and re-timing changes the rest
        own = policy.run(seen, 0)
        trip = policy.own_encoded(at(a, 0), STATE)
        assert trip.shape == videos[0].shape and torch.equal(trip[:, :, :1], videos[0][:, :, :1])
        assert not torch.equal(trip, policy.own_encoded(at(a, 0), STATE, [0, 2, 4, 6, 8, 8, 8, 8, 8]))
