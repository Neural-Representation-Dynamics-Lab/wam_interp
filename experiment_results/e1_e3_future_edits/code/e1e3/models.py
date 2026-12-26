"""The three policies behind one interface: predict a chunk of commands from an observation, with the model's own
imagined video or with one we put in its place.

Every policy has
  form            which clip format it reads ("256": nine frames over 32 steps, "128": one frame per step)
  chunks          control steps per chunk that are executed
  observe(...)    LIBERO cameras and proprioception -> the model's input
  encode(frames)  a rendered clip -> the model's video latents. The clip is encoded as one video that starts at its
                  own first frame, so it never jumps. The latent of that first frame is never shown to the model: the
                  model keeps the latent of what it really observes (the "anchor")
  run(...)        one chunk -> Run

A Run records what the action head read (``used``) and what the model imagined itself (``own``). When Fast-WAM or
LingBot-VA get a video from us, their own video denoising is skipped: its result would be thrown away, and nothing else
depends on it. Every "putback" run checks that, because it must reproduce the normal run exactly.
"""
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from .common import REPO, turn_to_load


@dataclass
class Run:
    commands: np.ndarray  # [steps, 7] LIBERO commands
    actions: np.ndarray  # the model's own (normalized) actions
    own: Any  # the video the model imagined, as latents (OpenWAM: the video state at every denoising step; None if it
    #           was given one)
    used: Any  # the video the action head read


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def observation(cameras, state, instruction):
    from wam_interp.types import EnvironmentObservation

    return EnvironmentObservation(cameras=cameras, state=state, instruction=instruction, metadata={})


def rms(a, b):
    """Root mean square difference of two clips' future latents: the size of an edit as the model sees it."""
    return float((a[:, :, 1:].float() - b[:, :, 1:].float()).pow(2).mean().sqrt())


def jolt(latents, size, seed):
    """The clip with Gaussian noise of root mean square ``size`` on its future latents: a random change as large as an
    edit."""
    import torch

    noise = torch.randn(latents[:, :, 1:].shape, generator=torch.Generator().manual_seed(int(seed)))
    noise *= size / noise.pow(2).mean().sqrt()
    out = latents.clone()
    out[:, :, 1:] = (latents[:, :, 1:].float() + noise.to(latents.device)).to(latents.dtype)
    return out


class FastWAM:
    """Fast-WAM Optional IDM: imagines a clean video first, then denoises 32 actions that read it."""

    name, form, chunks = "fastwam", "256", (32,)
    task = "libero_optional_idm_2cam224_1e-4"

    def __init__(self, checkpoint, dataset_stats, device="cuda"):
        from wam_interp.models.fastwam.libero_adapter import FastWAMLiberoAdapter
        from wam_interp.models.fastwam.loader import compose_fastwam_config, load_fastwam

        # E7's checkpoint and settings, with the Wan T5 and VAE as the original .pth files (as SEM1 and TM2 ran).
        cfg = compose_fastwam_config(self.task, REPO, overrides=["model.redirect_common_files=false"])
        model = load_fastwam(cfg, str(checkpoint), device=device, dtype="bfloat16")
        self.setup(FastWAMLiberoAdapter(model, data_config=cfg.data.train, dataset_stats=str(dataset_stats)))

    def setup(self, adapter):
        self.adapter, self.model = adapter, adapter.model

    def observe(self, cameras, state, instruction):
        return self.adapter.prepare_observation(observation(cameras, state, instruction))

    def run(self, prepared, seed, future=None):
        import torch
        from wam_interp.experiments.futures import capture_future
        from wam_interp.types import InferenceRequest

        options = dict(self.adapter.inference_defaults())
        options.update(condition="idm", seed=int(seed), num_inference_steps=10, compile_action_infer=False)
        request = InferenceRequest(prepared, action_horizon=32, **options)
        no_steps = nullcontext() if future is None else patch.object(
            self.model.infer_video_scheduler, "build_inference_schedule", lambda **_: ((), ()))
        with capture_future(self.model, future) as got, no_steps:
            result = self.adapter.predict_action(request)
        if future is not None and not torch.equal(got["used"][:, :, 1:], future[:, :, 1:].to(got["used"].dtype).cpu()):
            raise RuntimeError("Fast-WAM's action expert did not read the video it was given")
        if not torch.equal(got["used"][:, :, :1], got["original"][:, :, :1]):
            raise RuntimeError("The observed frame's latent changed")
        commands = as_numpy(self.adapter.postprocess_actions(result.actions, environment="libero")).reshape(-1, 7)
        return Run(commands, as_numpy(result.actions), got["original"] if future is None else None, got["used"])

    def anchor(self, run):
        return run.used[:, :, :1]

    def imagined(self, run):
        """The clean video of a call without a given one."""
        return run.own

    # --- video ---
    def frames(self, cameras):
        from wam_interp.experiments.simulator_video import paired_camera_clip

        return paired_camera_clip(cameras["agentview"], cameras["wrist"])

    def encode_rgb(self, clip):
        import torch

        tensor = torch.as_tensor(np.array(clip), device=self.model.device).permute(3, 0, 1, 2).unsqueeze(0)
        with torch.inference_mode():
            return self.model.vae.model.encode(tensor.to(self.model.torch_dtype) * (2.0 / 255.0) - 1.0,
                                               self.model.vae.scale)

    def encode(self, cameras):
        return self.encode_rgb(self.frames(cameras))

    def own_frames(self, run):
        """The imagined video as uint8 frames [9, 224, 448, 3]."""
        import torch

        with torch.inference_mode():
            video = self.model.vae.model.decode(run.own.to(self.model.device, self.model.torch_dtype),
                                                self.model.vae.scale).clamp(-1, 1)
        return ((video.float() + 1.0) * 127.5).round().to(torch.uint8)[0].permute(1, 2, 3, 0).cpu().numpy()

    def own_encoded(self, run, cameras, index=None):
        """The imagined video decoded, its frames picked by ``index`` (None: as they are) and encoded again. Frame
        zero is the observation."""
        clip = self.own_frames(run)
        clip[0] = self.frames({key: np.repeat(value[None], 9, axis=0) for key, value in cameras.items()})[0]
        return self.encode_rgb(clip if index is None else clip[list(index)])


class NoSteps:
    """LingBot-VA's video schedule without its denoising steps: what is left is the pass that writes the video."""

    def __init__(self, scheduler):
        self.scheduler = scheduler

    def set_timesteps(self, count):
        self.scheduler.set_timesteps(count)
        self.timesteps = self.scheduler.timesteps[:0]


class LingBotVA:
    """LingBot-VA (LIBERO-Long): imagines a chunk of video, writes it into its cache, then denoises the actions that
    read the cache. An episode's first chunk has 12 steps, later ones 16; the next chunk starts from the frames that
    were really observed."""

    name, form, chunks = "lingbot_va", "128", (12, 16)
    video_seed = 42  # as LB1

    def __init__(self, checkpoint, device="cuda"):
        from wam_interp.models.lingbot_va.libero_adapter import LingBotVALiberoAdapter
        from wam_interp.models.lingbot_va.loader import load_lingbot_va

        self.setup(LingBotVALiberoAdapter(load_lingbot_va(checkpoint_dir=checkpoint, device=device)))

    def setup(self, adapter):
        self.adapter, self.model = adapter, adapter.model
        if self.model.config.video_exec_step != -1:
            raise ValueError("Expected the full video schedule")

    def observe(self, cameras, state, instruction):
        return observation(cameras, state, instruction)  # the adapter keeps the episode and prepares frames itself

    def begin(self, seen):
        self.adapter.begin_episode(seen)

    def saw(self, seen, command):
        """Hand over the frame observed after one executed step."""
        self.adapter.observe_step(seen, command)

    def run(self, seen, seed, future=None, chunk=0, *, video_seed=None, act=True):
        """future: latents of this chunk's frames, [1, C, 4, h, w]; in the first chunk the first one is the anchor.
        Without ``video_seed`` the seeds are those of the one-chunk tests (as LB1); with it, one seed for the video and
        the action noise, as in a normal episode. With act=False the actions are not denoised: for calls of which only
        the video, or only the memory, is needed."""
        from wam_interp.types import InferenceRequest

        action_seed = int(seed) + 1000 * chunk if video_seed is None else None
        video_seed = self.video_seed + chunk if video_seed is None else int(video_seed)
        kept = {}

        def hook(latents):
            kept["own"] = latents.detach().clone()
            if future is None:
                return latents
            if future.shape != latents.shape:
                raise ValueError(f"The video is {tuple(future.shape)}, the model's {tuple(latents.shape)}")
            return future.to(latents).clone()  # the runtime writes the observed frame's latent into it

        first = chunk == 0
        if first != (self.model.frame_st_id == 0 and not self.adapter._frames):
            raise RuntimeError(f"Chunk {chunk} does not match the model's episode state")
        request = InferenceRequest(self.adapter.prepare_observation(seen), action_horizon=self.adapter.action_horizon,
                                   **dict(self.adapter.inference_defaults(), seed=video_seed))
        no_steps = nullcontext() if future is None else patch.object(self.model, "scheduler",
                                                                     NoSteps(self.model.scheduler))
        no_actions = nullcontext() if act else patch.object(self.model, "action_scheduler",
                                                            NoSteps(self.model.action_scheduler))
        with self.cache_writes() as writes, no_steps, no_actions:
            self.model.future_hook = hook
            try:
                result = self.adapter.predict_action(request, action_seed=action_seed)
            finally:
                self.model.future_hook = None
        if len(writes) != 1:
            raise RuntimeError(f"Expected one video write into the cache, saw {len(writes)}")
        used, skip = writes[0], int(first)
        if future is not None and not bool((used[:, :, skip:] == future.to(used)[:, :, skip:]).all()):
            raise RuntimeError("LingBot-VA's cache was not written with the video it was given")
        if first and not bool((used[:, :, :1] == self.model.init_latent[:, :, :1].to(used)).all()):
            raise RuntimeError("The observed frame's latent changed")
        commands = as_numpy(self.adapter.postprocess_actions(result.actions)).astype(np.float64)
        if commands.shape != (self.chunks[min(chunk, 1)], 7):
            raise RuntimeError(f"Unexpected chunk {commands.shape}")
        return Run(commands, as_numpy(result.actions), kept["own"] if future is None else None, used)

    # --- memory ---
    def memory(self, copy=False):
        """What the model remembers of the episode so far, to go on from later (``recall``). Without ``copy`` it is
        the memory itself: only for switching between two episodes that go on side by side."""
        model, adapter = self.model, self.adapter
        take = (lambda cache: {key: value.clone() for key, value in cache.items()}) if copy else (lambda cache: cache)
        if copy and adapter._checkpoint is not None:
            raise RuntimeError("Copy the memory before the chunk is predicted, not after")
        return {"attention": [take(attn.attn_caches[model.cache_name]) for attn in model._cache_attentions()],
                "encoder": list(model.streaming_vae.feat_cache),
                "model": {key: getattr(model, key) for key in ("frame_st_id", "init_latent", "prompt_embeds",
                                                               "negative_prompt_embeds")},
                "adapter": {"_last_chunk": adapter._last_chunk, "_frames": list(adapter._frames),
                            "_in_episode": adapter._in_episode, "_checkpoint": adapter._checkpoint}}

    def recall(self, memory, copy=False):
        """Go on from a memory. With ``copy`` it stays as it is, to be used again."""
        model, adapter = self.model, self.adapter
        for attn, cache in zip(model._cache_attentions(), memory["attention"], strict=True):
            attn.attn_caches[model.cache_name] = {k: v.clone() for k, v in cache.items()} if copy else cache
        model.streaming_vae.feat_cache = list(memory["encoder"])
        for key, value in memory["model"].items():
            setattr(model, key, value)
        for key, value in memory["adapter"].items():
            setattr(adapter, key, list(value) if key == "_frames" else value)

    def write_down(self):
        """Put the frames seen since the last chunk, and that chunk, into the memory now instead of at the next call."""
        if self.adapter._frames:
            self.adapter.update(self.adapter._frames, self.adapter._last_chunk)
            self.adapter._frames = []

    def lived_through(self, seen, chunk, commands):
        """A chunk of a recorded episode, without its denoising: afterwards the model has the memory it would have if it
        had just predicted these commands. The frames that follow are handed over with ``saw``."""
        import torch

        config = self.model.config
        nothing = torch.zeros((1, 48, config.frame_chunk_size, self.model.latent_height, self.model.latent_width),
                              device=self.model.device, dtype=self.model.dtype)
        self.run(seen, 0, future=nothing, chunk=chunk, act=False)
        last = np.array(self.adapter._last_chunk)  # [7, frames, actions per frame]
        done = np.asarray(commands, last.dtype).reshape(-1, last.shape[2], 7).transpose(2, 0, 1)
        last[:, last.shape[1] - done.shape[1]:] = done  # the first frame of an episode has no actions of its own
        self.adapter._last_chunk = last

    @contextmanager
    def cache_writes(self):
        """The video latents that go into the cache as this chunk's future (timestep zero, flagged as predicted)."""
        writes = []

        def look(module, args, kwargs):
            if kwargs.get("action_mode") is False and kwargs.get("update_cache") == 1:
                if args[0]["timesteps"].count_nonzero():
                    raise RuntimeError("The video written into the cache is not clean")
                writes.append(args[0]["noisy_latents"][:1].detach().clone())

        handle = self.model.transformer.register_forward_pre_hook(look, with_kwargs=True)
        try:
            yield writes
        finally:
            handle.remove()

    def anchor(self, run):
        return run.used[:, :, :1]

    # --- video ---
    def tensors(self, cameras):
        count = len(cameras["agentview"])
        return [self.adapter.prepare_observation(observation({k: v[t] for k, v in cameras.items()}, {}, "")).image
                for t in range(count)]

    def encode(self, cameras):
        """A clip of 1 + 4n frames as one stream of its own: [1, C, 1 + n, h, w]."""
        import torch
        from wam_interp.models.lingbot_va.model_code.loading import WanVAEStreamingWrapper

        frames = self.tensors(cameras)
        if len(frames) % 4 != 1:
            raise ValueError("A clip needs 1 + 4n frames")
        with torch.inference_mode(), patch.object(self.model, "streaming_vae", self.stream(WanVAEStreamingWrapper)):
            parts = [self.model.encode_frames(frames[:1])]
            parts += [self.model.encode_frames(frames[i:i + 4]) for i in range(1, len(frames), 4)]
        return torch.cat(parts, 2)

    def stream(self, wrapper):
        return wrapper(self.model.vae)

    def chunk_of(self, latents, chunk):
        """The four latent frames a chunk reads from an encoded clip."""
        return latents[:, :, 4 * chunk:4 * chunk + 4]

    def encode_next(self, frames):
        """Latents of frame tensors as the ones that follow what the model has observed. Its encoder stays where it
        was (as e7_lingbot_validity.encode)."""
        import torch

        encoder = self.model.streaming_vae
        state = list(encoder.feat_cache)
        try:
            with torch.inference_mode():
                return self.model.encode_frames(frames)
        finally:
            encoder.feat_cache = state


class LingBotStream:
    """LingBot-VA's video encoder on a stream of its own. The encoder is causal: what it makes of the next frames depends
    on the ones before. A stream follows an episode as it looks in the edited scene, so the frames of a clip continue it
    without a jump. In the unedited scene it gives exactly what the model's own encoder would (as E7.14's render)."""

    def __init__(self, policy):
        from wam_interp.models.lingbot_va.model_code.loading import WanVAEStreamingWrapper

        self.model, self.encoder = policy.model, policy.stream(WanVAEStreamingWrapper)

    def follow(self, frames):
        """Latents of the next frames that really came."""
        import torch

        with torch.inference_mode(), patch.object(self.model, "streaming_vae", self.encoder):
            return self.model.encode_frames(frames)

    def ahead(self, frames):
        """Latents of frames that may come next. The stream stays where it is."""
        state = list(self.encoder.feat_cache)
        try:
            return self.follow(frames)
        finally:
            self.encoder.feat_cache = state


class LingBotDecoder:
    """Turns LingBot-VA's imagined latents into frames. The decoder is causal, so it first follows the latents of the
    frames observed so far (as e7_lingbot_validity.Decoder)."""

    def __init__(self, policy):
        self.model = policy.model
        self.vae, self.views = self.model.vae, len(self.model.config.obs_cam_keys)
        self.state, self.started = [None] * self.vae._cached_conv_counts["decoder"], False

    def follow(self, latents):
        self.decode(latents, keep=True)

    def decode(self, latents, keep=False):
        """[1, C, n, h, views * w] -> frame tensors [views, 3, H, W] as the encoder reads them, rounded to 8 bits: one
        for an episode's first latent, four for every other."""
        import torch
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        config = self.vae.config
        with torch.inference_mode():
            mean = torch.tensor(config.latents_mean, device=latents.device).view(1, -1, 1, 1, 1)
            std = torch.tensor(config.latents_std, device=latents.device).view(1, -1, 1, 1, 1)
            views = torch.cat(latents.chunk(self.views, dim=-1))
            hidden = self.vae.post_quant_conv((views.float() * std + mean).to(self.vae.dtype))
            state = self.state if keep else list(self.state)
            video = torch.cat([self.vae.decoder(hidden[:, :, i:i + 1], feat_cache=state, feat_idx=[0],
                                                first_chunk=i == 0 and not self.started)
                               for i in range(hidden.shape[2])], 2)
            self.started = self.started or keep
            video = unpatchify(video, config.patch_size).clamp(-1, 1).float()
            levels = ((video + 1.0) * 127.5).round()
            return list((levels / 255.0 * 2.0 - 1.0).unbind(2))


class OpenWAM:
    """OpenWAM: video and 32 actions are denoised together in ten steps, and the actions read the video while it is
    still noisy. A given video is therefore mixed with the call's own starting noise at every step, at the noise level
    the model expects there."""

    name, form, chunks = "openwam", "256", (32,)

    def __init__(self, checkpoint, device="cuda"):
        from wam_interp.models.openwam.libero_adapter import OpenWAMLiberoAdapter
        from wam_interp.models.openwam.loader import load_openwam

        self.setup(OpenWAMLiberoAdapter(load_openwam(checkpoint, device=device)))

    def setup(self, adapter):
        self.adapter, self.arch = adapter, adapter.architecture
        self.backbone = self.arch.video_backbone

    def observe(self, cameras, state, instruction):
        return self.adapter.prepare_observation(observation(cameras, state, instruction))

    def run(self, prepared, seed, future=None, replay=None, imagined=None):
        """future: a clean video [1, C, 3, h, w] shown at every step; replay: the ``used`` states of an earlier run,
        put back as they were; imagined: the same, but the observed frame stays this call's own."""
        import functools

        import torch
        from wam_interp.types import InferenceRequest

        options = dict(self.adapter.inference_defaults(), seed=int(seed))
        request = InferenceRequest(prepared, action_horizon=32, **options)
        forward, generate = self.arch.forward, self.arch.generate
        trace = SimpleNamespace(sigmas=None, noise=None, own=[], used=[], final=None)

        @functools.wraps(generate)
        def generate_with(*args, **kwargs):
            schedule = kwargs["schedule"] if "schedule" in kwargs else args[0]
            trace.sigmas = [video / float(self.arch.video_scheduler.num_train_timesteps) for video, _ in schedule]
            return generate(*args, **kwargs)

        @functools.wraps(forward)
        def forward_with(*args, **kwargs):
            step, latents = len(trace.used), kwargs["latents"]
            sigma = trace.sigmas[step]
            trace.own.append(latents.detach().clone())
            if step == 0:
                if abs(sigma - 1.0) > 0.002:
                    raise RuntimeError(f"The first step's noise level is {sigma}, not 1")
                trace.noise = latents[:, :, 1:].detach().float()
            if replay is not None:
                shown = replay[step].to(latents)
            elif imagined is not None:
                shown = torch.cat((latents[:, :, :1], imagined[step][:, :, 1:].to(latents)), 2)
            elif future is not None:
                mixed = (1.0 - sigma) * future[:, :, 1:].to(latents.device).float() + sigma * trace.noise
                shown = torch.cat((latents[:, :, :1], mixed.to(latents.dtype)), 2)
            else:
                shown = latents
            if shown.shape != latents.shape or not torch.isfinite(shown).all():
                raise ValueError("The video put in does not fit the model")
            kwargs["latents"] = shown
            trace.used.append(shown.detach().clone())
            out = forward(*args, **kwargs)
            trace.final = shown + out[0] * (trace.sigmas[step + 1] - sigma)
            return out

        with patch.object(self.arch, "forward", forward_with), patch.object(self.arch, "generate", generate_with):
            result = self.adapter.predict_action(request)
        steps = len(trace.sigmas) - 1
        if len(trace.used) != steps:
            raise RuntimeError(f"{len(trace.used)} joint steps ran, the schedule has {steps}")
        final = trace.final.clone()
        final[:, :, :1] = trace.own[0][:, :, :1]
        self.final = final  # the clean video at the end of the last call, for decoding the model's own future
        commands = as_numpy(self.adapter.postprocess_actions(result.actions)).astype(np.float64).reshape(-1, 7)
        return Run(commands, as_numpy(result.actions), trace.own, trace.used)

    def anchor(self, run):
        return run.used[0][:, :, :1]

    def imagined(self, run):
        """The clean video of the last call, which must have been one without a given video."""
        return self.final

    # --- video ---
    def encode_tensors(self, frames):
        import torch
        from wam_interp.models.openwam.model_code.model.video_backbone.wan import encode

        video = torch.stack(frames, 1)[None].to(device=self.backbone.device, dtype=self.backbone.dtype)
        with torch.inference_mode():
            return encode.encode_video(video, vae=self.backbone.vae, encoder=self.backbone.video_encoder).clone()

    def composites(self, cameras, state):
        return [self.adapter.prepare_observation(observation({k: v[t] for k, v in cameras.items()}, state, "")).image
                for t in range(len(cameras["agentview"]))]

    def encode(self, cameras):
        still = {"eef_position": np.zeros(3), "eef_quaternion": np.array([0.0, 0.0, 0.0, 1.0]),
                 "gripper_position": np.zeros(2)}  # only the images are used
        return self.encode_tensors(self.composites(cameras, still))

    def own_encoded(self, cameras, state, index=None):
        """The video the last call imagined, decoded, its frames picked by ``index`` (None: as they are) and encoded
        again. Frame zero is the observation."""
        import torch
        from wam_interp.models.openwam.model_code.model.video_backbone.wan import encode

        with torch.inference_mode():
            video = encode.decode_latents(self.final, vae=self.backbone.vae, encoder=self.backbone.video_encoder,
                                          device=self.backbone.device, tiled=False)
        levels = ((video[0].float().clamp(-1, 1) + 1.0) * 127.5).round().cpu()
        frames = list((levels / 127.5 - 1.0).unbind(1))  # as the adapter scales its composites
        frames[0] = self.composites({key: value[None] for key, value in cameras.items()}, state)[0]
        return self.encode_tensors(frames if index is None else [frames[i] for i in index])


MODELS = {"fastwam": FastWAM, "lingbot_va": LingBotVA, "openwam": OpenWAM}


def load(name, weights):
    """Load a policy from the downloaded weights folder."""
    with turn_to_load():
        if os.environ.get("E1E3_TINY"):  # rehearsal without weights: tiny random models (tests/tiny.py)
            import tiny

            return tiny.build(name)
        return load_weights(name, weights)


def load_weights(name, weights):
    weights = Path(weights)
    if name == "fastwam":
        folder = weights / "fastwam"
        return FastWAM(folder / "libero_optional_idm_2cam224.pt",
                       folder / "libero_optional_idm_2cam224_dataset_stats.json")
    if name == "lingbot_va":
        return LingBotVA(weights / "lingbot_va")
    if name == "openwam":
        return OpenWAM(weights / "openwam")
    raise ValueError(name)
