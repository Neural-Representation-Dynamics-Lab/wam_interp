"""Explicit control of the imagined future that Faster-WAM's action expert reads.

``FutureRunner.run`` re-runs ``JointWAM.infer_action_one_pass_future_cache``
from the model's own components (prompt encoder, VAE, ``pre_dit``,
``prefill_video_cache``, ``_predict_action_noise_with_cache``) so each input of
the video pass can be set separately:

* the video-noise seed (the action-noise seed stays the call's ``seed``);
* the instruction and proprio the video expert sees;
* how many of the model's own video denoising steps run before the cache pass;
* a clean future (e.g. real frames from the simulator) noised to level sigma;
* averaging the cache over several video seeds;
* a per-denoising-step cache and the action attention masks.

With every option at its default the result is bit-identical to the native
method; ``matches_native`` checks that at run time. The vendored model code is
not modified. The one-step clean estimate of the video the cache pass sees
(``x0 = x_sigma - sigma * v``, flow matching with target ``noise - x0``) can be
returned and decoded with the VAE.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from wam_interp.models.fasterwam.kv_cache import average_caches, retime_cache, validate_compatible


@dataclass(frozen=True)
class VideoSource:
    """What the video expert is given for the cache pass."""

    seed: int | None = None                  # future-noise seed; None = the action seed (native)
    prompt: str | None = None                # instruction for the video expert; None = the action prompt
    proprio: Any = None                      # proprio for the video expert; None = the action proprio
    denoise_steps: int = 0                   # the model's own video denoising steps before the cache pass
    future_x0: Any = None                    # clean future latents [1, C, F-1, h, w] to inject
    sigma: float | None = None               # noise level for future_x0 (1 = pure noise = native)
    average_seeds: tuple[int, ...] = ()      # mean cache over these video seeds (overrides seed)
    hide_present: bool = False               # future tokens cannot attend to the current-frame tokens (video expert)


@dataclass
class FutureOutput:
    actions: Any                 # [T, D] float32 CPU tensor (normalized)
    cache: list                  # cache from the video pass
    used: list                   # cache given to the action path at step 0
    video_seq_len: int
    tokens_per_frame: int
    x0: Any = None               # [1, C, F, h, w] float32 CPU one-step clean estimate (want_x0)
    attention: dict = field(default_factory=dict)   # condition layer -> [heads, S_video + S_action]


def prefill_with_output(mot, *, video_tokens, video_freqs, video_t_mod, video_context_payload,
                        video_attention_mask):
    """``SparseMoT.prefill_video_cache`` that also returns the final video tokens.

    Same loop and calls as the vendored method (interval-weighted K/V fusion);
    the returned cache is checked against it in the tests.
    """
    if getattr(mot, "video_kv_fusion", None) is None:
        raise ValueError("prefill_with_output supports only fused (interval_weighted_sum) caches")
    expert = mot.mixtures["video"]
    x = video_tokens
    cache: list = [None] * mot.num_layers
    interval: list = []
    for layer_idx in range(mot.num_layers):
        block = expert.blocks[layer_idx]
        q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, checkpoint = mot._build_expert_attention_io(
            expert=expert, block=block, x=x, freqs=video_freqs, t_mod=video_t_mod)
        interval.append({"k": k, "v": v})
        mixed = mot._mixed_attention_with_num_heads(q_cat=q, k_cat=k, v_cat=v, attention_mask=video_attention_mask,
                                                    num_heads=mot.num_heads)
        x = mot._apply_post_with_optional_checkpoint(
            block=block, residual_x=residual_x, gate_msa=gate_msa, shift_mlp=shift_mlp, scale_mlp=scale_mlp,
            gate_mlp=gate_mlp, use_gradient_checkpointing=checkpoint, mixed_slice=mixed,
            context_payload=video_context_payload)
        if layer_idx in mot.condition_layer_set:
            cache[layer_idx] = mot._fuse_video_kv(layer_idx, interval)
            interval = []
    return cache, x


@contextmanager
def probe_action_attention(mot, condition_layers: Sequence[int], sink: dict):
    """Record action-query attention probabilities at condition layers.

    Adds, per condition layer, the mean over action queries of
    ``softmax(q k^T / sqrt(d))`` (masked like the model) to ``sink[layer]`` as a
    [heads, S_keys] float64 array, and counts calls in ``sink["_n"][layer]``.
    The model's own attention output is computed by the original method.
    """
    import torch

    if "_mixed_attention_with_num_heads" in vars(mot):
        raise RuntimeError("attention probe already active")
    original = mot._mixed_attention_with_num_heads
    layers = list(condition_layers)
    state = {"i": 0}
    sink.setdefault("_n", {})

    def probe(*, q_cat, k_cat, v_cat, attention_mask, num_heads):
        if k_cat.shape[1] > q_cat.shape[1]:   # condition layer: video keys + action keys
            layer = layers[state["i"] % len(layers)]
            state["i"] += 1
            heads = int(num_heads)
            q = q_cat.float().reshape(q_cat.shape[0], q_cat.shape[1], heads, -1).transpose(1, 2)
            k = k_cat.float().reshape(k_cat.shape[0], k_cat.shape[1], heads, -1).transpose(1, 2)
            logits = q @ k.transpose(-1, -2) / float(q.shape[-1]) ** 0.5
            if attention_mask is not None:
                logits = logits.masked_fill(~attention_mask.to(device=logits.device, dtype=torch.bool), float("-inf"))
            probs = torch.softmax(logits, dim=-1).mean(dim=2)[0]    # [heads, S_keys]
            value = probs.double().cpu().numpy()
            sink[layer] = sink.get(layer, 0) + value
            sink["_n"][layer] = sink["_n"].get(layer, 0) + 1
        return original(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask, num_heads=num_heads)

    mot._mixed_attention_with_num_heads = probe
    try:
        yield
    finally:
        vars(mot).pop("_mixed_attention_with_num_heads", None)


class FutureRunner:
    def __init__(self, model, *, action_horizon: int = 32, num_video_frames: int = 9, num_inference_steps: int = 10,
                 rand_device: str = "cpu", sigma_shift: float | None = None):
        from wam_interp.models.fastwam.adapter import FASTWAM_PROMPT_TEMPLATE

        self.model = model
        self.template = FASTWAM_PROMPT_TEMPLATE
        self.action_horizon = int(action_horizon)
        self.num_video_frames = int(num_video_frames)
        self.num_inference_steps = int(num_inference_steps)
        self.rand_device = rand_device
        self.sigma_shift = sigma_shift
        self.condition_layers = tuple(int(i) for i in model.mot.condition_layers)
        self.num_heads = int(model.mot.num_heads)
        self.calls = 0
        self._prompt_cache: dict[str, tuple] = {}

    # -- inputs -------------------------------------------------------------

    @property
    def device(self):
        return self.model.device

    @property
    def dtype(self):
        return self.model.torch_dtype

    def _prompt(self, text: str):
        if text not in self._prompt_cache:
            self._prompt_cache[text] = self.model.encode_prompt(self.template.format(task=text))
        return self._prompt_cache[text]

    def context(self, prompt: str, proprio):
        context, mask = self._prompt(prompt)
        if proprio is not None:
            proprio = proprio.unsqueeze(0) if proprio.ndim == 1 else proprio
            proprio = proprio.to(device=self.device, dtype=self.dtype)
            context, mask = self.model._append_proprio_to_context(context=context, context_mask=mask, proprio=proprio)
        return context, mask

    def _image(self, prepared):
        image = prepared.image
        image = image.unsqueeze(0) if image.ndim == 3 else image
        return image.to(device=self.device, dtype=self.dtype)

    def first_frame_latents(self, prepared):
        return self.model._encode_input_image_latents_tensor(input_image=self._image(prepared), tiled=False)

    def _noise(self, shape, seed: int):
        import torch

        generator = torch.Generator(device=self.rand_device).manual_seed(int(seed))
        return torch.randn(shape, generator=generator, device=self.rand_device, dtype=torch.float32)

    def latent_shape(self, prepared, num_video_frames: int | None = None):
        frames = num_video_frames or self.num_video_frames
        vae = self.model.vae
        _, _, height, width = self._image(prepared).shape
        return (1, vae.model.z_dim, (frames - 1) // vae.temporal_downsample_factor + 1,
                height // vae.upsampling_factor, width // vae.upsampling_factor)

    # -- video pass ---------------------------------------------------------

    def _video_step(self, latents, timestep, context, mask, *, want_output: bool, hide_present: bool):
        m = self.model
        fuse = bool(getattr(m.video_expert, "fuse_vae_embedding_in_latents", False))
        pre = m.video_expert.pre_dit(x=latents, timestep=timestep, context=context, context_mask=mask,
                                     action=None, fuse_vae_embedding_in_latents=fuse)
        seq_len, per_frame = int(pre["tokens"].shape[1]), int(pre["meta"]["tokens_per_frame"])
        video_mask = m._build_video_attention_mask(video_seq_len=seq_len, video_tokens_per_frame=per_frame,
                                                   device=pre["tokens"].device)
        if hide_present:                       # bool [query, key], True = may attend
            video_mask = video_mask.clone()
            video_mask[per_frame:, :per_frame] = False
        kwargs = dict(video_tokens=pre["tokens"], video_freqs=pre["freqs"], video_t_mod=pre["t_mod"],
                      video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
                      video_attention_mask=video_mask)
        if want_output:
            cache, x = prefill_with_output(m.mot, **kwargs)
            velocity = m.video_expert.post_dit(x, pre)
        else:
            cache, velocity = m.mot.prefill_video_cache(**kwargs), None
        return cache, velocity, seq_len, per_frame

    def video(self, prepared, source: VideoSource = VideoSource(), *, action_seed: int, default_prompt: str | None = None,
              default_proprio=None, num_inference_steps: int | None = None, num_video_frames: int | None = None,
              want_x0: bool = False) -> dict:
        """Run the cache pass; returns cache, sequence sizes and (optionally) the one-step x0 estimate."""
        import torch

        with torch.inference_mode():
            return self._video(prepared, source, action_seed=action_seed, default_prompt=default_prompt,
                               default_proprio=default_proprio, num_inference_steps=num_inference_steps,
                               num_video_frames=num_video_frames, want_x0=want_x0)

    def _video(self, prepared, source, *, action_seed, default_prompt, default_proprio, num_inference_steps,
               num_video_frames, want_x0):
        import torch

        m = self.model
        steps = num_inference_steps or self.num_inference_steps
        prompt = source.prompt if source.prompt is not None else (
            default_prompt if default_prompt is not None else prepared.prompt)
        proprio = source.proprio if source.proprio is not None else (
            default_proprio if default_proprio is not None else prepared.proprio)
        context, mask = self.context(prompt, proprio)
        shape = self.latent_shape(prepared, num_video_frames)
        first = self.first_frame_latents(prepared)
        schedule, deltas = m.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=steps, device=self.device, dtype=self.dtype, shift_override=self.sigma_shift)
        if source.future_x0 is not None and source.denoise_steps:
            raise ValueError("future_x0 and denoise_steps cannot be combined")
        if not 0 <= source.denoise_steps < steps:
            raise ValueError(f"denoise_steps must be in [0, {steps})")
        seeds = tuple(source.average_seeds) or (int(action_seed if source.seed is None else source.seed),)
        caches, x0 = [], None
        for seed in seeds:
            noise = self._noise(shape, seed)
            latents = noise.to(device=self.device, dtype=self.dtype)
            latents[:, :, 0:1] = first.clone()
            if source.future_x0 is not None:
                if source.sigma is None:
                    raise ValueError("future_x0 needs sigma")
                sigma = float(source.sigma)
                clean = source.future_x0.to(device=self.device, dtype=torch.float32)
                if tuple(clean.shape) != (shape[0], shape[1], shape[2] - 1, shape[3], shape[4]):
                    raise ValueError(f"future_x0 shape {tuple(clean.shape)} does not match future latents {shape}")
                mixed = (1.0 - sigma) * clean + sigma * noise[:, :, 1:].to(self.device)
                latents[:, :, 1:] = mixed.to(self.dtype)
                timestep = torch.full((1,), sigma * float(m.infer_video_scheduler.num_train_timesteps),
                                      dtype=torch.float32, device=self.device).to(self.dtype)
            else:
                for index in range(source.denoise_steps):
                    _, velocity, _, _ = self._video_step(latents, schedule[index].unsqueeze(0).to(self.dtype),
                                                         context, mask, want_output=True,
                                                         hide_present=source.hide_present)
                    latents = m.infer_video_scheduler.step(velocity, deltas[index], latents)
                    latents[:, :, 0:1] = first.clone()
                timestep = schedule[source.denoise_steps].unsqueeze(0).to(dtype=self.dtype, device=self.device)
            cache, velocity, seq_len, per_frame = self._video_step(latents, timestep, context, mask,
                                                                    want_output=want_x0 and x0 is None,
                                                                    hide_present=source.hide_present)
            if velocity is not None:
                sigma_t = float(timestep.float()) / float(m.infer_video_scheduler.num_train_timesteps)
                estimate = latents.float() - sigma_t * velocity.float()
                estimate[:, :, 0:1] = first.float()
                x0 = estimate.cpu()
            caches.append(cache)
        cache = caches[0] if len(caches) == 1 else average_caches(caches)
        return {"cache": cache, "video_seq_len": seq_len, "tokens_per_frame": per_frame, "x0": x0}

    # -- full inference -----------------------------------------------------

    def run(self, prepared, *, seed: int, source: VideoSource = VideoSource(), prompt: str | None = None,
            proprio=None, cache_transform: Callable[[list], list] | None = None,
            step_transform: Callable[[int, list], list] | None = None,
            mask_transform: Callable[[list, int], list] | None = None, cache_override: list | None = None,
            num_inference_steps: int | None = None, num_video_frames: int | None = None,
            probe_attention: bool = False, want_x0: bool = False) -> FutureOutput:
        import torch

        m = self.model
        m.eval()
        steps = num_inference_steps or self.num_inference_steps
        frames = num_video_frames or self.num_video_frames
        action_prompt = prepared.prompt if prompt is None else prompt
        action_proprio = prepared.proprio if proprio is None else proprio
        with torch.inference_mode():
            context, mask = self.context(action_prompt, action_proprio)
            if cache_override is not None:
                cache = cache_override
                seq_len = int(next(e for e in cache if e is not None)["k"].shape[1])
                per_frame = seq_len // self.latent_shape(prepared, frames)[2]
                x0 = None
            else:
                info = self.video(prepared, source, action_seed=seed, default_prompt=action_prompt,
                                  default_proprio=action_proprio, num_inference_steps=steps, num_video_frames=frames,
                                  want_x0=want_x0)
                cache, seq_len, per_frame, x0 = info["cache"], info["video_seq_len"], info["tokens_per_frame"], info["x0"]
            used = cache_transform(cache) if cache_transform is not None else cache
            validate_compatible(cache, used)
            masks = m._build_mot_attention_masks(video_seq_len=seq_len, action_seq_len=self.action_horizon,
                                                 video_tokens_per_frame=per_frame, device=self.device)
            if mask_transform is not None:
                masks = mask_transform(masks, seq_len)
            latents = self._noise((1, self.action_horizon, m.action_expert.action_dim), seed).to(
                device=self.device, dtype=self.dtype)
            schedule, deltas = m.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=steps, device=self.device, dtype=latents.dtype, shift_override=self.sigma_shift)
            sink: dict = {}
            probe = probe_action_attention(m.mot, self.condition_layers, sink) if probe_attention else _null()
            with probe:
                for index, (t, delta) in enumerate(zip(schedule, deltas)):
                    step_cache = used if step_transform is None else step_transform(index, used)
                    if step_cache is not used:
                        validate_compatible(cache, step_cache)
                    pred = m._predict_action_noise_with_cache(
                        latents_action=latents, timestep_action=t.unsqueeze(0).to(dtype=latents.dtype, device=self.device),
                        context=context, context_mask=mask, video_kv_cache=step_cache, attention_mask=masks,
                        video_seq_len=seq_len)
                    latents = m.infer_action_scheduler.step(pred, delta, latents)
        self.calls += 1
        attention = {layer: (sink[layer] / sink["_n"][layer]).astype(np.float32)
                     for layer in self.condition_layers if layer in sink}
        return FutureOutput(actions=latents[0].detach().to(device="cpu", dtype=torch.float32), cache=cache, used=used,
                            video_seq_len=seq_len, tokens_per_frame=per_frame, x0=x0, attention=attention)

    def native(self, prepared, *, seed: int, prompt: str | None = None, condition: str = "one_pass_future_cache"):
        """Actions from the model's own inference method (the reference for ``matches_native``)."""
        import torch

        method = {"one_pass_future_cache": self.model.infer_action_one_pass_future_cache,
                  "joint_rollout": self.model.infer_action}[condition]
        with torch.inference_mode():
            out = method(prompt=self.template.format(task=prepared.prompt if prompt is None else prompt),
                         input_image=self._image(prepared), proprio=prepared.proprio,
                         action_horizon=self.action_horizon, num_video_frames=self.num_video_frames,
                         num_inference_steps=self.num_inference_steps, seed=int(seed), rand_device=self.rand_device,
                         sigma_shift=self.sigma_shift)
        self.calls += 1
        return out["action"]

    # -- video generation and the VAE ---------------------------------------

    def generate_video(self, prepared, *, seed: int, prompt: str | None = None):
        """Fully denoised video latents (all schedule steps), as the joint rollout would produce."""
        import torch

        m = self.model
        with torch.inference_mode():
            context, mask = self.context(prepared.prompt if prompt is None else prompt, prepared.proprio)
            first = self.first_frame_latents(prepared)
            latents = self._noise(self.latent_shape(prepared), seed).to(device=self.device, dtype=self.dtype)
            latents[:, :, 0:1] = first.clone()
            schedule, deltas = m.infer_video_scheduler.build_inference_schedule(
                num_inference_steps=self.num_inference_steps, device=self.device, dtype=self.dtype,
                shift_override=self.sigma_shift)
            for t, delta in zip(schedule, deltas):
                _, velocity, _, _ = self._video_step(latents, t.unsqueeze(0).to(self.dtype), context, mask,
                                                     want_output=True, hide_present=False)
                latents = m.infer_video_scheduler.step(velocity, delta, latents)
                latents[:, :, 0:1] = first.clone()
        self.calls += 1
        return latents.float().cpu()

    def encode_frames(self, frames: np.ndarray):
        """uint8 [T, H, W, 3] model-resolution frames -> VAE latents [1, C, F, h, w] float32 CPU."""
        import torch

        video = torch.as_tensor(np.ascontiguousarray(frames)).permute(3, 0, 1, 2).unsqueeze(0)
        video = video.to(device=self.device, dtype=self.dtype) * (2.0 / 255.0) - 1.0
        with torch.inference_mode():
            latents = self.model.vae.encode(video, device=self.device)
        return latents.float().cpu()

    def decode(self, latents) -> np.ndarray:
        """Latents [1, C, F, h, w] -> uint8 frames [T, H, W, 3]."""
        import torch

        with torch.inference_mode():
            video = self.model.vae.decode(latents.to(device=self.device, dtype=self.dtype), device=self.device)
        video = video[0].float().clamp(-1, 1)
        return ((video + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()

    # -- cache edits that need model constants -------------------------------

    def retime(self, cache: list, assign: dict, *, tokens_per_frame: int, layers: Sequence[int] | None = None) -> list:
        temporal = self.model.video_expert.freqs[0]
        return retime_cache(cache, assign, temporal_freqs=temporal, temporal_dims=int(temporal.shape[1]),
                            first_frame_tokens=tokens_per_frame, num_heads=self.num_heads, layers=layers)


def rgb_to_image(rgb: np.ndarray, like):
    """uint8 [H, W, 3] model-layout frame -> model image in [-1, 1] with ``like``'s shape, device and dtype."""
    import torch

    image = torch.as_tensor(np.ascontiguousarray(rgb)).permute(2, 0, 1)            # [3, H, W]
    return (image.to(device=like.device, dtype=like.dtype) * (2.0 / 255.0) - 1.0).reshape(like.shape)


@contextmanager
def _null():
    yield


# Named time edits of the latent frames (0 = current observation, 1 and 2 = imagined future).
# ``(src, phase)``: slot gets frame ``src``'s content with frame ``phase``'s temporal RoPE.
RETIME = {
    "rerope_identity": {1: (1, 1), 2: (2, 2)},           # numerical floor of the rotation arithmetic
    "slot_permute": {1: (2, 2), 2: (1, 1)},              # move tokens between slots, phases kept: a no-op
    "swap12": {1: (1, 2), 2: (2, 1)},                    # future frames trade time labels (order reversed)
    "dup1": {2: (1, 2)},                                 # frame 2 replaced by frame 1's content: no progress
    "dup2": {1: (2, 1)},                                 # frame 1 replaced by frame 2's content: skip ahead
    "collapse_t1": {2: (2, 1)},                          # both future frames labelled time 1
    "collapse_t2": {1: (1, 2)},                          # both future frames labelled time 2
    "shift_plus1": {1: (1, 2), 2: (2, 3)},               # future pushed one frame later (time 3 never trained)
    "swap01": {0: (0, 1), 1: (1, 0)},                    # current frame and first future frame trade labels
}


def motion_stats(decoded: np.ndarray | None, prefix_steps: int) -> dict:
    """Mean commanded translation / rotation magnitude and gripper closing over the executed prefix."""
    if decoded is None:
        return {}
    d = np.asarray(decoded, dtype=np.float64)[:prefix_steps]
    return {"pos_speed": float(np.linalg.norm(d[:, :3], axis=1).mean()),
            "rot_speed": float(np.linalg.norm(d[:, 3:6], axis=1).mean()),
            "gripper_close_frac": float((d[:, 6] > 0).mean())}
