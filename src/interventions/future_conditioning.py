"""Inference-time ablations of Faster-WAM's future conditioning (Roadmap E7).

The action expert attends to a fused K/V cache over [current frame, future latent frames] at the
condition layers. A mask sets the action rows of those layers' attention masks to False for the
chosen key columns, so those tokens get no attention weight; zeroing their K would still leave them a
logit of 0 and a share of the weight. A partial mask, ``<mask>_<percent>``, removes that share of one
frame's positions. The subset is fixed, nested across percentages and the same within frames 0 and 1,
so ``current_mask_50`` and ``future1_mask_50`` remove matching positions.
``resample`` keeps the current frame and swaps in the future K/V built from other future noise.

Fast-WAM's IDM path has the same three latent frames, but one joint mask serves every layer and the
action rows see all of the video, so its masks drop the keys from the action rows of that mask.

Long-WAM and LingBot-VA have no trained path without the future. There ``future_mask`` hides the generated
frames from the action tokens and ``past_mask`` hides as many tokens of the frames observed last. With a share,
``future_mask_90`` and ``past_mask_90`` hide that percentage of every one of those frames: the same positions in
each frame and under both masks, nested across percentages.

OpenWAM observes a single frame, so it has no past to hide. Its control is ``current_mask``, which hides that frame,
or the same share of it as ``future_mask`` hides of every generated one.
"""

import re
from dataclasses import replace
from typing import Any

import torch

FULL_MASKS = {"future_mask": (1, 3), "current_mask": (0, 1), "future1_mask": (1, 2), "future2_mask": (2, 3)}
PARTIAL_PERCENTS = (25, 50, 75, 90, 95)
PARTIAL_MASKS = tuple(f"{name}_{p}" for name in ("current_mask", "future1_mask") for p in PARTIAL_PERCENTS)
MASKS = (*FULL_MASKS, *PARTIAL_MASKS)
CONDITIONS = ("normal", *MASKS, "resample")


def split_share(condition: str, model: str = "this model", masks: tuple[str, ...] = ("future_mask", "past_mask")):
    """Mask and percentage of a condition with a share: ``future_mask_90`` is ("future_mask", 90), and a mask
    without a share hides 100%. ``masks`` are the ones the model has."""
    match = re.fullmatch(rf"({'|'.join(masks)})(?:_([1-9]\d?))?", condition)
    if match is None:
        raise ValueError(f"{model} has no {condition!r} condition")
    return match[1], int(match[2] or 100)


def share_positions(percent: int, frame: int, subset_seed: int = 0):
    """Sorted positions that a share of a latent frame with ``frame`` tokens covers, nested across percentages."""
    count = int(percent * frame / 100 + 0.5)
    return torch.randperm(frame, generator=torch.Generator().manual_seed(subset_seed))[:count].sort().values


def mask_columns(condition: str, frame: int, subset_seed: int = 0):
    """Key columns ``condition`` removes when a latent frame has ``frame`` tokens.

    A slice for whole frames, sorted indices for a partial mask, None for a condition that masks nothing.
    """
    if condition in FULL_MASKS:
        first, last = FULL_MASKS[condition]
        return slice(first * frame, last * frame)
    if condition not in PARTIAL_MASKS:
        return None
    name, _, percent = condition.rpartition("_")
    return FULL_MASKS[name][0] * frame + share_positions(int(percent), frame, subset_seed)


class FasterWAMFutureAblation:
    """Patches one Faster-WAM model in place; ``condition`` applies to every later prediction."""

    def __init__(self, model: Any, latent_frames: int, subset_seed: int = 0):
        if latent_frames != 3:
            raise ValueError(f"Masks assume one current and two future latent frames, got {latent_frames} frames")
        self.mot = model.mot
        self.latent_frames = latent_frames
        self.subset_seed = subset_seed
        self.condition = "normal"
        self.donor_future = None
        self.last_cache = None
        self._forward_action = self.mot.forward_action_with_video_cache
        self._prefill = self.mot.prefill_video_cache
        self.mot.forward_action_with_video_cache = self.forward_action
        self.mot.prefill_video_cache = self.prefill

    def columns(self, condition: str, video_seq_len: int):
        return mask_columns(condition, video_seq_len // self.latent_frames, self.subset_seed)

    def forward_action(self, **kwargs):
        video_seq_len = kwargs["video_seq_len"]
        columns = self.columns(self.condition, video_seq_len)
        if columns is not None:
            total = video_seq_len + kwargs["action_tokens"].shape[1]
            masks = self.mot._resolve_attention_masks(kwargs["attention_mask"], expected_seq_len=total)
            for layer in self.mot.condition_layer_set:
                masks[layer] = masks[layer].clone()
                index = columns if isinstance(columns, slice) else columns.to(masks[layer].device)
                masks[layer][video_seq_len:, index] = False
            kwargs["attention_mask"] = masks
        return self._forward_action(**kwargs)

    def current_len(self, cache):
        return next(layer for layer in cache if layer is not None)["k"].shape[1] // self.latent_frames

    def future(self, cache):
        """Future positions of each cached layer (None where the layer holds no K/V)."""
        first = self.current_len(cache)
        return [None if layer is None else {"k": layer["k"][:, first:], "v": layer["v"][:, first:]}
                for layer in cache]

    def prefill(self, *args, **kwargs):
        cache = self._prefill(*args, **kwargs)
        self.last_cache = cache
        if self.condition != "resample":
            return cache
        if self.donor_future is None:
            raise RuntimeError("resample needs donor_future from an earlier pass")
        first = self.current_len(cache)
        return [layer if layer is None else
                {**layer, "k": torch.cat([layer["k"][:, :first], donor["k"].to(layer["k"])], dim=1),
                 "v": torch.cat([layer["v"][:, :first], donor["v"].to(layer["v"])], dim=1)}
                for layer, donor in zip(cache, self.donor_future)]


class FastWAMFutureAblation:
    """Patches one Fast-WAM IDM model in place; ``condition`` is ``normal`` or a mask.

    Only the action rows of the joint mask change, so the video rows and the video K/V cache stay as
    generated. A mask on the first_frame path, which has no future frames, is an error.
    """

    def __init__(self, model: Any, subset_seed: int = 0):
        self.subset_seed = subset_seed
        self.condition = "normal"
        self._build = model._build_mot_attention_mask
        model._build_mot_attention_mask = self.build

    def build(self, video_seq_len, action_seq_len, video_tokens_per_frame, device):
        mask = self._build(video_seq_len=video_seq_len, action_seq_len=action_seq_len,
                           video_tokens_per_frame=video_tokens_per_frame, device=device)
        if self.condition == "normal":
            return mask
        columns = mask_columns(self.condition, video_tokens_per_frame, self.subset_seed)
        if columns is None:
            raise ValueError(f"Fast-WAM has no {self.condition!r} condition")
        if video_seq_len != 3 * video_tokens_per_frame:
            raise ValueError("Masks assume one current and two future latent frames, got "
                             f"{video_seq_len} video tokens at {video_tokens_per_frame} per frame")
        mask[video_seq_len:, columns if isinstance(columns, slice) else columns.to(device)] = False
        return mask


class LongWAMFutureAblation:
    """Patches one Long-WAM IDM model in place; ``condition`` is ``normal`` or a mask of split_share.

    The action rows of the joint mask lose the imagined frames, or as many of the most recent history frames.
    The video rows stay, so the history and the imagined frames are computed as in a normal call.
    """

    def __init__(self, model: Any, subset_seed: int = 0):
        self.model = model
        self.subset_seed = subset_seed
        self.condition = "normal"
        self._build = model._build_mot_attention_mask
        model._build_mot_attention_mask = self.build

    def build(self, **kwargs):
        mask = self._build(**kwargs)
        if self.condition == "normal":
            return mask
        name, percent = split_share(self.condition, "Long-WAM")
        frame, video = kwargs["video_tokens_per_frame"], kwargs["video_seq_len"]
        history, future = int(self.model.num_clean_frames), int(kwargs.get("num_imagine_frames", 0))
        if not 0 < future <= history or video != (history + future) * frame:
            raise ValueError(f"Masks assume {history} history and at least one imagined latent frame, got "
                             f"{future} imagined frames and {video} video tokens at {frame} per frame")
        first = history if name == "future_mask" else history - future
        frames = torch.arange(first, first + future)[:, None] * frame
        mask[video:, (frames + share_positions(percent, frame, self.subset_seed)).flatten().to(mask.device)] = False
        return mask


class LingBotVAFutureAblation:
    """Patches one LingBot-VA runtime in place; ``condition`` is ``normal`` or a mask of split_share.

    The action tokens attend to every valid entry of the K/V cache. A mask leaves the cache as it is and drops
    entries from what the action passes of a chunk read: the chunk's predicted video, or the video chunk observed
    last. An episode's first chunk has no observed chunk and its predicted video starts with the observation's
    latent frame, so there ``future_mask`` keeps that frame and ``past_mask`` drops only it.
    """

    def __init__(self, model: Any, subset_seed: int = 0):
        self.model = model
        self.subset_seed = subset_seed
        self.condition = "normal"
        self._forward = model.transformer.forward
        model.transformer.forward = self.forward

    def hidden(self, cache):
        """Cache slots the condition hides. Called before a pass writes its action tokens, when the predicted
        entries are the chunk's video; slots are handed out in ascending order, so they are in token order, one
        latent frame after the other."""
        name, percent = split_share(self.condition, "LingBot-VA")
        video = (cache["mask"] & cache["is_pred"]).nonzero().squeeze(-1)
        chunk_id = cache["id"][video].unique()
        if not video.numel() or video.numel() % self.model.config.frame_chunk_size or chunk_id.numel() != 1:
            raise RuntimeError("The cache does not hold one predicted video chunk")
        frame = video.numel() // self.model.config.frame_chunk_size
        if self.model.frame_st_id == 0:
            hidden = video[frame:] if name == "future_mask" else video[:frame]
        elif name == "future_mask":
            hidden = video
        else:
            # Entries are written as observed video, executed actions, predicted video, so ids step by two.
            hidden = (cache["mask"] & ~cache["is_pred"] & (cache["id"] == chunk_id - 2)).nonzero().squeeze(-1)
            if hidden.numel() != video.numel():
                raise RuntimeError("The cache does not hold the video chunk observed last")
        return hidden.view(-1, frame)[:, share_positions(percent, frame, self.subset_seed).to(hidden.device)].flatten()

    def forward(self, input_dict, update_cache=0, cache_name="pos", action_mode=False, **kwargs):
        kwargs.update(update_cache=update_cache, cache_name=cache_name, action_mode=action_mode)
        # update_cache 2 writes the executed actions after a chunk; only a chunk's own action passes are masked.
        if self.condition == "normal" or not action_mode or update_cache == 2:
            return self._forward(input_dict, **kwargs)
        patched = []
        for attention in self.model._cache_attentions():
            cache, attend = attention.attn_caches[cache_name], attention.attn_op

            def attn_op(query, key, value, cache=cache, attend=attend, hidden=self.hidden(cache)):
                keep = ~torch.isin(cache["mask"].nonzero().squeeze(-1), hidden)
                return attend(query, key[:, keep], value[:, keep])

            attention.attn_op = attn_op
            patched.append((attention, attend))
        try:
            return self._forward(input_dict, **kwargs)
        finally:
            for attention, attend in patched:
                attention.attn_op = attend


class OpenWAMFutureAblation:
    """Takes the mask hook of one OpenWAM adapter; ``condition`` is ``normal`` or a mask of split_share.

    Video and action are denoised together, so at every denoising step the action rows of the joint mask lose the
    generated frames or, under ``current_mask``, the observed one. The video rows stay. In a ``mutual`` checkpoint
    the generated frames also read the action, so a mask changes them through the action it changes; on the other
    models they are those of a normal call.
    """

    masks = ("future_mask", "current_mask")

    def __init__(self, adapter: Any, subset_seed: int = 0):
        if adapter.attention_mask_hook is not None:
            raise ValueError("The adapter already has an attention_mask_hook")
        self.subset_seed = subset_seed
        self.condition = "normal"
        adapter.attention_mask_hook = self.edit

    def edit(self, mask, layout):
        if self.condition == "normal":
            return mask
        name, percent = split_share(self.condition, "OpenWAM", self.masks)
        frame, video = layout["video_tokens_per_frame"], layout["s_video"]
        if video % frame or video < 2 * frame:
            raise ValueError("Masks assume one observed and at least one generated latent frame, got "
                             f"{video} video tokens at {frame} per frame")
        frames = torch.arange(1, video // frame) if name == "future_mask" else torch.arange(1)
        hidden = (frames[:, None] * frame + share_positions(percent, frame, self.subset_seed)).flatten()
        hidden = hidden.to(mask.device)
        if not mask[video:, hidden].all():
            raise ValueError(f"{self.condition} hides tokens the action does not see in mask mode {layout['mode']!r}")
        mask[video:, hidden] = False
        return mask


class FutureAblationPolicy:
    """Evaluation adapter that runs one condition and can measure how far probe conditions move the chunk.

    Probes rerun the same request under other conditions and record the mean absolute difference from
    the executed chunk, over the whole chunk and over the steps executed before the next replan. A
    ``normal`` probe measures run-to-run noise. Model-level metadata is dropped from each call's record
    because the evaluator already stores it once per run.
    """

    def __init__(self, adapter: Any, ablation: Any, condition: str = "normal",
                 probes: tuple[str, ...] = (), executed_steps: int = 10, resample_offset: int = 10_000):
        for name in (condition, *probes):
            if name not in CONDITIONS:
                raise ValueError(f"Unknown condition {name!r}; choose from {CONDITIONS}")
        self.adapter, self.ablation = adapter, ablation
        self.condition, self.probes = condition, tuple(probes)
        self.executed_steps, self.resample_offset = executed_steps, resample_offset
        self.run_level_keys = set(getattr(adapter.model, "_wam_interp_metadata", {}))

    def __getattr__(self, name):
        if name == "adapter":  # not set yet, e.g. while copying
            raise AttributeError(name)
        return getattr(self.adapter, name)

    def run(self, request, condition, recorder=None):
        """Predict under ``condition``; ``resample`` first builds the donor future with seed + resample_offset."""
        if condition == "resample":
            self.ablation.condition = "normal"
            self.adapter.predict_action(replace(request, seed=request.seed + self.resample_offset))
            self.ablation.donor_future = self.ablation.future(self.ablation.last_cache)
        self.ablation.condition = condition
        return self.adapter.predict_action(request, recorder)

    def predict_action(self, request, recorder=None):
        result = self.run(request, self.condition, recorder)
        record = {"condition": self.condition}
        if self.probes:
            diffs = {}
            for probe in self.probes:
                delta = (self.run(request, probe).actions - result.actions).abs().float()
                diffs[probe] = {"chunk": float(delta.mean()), "executed": float(delta[:self.executed_steps].mean())}
            record["action_abs_diff"] = diffs
        result.metadata = {key: value for key, value in result.metadata.items() if key not in self.run_level_keys}
        result.metadata["future_ablation"] = record
        return result
