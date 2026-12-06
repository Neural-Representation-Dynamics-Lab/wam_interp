"""Scoped access to Faster-WAM's fused future K/V cache.

In ``infer_action_one_pass_future_cache`` the action expert sees the imagined
future only through the list returned by ``SparseMoT.prefill_video_cache``.
That list has one slot per transformer layer. Slots at the conditioned action
layers hold ``{"k", "v"}`` tensors of shape ``[B, S_video, heads * head_dim]``:
K is post-projection, post-RMSNorm, post-RoPE; V is post-projection. Each is the
``interval_weighted_sum`` fusion of the video-expert layers since the previous
condition layer. All other slots are ``None``. The same list is reused for every
action denoising step, so replacing it changes every step.

This module intercepts that return value. It never edits model code or cache
tensors in place; every modified cache is a new list of new dicts.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

COMPONENTS = ("k", "v", "kv")
TOKEN_REGIONS = ("all", "first_frame", "future")  # plus "frame<N>": one latent frame
# Optional spatial qualifier, e.g. "future@agent": "@agent" / "@wrist" keep the
# left / right half of each frame's token grid (the two cameras are concatenated
# horizontally); "@pos<k>" keeps spatial position k (row-major) in every frame.
SPATIAL_QUALIFIERS = ("agent", "wrist")
INTERP_MODES = ("linear", "norm")

Cache = list  # list[dict[str, Tensor] | None], one entry per MoT layer


@dataclass(frozen=True)
class KVIntervention:
    """Which fused cache entries to move toward a donor, and how far.

    ``alpha=0`` keeps the recipient and ``alpha=1`` is full donor replacement.
    ``token_region`` limits the change to the first latent frame (the encoded
    current observation), the future latent frames, or one latent frame
    (``"frame2"``). ``interp="norm"`` rescales each mixed per-head vector to the
    interpolated norm, a control for linear mixing shrinking ``||K||``.
    """

    layers: tuple[int, ...]
    component: str = "kv"
    alpha: float = 1.0
    token_region: str = "all"
    interp: str = "linear"
    heads: tuple[int, ...] | None = None   # None = every attention head

    def validate(self, condition_layers: Sequence[int]) -> None:
        if self.component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}, got {self.component!r}")
        if not valid_region(self.token_region):
            raise ValueError(f"token_region must be one of {TOKEN_REGIONS} or frame<N>, optionally "
                             f"@agent/@wrist/@pos<k>; got {self.token_region!r}")
        if self.interp not in INTERP_MODES:
            raise ValueError(f"interp must be one of {INTERP_MODES}, got {self.interp!r}")
        if not self.layers:
            raise ValueError("layers cannot be empty")
        unknown = sorted(set(self.layers) - set(condition_layers))
        if unknown:
            raise ValueError(f"layers {unknown} are not condition layers {list(condition_layers)}")
        if not 0.0 <= float(self.alpha) <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if self.heads is not None and (not self.heads or min(self.heads) < 0):
            raise ValueError(f"heads must be a non-empty tuple of head indices, got {self.heads!r}")


def _split_region(region: str) -> tuple[str, str | None]:
    base, _, qualifier = region.partition("@")
    return base, (qualifier or None)


def valid_region(region: str) -> bool:
    base, qualifier = _split_region(region)
    base_ok = base in TOKEN_REGIONS or (base.startswith("frame") and base[5:].isdigit())
    qual_ok = qualifier is None or qualifier in SPATIAL_QUALIFIERS or (
        qualifier.startswith("pos") and qualifier[3:].isdigit())
    return base_ok and qual_ok


def grid_width(first_frame_tokens: int) -> int:
    """Token-grid width of one latent frame for two square cameras side by side (w = 2h)."""
    import math

    h = math.isqrt(first_frame_tokens // 2)
    if 2 * h * h != first_frame_tokens:
        raise ValueError(f"{first_frame_tokens} tokens per frame is not an h x 2h grid; pass grid_w")
    return 2 * h


def region_token_mask(region: str, seq_len: int, first_frame_tokens: int | None, *, grid_w: int | None = None):
    """Boolean [seq_len] numpy mask of the tokens a (possibly qualified) region covers."""
    import numpy as np

    base, qualifier = _split_region(region)
    mask = np.zeros(seq_len, dtype=bool)
    mask[region_slice(base, seq_len, first_frame_tokens)] = True
    if qualifier is None:
        return mask
    if first_frame_tokens is None:
        raise ValueError(f"token_region={region!r} needs first_frame_tokens")
    width = grid_w or grid_width(first_frame_tokens)
    spatial = np.arange(seq_len) % first_frame_tokens      # position within its frame
    column = spatial % width
    if qualifier == "agent":
        keep = column < width // 2
    elif qualifier == "wrist":
        keep = column >= width // 2
    else:
        position = int(qualifier[3:])
        if not 0 <= position < first_frame_tokens:
            raise ValueError(f"{region}: position outside {first_frame_tokens} tokens per frame")
        keep = spatial == position
    return mask & keep


def region_slice(region: str, seq_len: int, first_frame_tokens: int | None) -> slice:
    """Token positions of an unqualified region along the cache sequence axis."""
    if "@" in region:
        raise ValueError(f"{region!r} is not contiguous; use region_token_mask")
    if region == "all":
        return slice(0, seq_len)
    if first_frame_tokens is None:
        raise ValueError(f"token_region={region!r} needs first_frame_tokens")
    if not 0 < first_frame_tokens < seq_len or seq_len % first_frame_tokens:
        raise ValueError(f"first_frame_tokens={first_frame_tokens} does not tile {seq_len} tokens")
    if region == "first_frame":
        return slice(0, first_frame_tokens)
    if region == "future":
        return slice(first_frame_tokens, seq_len)
    if valid_region(region):
        frame = int(region[5:])
        if not 0 <= frame < seq_len // first_frame_tokens:
            raise ValueError(f"{region} is outside {seq_len // first_frame_tokens} latent frames")
        return slice(frame * first_frame_tokens, (frame + 1) * first_frame_tokens)
    raise ValueError(f"unknown token region {region!r}")


def condition_layers_of(cache: Cache) -> tuple[int, ...]:
    return tuple(index for index, entry in enumerate(cache) if entry is not None)


def validate_compatible(reference: Cache, candidate: Cache) -> None:
    """Raise unless ``candidate`` can stand in for ``reference`` in the action path."""
    if not isinstance(candidate, list) or len(candidate) != len(reference):
        raise ValueError(f"cache must be a list of {len(reference)} layers, got {type(candidate).__name__}"
                         f" of length {len(candidate) if isinstance(candidate, list) else '?'}")
    for index, (ref, new) in enumerate(zip(reference, candidate)):
        if (ref is None) != (new is None):
            raise ValueError(f"layer {index}: condition-layer pattern differs from the native cache")
        if ref is None:
            continue
        for key in ("k", "v"):
            a, b = ref[key], new[key]
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                raise ValueError(
                    f"layer {index} {key}: expected {tuple(a.shape)} {a.dtype} {a.device}, "
                    f"got {tuple(b.shape)} {b.dtype} {b.device}"
                )
            if b.requires_grad:
                raise ValueError(f"layer {index} {key}: replacement tensors must not require grad")


def _region_mask(tensor, region: str, first_frame_tokens: int | None, *, heads=None, num_heads=None,
                 grid_w: int | None = None):
    """Broadcastable [1, S, C] bool mask of the entries a region/head selection covers (None = all)."""
    if region == "all" and heads is None:
        return None
    import torch

    tokens = torch.as_tensor(region_token_mask(region, tensor.shape[1], first_frame_tokens, grid_w=grid_w),
                             device=tensor.device).view(1, -1, 1)
    if heads is None:
        return tokens
    if not num_heads or tensor.shape[-1] % num_heads:
        raise ValueError(f"head selection needs num_heads dividing {tensor.shape[-1]}")
    if max(heads) >= num_heads:
        raise ValueError(f"heads {heads} outside {num_heads} heads")
    channel = torch.zeros(num_heads, dtype=torch.bool, device=tensor.device)
    channel[list(heads)] = True
    channel = channel.repeat_interleave(tensor.shape[-1] // num_heads).view(1, 1, -1)
    return tokens & channel


def interpolate(recipient, donor, alpha: float, *, region: str = "all",
                first_frame_tokens: int | None = None, interp: str = "linear",
                num_heads: int | None = None, heads: Sequence[int] | None = None,
                grid_w: int | None = None):
    """Return ``(1-alpha)*recipient + alpha*donor`` as a new tensor.

    Arithmetic runs in float32 and is cast back, so ``alpha`` of exactly 0 or
    1 reproduces the recipient or donor bit for bit. With ``interp="norm"``
    each per-head vector is rescaled to ``(1-alpha)*|r| + alpha*|d|``.
    ``region`` and ``heads`` limit the change; everything else stays the recipient's.
    """
    if recipient.shape != donor.shape:
        raise ValueError(f"shape mismatch: {tuple(recipient.shape)} vs {tuple(donor.shape)}")
    alpha = float(alpha)
    r, d = recipient.float(), donor.float()
    mixed = (1.0 - alpha) * r + alpha * d
    if interp == "norm" and 0.0 < alpha < 1.0:
        if not num_heads or r.shape[-1] % num_heads:
            raise ValueError(f"interp='norm' needs num_heads dividing {r.shape[-1]}")
        shape = (*r.shape[:-1], num_heads, r.shape[-1] // num_heads)
        rh, dh, mh = r.reshape(shape), d.reshape(shape), mixed.reshape(shape)
        target = (1.0 - alpha) * rh.norm(dim=-1, keepdim=True) + alpha * dh.norm(dim=-1, keepdim=True)
        mixed = (mh * target / mh.norm(dim=-1, keepdim=True).clamp_min(1e-12)).reshape(r.shape)
    mixed = mixed.to(recipient.dtype)
    mask = _region_mask(recipient, region, first_frame_tokens, heads=heads, num_heads=num_heads, grid_w=grid_w)
    if mask is not None:
        import torch

        mixed = torch.where(mask, mixed, recipient)
    return mixed


def _keys(component: str) -> tuple[str, ...]:
    return ("k", "v") if component == "kv" else (component,)


def interpolate_cache(recipient: Cache, donor: Cache, spec: KVIntervention, *,
                      first_frame_tokens: int | None = None, num_heads: int | None = None,
                      grid_w: int | None = None) -> Cache:
    """New cache: selected layers/components interpolated toward the donor."""
    validate_compatible(recipient, donor)
    spec.validate(condition_layers_of(recipient))
    selected = set(spec.layers)
    out: Cache = []
    for index, (rec, don) in enumerate(zip(recipient, donor)):
        if rec is None or index not in selected:
            out.append(rec)
            continue
        entry = dict(rec)
        for key in _keys(spec.component):
            entry[key] = interpolate(rec[key], don[key], spec.alpha, region=spec.token_region,
                                     first_frame_tokens=first_frame_tokens, interp=spec.interp,
                                     num_heads=num_heads, heads=spec.heads, grid_w=grid_w)
        out.append(entry)
    return out


def scale_cache(cache: Cache, layers: Sequence[int], region: str, *, k_scale: float = 1.0, v_scale: float = 1.0,
                first_frame_tokens: int | None = None, grid_w: int | None = None) -> Cache:
    """Multiply a region's K (attention sharpness toward it) and/or V (its output gain).

    Scaling K by s multiplies the action queries' logits on those tokens by s;
    s=0 makes them uniform-logit keys. Arithmetic in float32.
    """
    KVIntervention(tuple(layers), "kv", 1.0, region).validate(condition_layers_of(cache))
    import torch

    selected = set(layers)
    out: Cache = []
    for index, entry in enumerate(cache):
        if entry is None or index not in selected:
            out.append(entry)
            continue
        new = dict(entry)
        for key, factor in (("k", k_scale), ("v", v_scale)):
            if float(factor) == 1.0:
                continue
            tensor = entry[key]
            mask = _region_mask(tensor, region, first_frame_tokens, grid_w=grid_w)
            scaled = (tensor.float() * float(factor)).to(tensor.dtype)
            new[key] = scaled if mask is None else torch.where(mask, scaled, tensor)
        out.append(new)
    return out


def average_caches(caches: Sequence[Cache]) -> Cache:
    """Element-wise mean of several compatible caches (float32 arithmetic, cast back)."""
    if not caches:
        raise ValueError("need at least one cache")
    for other in caches[1:]:
        validate_compatible(caches[0], other)
    out: Cache = []
    for entries in zip(*caches):
        if entries[0] is None:
            out.append(None)
            continue
        out.append({key: (sum(e[key].float() for e in entries) / len(entries)).to(entries[0][key].dtype)
                    for key in ("k", "v")})
    return out


def retime_cache(cache: Cache, assign: dict[int, tuple[int, int]], *, temporal_freqs, temporal_dims: int,
                 first_frame_tokens: int, num_heads: int, layers: Sequence[int] | None = None) -> Cache:
    """Move latent-frame content and/or relabel its RoPE time.

    ``assign[d] = (src, phase)``: the tokens of latent frame ``d`` get the K/V
    content of frame ``src`` with K's temporal RoPE phase set to frame
    ``phase`` (un-rotate by ``src``'s phase, re-rotate by ``phase``'s). Spatial
    RoPE is unchanged because frames share the same token grid. Frames not in
    ``assign`` are untouched. ``(d, d)`` still runs the rotation arithmetic, which
    measures its numerical floor. Action queries attend over the cached keys as
    a set (no slot order), so a frame's position is carried only by its K phase.

    ``temporal_freqs`` is the video expert's complex temporal RoPE table
    (``video_expert.freqs[0]``, one row per frame index); ``temporal_dims`` is its
    number of complex channels per head (the leading channels of each head).
    """
    import torch

    selected = set(condition_layers_of(cache) if layers is None else layers)
    unknown = selected - set(condition_layers_of(cache))
    if unknown:
        raise ValueError(f"layers {sorted(unknown)} are not condition layers")
    tpf = int(first_frame_tokens)
    out: Cache = []
    for index, entry in enumerate(cache):
        if entry is None or index not in selected:
            out.append(entry)
            continue
        k, v = entry["k"], entry["v"]
        frames = k.shape[1] // tpf
        if frames * tpf != k.shape[1]:
            raise ValueError(f"{k.shape[1]} tokens do not tile into frames of {tpf}")
        bad = [d for d, (s, _) in assign.items() if not (0 <= d < frames and 0 <= s < frames)]
        if bad:
            raise ValueError(f"frames {bad} outside {frames} latent frames")
        head_dim = k.shape[-1] // num_heads
        complex_k = torch.view_as_complex(
            k.to(torch.float64).reshape(k.shape[0], k.shape[1], num_heads, head_dim // 2, 2).contiguous())
        new_k, new_v = complex_k.clone(), v.clone()
        freqs = temporal_freqs.to(device=k.device, dtype=torch.complex128)
        for dst, (src, phase) in assign.items():
            rotation = torch.ones(head_dim // 2, dtype=torch.complex128, device=k.device)
            rotation[:temporal_dims] = freqs[int(phase), :temporal_dims] * freqs[int(src), :temporal_dims].conj()
            src_slice, dst_slice = slice(src * tpf, (src + 1) * tpf), slice(dst * tpf, (dst + 1) * tpf)
            new_k[:, dst_slice] = complex_k[:, src_slice] * rotation
            new_v[:, dst_slice] = v[:, src_slice]
        out.append({**entry, "k": torch.view_as_real(new_k).flatten(2).to(k.dtype), "v": new_v})
    return out


def mean_ablate_cache(cache: Cache, layers: Sequence[int], region: str, *, component: str = "kv",
                      first_frame_tokens: int | None = None) -> Cache:
    """Replace a region's K/V with their mean over that region's tokens (per layer and channel)."""
    KVIntervention(tuple(layers), component, 1.0, region).validate(condition_layers_of(cache))
    selected = set(layers)
    out: Cache = []
    for index, entry in enumerate(cache):
        if entry is None or index not in selected:
            out.append(entry)
            continue
        new = dict(entry)
        for key in _keys(component):
            tensor = entry[key]
            import torch

            sl = torch.as_tensor(region_token_mask(region, tensor.shape[1], first_frame_tokens), device=tensor.device)
            mean = tensor[:, sl].float().mean(dim=1, keepdim=True).to(tensor.dtype)
            replaced = tensor.clone()
            replaced[:, sl] = mean
            new[key] = replaced
        out.append(new)
    return out


def knockout_masks(masks, *, video_seq_len: int, tokens, layers: Sequence[int]):
    """New per-layer attention masks in which action queries cannot see ``tokens`` of the video cache.

    ``tokens`` indexes the video sequence: a slice, or a boolean mask of length
    ``video_seq_len``. Only the action-query rows at the selected layers change;
    every action query keeps its own action keys.
    """
    import torch

    if isinstance(masks, torch.Tensor):
        raise ValueError("expected the per-layer list of attention masks")
    if isinstance(tokens, slice):
        start, stop = tokens.start or 0, tokens.stop if tokens.stop is not None else video_seq_len
        if not 0 <= start < stop <= video_seq_len:
            raise ValueError(f"knockout tokens {tokens} outside video sequence {video_seq_len}")
        columns = slice(start, stop)
    else:
        columns = torch.as_tensor(tokens, dtype=torch.bool)
        if columns.shape != (video_seq_len,) or not bool(columns.any()):
            raise ValueError(f"knockout token mask must be a non-empty bool vector of length {video_seq_len}")
        columns = torch.nonzero(columns).flatten()
    selected = set(layers)
    out = []
    for index, mask in enumerate(masks):
        if index in selected:
            mask = mask.clone()
            mask[video_seq_len:, columns.to(mask.device) if isinstance(columns, torch.Tensor) else columns] = False
        out.append(mask)
    return out


def replace_cache(recipient: Cache, donor: Cache, layers: Sequence[int], component: str = "kv") -> Cache:
    """Full donor replacement by tensor selection, with no arithmetic.

    Kept separate from ``interpolate_cache`` so that alpha=1 can be checked
    against an independent implementation.
    """
    validate_compatible(recipient, donor)
    KVIntervention(tuple(layers), component).validate(condition_layers_of(recipient))
    selected = set(layers)
    out: Cache = []
    for index, (rec, don) in enumerate(zip(recipient, donor)):
        if rec is None or index not in selected:
            out.append(rec)
            continue
        entry = dict(rec)
        for key in _keys(component):
            entry[key] = don[key]
        out.append(entry)
    return out


def caches_equal(a: Cache, b: Cache) -> bool:
    import torch

    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if (x is None) != (y is None):
            return False
        if x is not None and not all(torch.equal(x[key], y[key]) for key in ("k", "v")):
            return False
    return True


def cache_difference(recipient: Cache, donor: Cache, *, first_frame_tokens: int | None = None) -> list[dict]:
    """Compact per-layer stats of ``donor - recipient``; no tensors are kept."""
    import torch

    rows = []
    for index, (rec, don) in enumerate(zip(recipient, donor)):
        if rec is None:
            continue
        for key in ("k", "v"):
            r, d = rec[key].float(), don[key].float()
            row = {"layer": index, "component": key, "recipient_rms": float(r.pow(2).mean().sqrt()),
                   "donor_rms": float(d.pow(2).mean().sqrt())}
            regions = {"all": slice(None)}
            if first_frame_tokens:
                regions.update(first_frame=slice(0, first_frame_tokens), future=slice(first_frame_tokens, None))
            for name, sl in regions.items():
                diff = (d[:, sl] - r[:, sl]).norm()
                row[f"rel_l2_{name}"] = float(diff / r[:, sl].norm().clamp_min(1e-12))
                row[f"max_abs_{name}"] = float((d[:, sl] - r[:, sl]).abs().max())
            row["cosine_all"] = float(torch.nn.functional.cosine_similarity(r.flatten(), d.flatten(), dim=0))
            rows.append(row)
    return rows


@contextmanager
def intercept_video_kv_cache(
    model: Any,
    transform: Callable[[Cache], Cache] | None = None,
    *,
    on_native: Callable[[Cache], None] | None = None,
    on_consumed: Callable[[Cache], None] | None = None,
    mask_transform: Callable[[list, int], list] | None = None,
) -> Iterator[None]:
    """Patch ``model.mot`` for the duration of the context.

    ``on_native`` receives each unmodified cache. ``transform`` maps it to the
    cache the action path will use; the result is validated against the native
    cache of the same call. ``on_consumed`` receives the cache argument of every
    ``forward_action_with_video_cache`` call (once per denoising step), which
    lets callers confirm the replacement actually reached action attention.
    ``mask_transform(masks, video_seq_len)`` replaces the per-layer attention
    masks handed to the action path (e.g. ``knockout_masks``).
    The original methods are restored on exit, including after exceptions.
    """
    import torch

    mot = model.mot
    wrap_forward = on_consumed is not None or mask_transform is not None
    names = ["prefill_video_cache"] + (["forward_action_with_video_cache"] if wrap_forward else [])
    already = [name for name in names if name in vars(mot)]
    if already:
        raise RuntimeError(f"{already} already patched; nested cache interception is not supported")

    original_prefill = mot.prefill_video_cache
    original_forward = mot.forward_action_with_video_cache

    def prefill(*args, **kwargs):
        native = original_prefill(*args, **kwargs)
        if on_native is not None:
            on_native(native)
        if transform is None:
            return native
        with torch.no_grad():
            replacement = transform(native)
        validate_compatible(native, replacement)
        return replacement

    def forward(*args, **kwargs):
        cache = kwargs.get("video_kv_cache")
        if cache is None or "attention_mask" not in kwargs or "video_seq_len" not in kwargs:
            raise RuntimeError("forward_action_with_video_cache must be called with keyword arguments")
        if on_consumed is not None:
            on_consumed(cache)
        if mask_transform is not None:
            kwargs = {**kwargs, "attention_mask": mask_transform(kwargs["attention_mask"], int(kwargs["video_seq_len"]))}
        return original_forward(*args, **kwargs)

    mot.prefill_video_cache = prefill
    if wrap_forward:
        mot.forward_action_with_video_cache = forward
    try:
        yield
    finally:
        for name in names:
            vars(mot).pop(name, None)
