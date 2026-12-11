"""Per-observation runs for the imagined-future experiments (stage 3).

``run_future_unit``  decode the imagined future, inject real futures (oracle),
                     the model's own extra video denoising, seed averaging, time order
``run_heads_unit``   per-head, per-position and per-camera swaps; attention maps
``run_axes_unit``    step-restricted swaps, K/V gain, proprio, language, step and
                     frame counts, same-task layout donors

Every row is measured against the unit's own unmodified chunk unless it names a
``reference``. ``target`` rows add steering toward that chunk.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np
from einops import reduce, repeat

from wam_interp.experiments.action_metrics import action_deviation, decoded_deviation, steering
from wam_interp.experiments.fasterwam_future import RETIME, FutureRunner, VideoSource, motion_stats, rgb_to_image
from wam_interp.models.fasterwam.kv_cache import (
    KVIntervention, caches_equal, grid_width, interpolate_cache, knockout_masks, region_token_mask, scale_cache)

ALL = "all"


@dataclass
class UnitOut:
    rows: list = field(default_factory=list)
    arrays: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)


class Rows:
    def __init__(self, unit: dict, baseline, decode: Callable | None, prefix_steps: int, out: UnitOut):
        self.unit, self.base, self.decode, self.prefix, self.out = unit, np.asarray(baseline), decode, prefix_steps, out
        self.base_cmd = None if decode is None else decode(baseline)

    def add(self, experiment, condition, actions, *, target=None, steer_from=None, reference=None, **fields):
        actions = np.asarray(actions)
        ref = self.base if reference is None else np.asarray(reference)
        row = {**self.unit, "row_id": f"{self.unit['unit_id']}/{experiment}/{condition}", "experiment": experiment,
               "condition": condition, "measured_against": "baseline" if reference is None else "reference", **fields,
               "bit_identical_to_baseline": bool(np.array_equal(actions, self.base))}
        row.update(action_deviation(ref, actions, prefix_steps=self.prefix))
        if self.decode is not None:
            cmd = self.decode(actions)
            ref_cmd = self.base_cmd if reference is None else self.decode(ref)
            row.update(decoded_deviation(ref_cmd, cmd, prefix_steps=self.prefix))
            row.update(motion_stats(cmd, self.prefix))
        if target is not None:
            origin = self.base if steer_from is None else np.asarray(steer_from)
            row.update(steering(origin, actions, np.asarray(target), prefix_steps=self.prefix))
            row["target_mean_step_l2"] = float(np.linalg.norm(actions - np.asarray(target), axis=1).mean())
        self.out.rows.append(row)
        return row


def _swap(cache, donor, layers, region, tpf, *, heads=None, num_heads=None, grid_w=None, component="kv"):
    spec = KVIntervention(tuple(layers), component, 1.0, region, heads=heads)
    return interpolate_cache(cache, donor, spec, first_frame_tokens=tpf, num_heads=num_heads, grid_w=grid_w)


def _references(runner: FutureRunner, prepared, seed: int, base, rows: Rows):
    rows.add("control", "no_intervention", base.actions)
    resample = runner.run(prepared, seed=seed + 500, cache_override=base.cache)
    rows.add("reference", "action_seed_resample", resample.actions)
    swap = runner.run(prepared, seed=seed, source=VideoSource(seed=seed + 1000))
    rows.add("reference", "video_seed_swap", swap.actions)


def _f16(x):
    return np.asarray(x, dtype=np.float16)


# ---------------------------------------------------------------- future / decode


@dataclass(frozen=True)
class FuturePlan:
    sigmas: tuple[float, ...] = (1.0, 0.9, 0.7, 0.5, 0.3, 0.1)
    depths: tuple[int, ...] = (0, 1, 2, 4, 6, 9)
    avg_ns: tuple[int, ...] = (1, 2, 4, 8)
    retime: tuple[str, ...] = tuple(RETIME)
    retime_layers: tuple = (ALL, 28)
    donor_retime: tuple[str, ...] = ("rerope_identity", "swap12", "dup1", "dup2", "collapse_t1")
    joint: bool = True
    save_frames: bool = True


def run_future_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, donors: Sequence[str],
                    real: dict | None, static_future, plan: FuturePlan, decode: Callable | None,
                    prefix_steps: int) -> UnitOut:
    """``real[prompt] = {"latents": [1,C,F,h,w], "actions": executed normalized chunk}``; ``static_future``
    = future latents of the current frame held still (encoded 9-frame still video)."""
    out = UnitOut()
    cond = runner.condition_layers
    base = runner.run(prepared, seed=seed, want_x0=True)
    tpf = base.tokens_per_frame
    out.checks["matches_native"] = bool(np.array_equal(np.asarray(base.actions),
                                                       np.asarray(runner.native(prepared, seed=seed))))
    plain = runner.video(prepared, action_seed=seed)
    out.checks["prefill_with_output_matches_native_cache"] = caches_equal(plain["cache"], base.cache)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    _references(runner, prepared, seed, base, rows)

    prompts = [prepared.prompt, *donors]
    targets, caches = {prepared.prompt: base.actions}, {prepared.prompt: base.cache}
    out.arrays["prompts"] = np.asarray(prompts)
    for index, prompt in enumerate(prompts):
        if index == 0:
            run = base
        else:
            run = runner.run(prepared, seed=seed, prompt=prompt, source=VideoSource(prompt=prompt), want_x0=True)
            targets[prompt], caches[prompt] = run.actions, run.cache
            common = dict(donor_prompt=prompt, donor_index=index)
            rows.add("instruction", f"p{index}/donor_native", run.actions, target=run.actions, **common)
            swapped = runner.run(prepared, seed=seed, cache_override=_swap(base.cache, run.cache, cond, "future", tpf))
            rows.add("instruction", f"p{index}/Lall/future", swapped.actions, target=run.actions, **common)
        second = runner.video(prepared, VideoSource(prompt=prompt, seed=seed + 1), action_seed=seed, want_x0=True)
        generated = runner.generate_video(prepared, seed=seed, prompt=prompt)
        out.arrays[f"x0_s0/p{index}"] = _f16(run.x0)
        out.arrays[f"x0_s1/p{index}"] = _f16(second["x0"])
        out.arrays[f"gen/p{index}"] = _f16(generated)
        out.arrays[f"actions/p{index}"] = np.asarray(run.actions, dtype=np.float32)
        if plan.save_frames:
            for kind, latents in (("x0", run.x0), ("gen", generated)):
                out.arrays[f"frames_{kind}/p{index}"] = runner.decode(latents)[[0, 4, 8]]

    # Oracle: real (or still) future frames, noised to sigma, read by the recipient's own prompt.
    sources = {}
    if real:
        for index, prompt in enumerate(prompts):
            if prompt in real:
                sources[f"real_p{index}"] = (real[prompt]["latents"][:, :, 1:], real[prompt]["actions"])
                out.arrays[f"real/p{index}"] = _f16(real[prompt]["latents"])
                out.arrays[f"real_actions/p{index}"] = np.asarray(real[prompt]["actions"], dtype=np.float32)
    if static_future is not None:
        sources["still"] = (static_future, None)
    sigma1_native = True
    for name, (future, executed) in sources.items():
        for sigma in plan.sigmas:
            res = runner.run(prepared, seed=seed, source=VideoSource(future_x0=future, sigma=float(sigma)))
            rows.add("oracle", f"oracle/{name}/s{sigma:g}", res.actions, target=executed, sigma=float(sigma),
                     future_source=name)
            if float(sigma) == 1.0:
                sigma1_native &= bool(np.array_equal(np.asarray(res.actions), np.asarray(base.actions)))
    if sources:
        out.checks["oracle_sigma1_is_native"] = sigma1_native

    # The model's own extra video denoising before the cache pass.
    for k in plan.depths:
        if k >= runner.num_inference_steps:
            continue
        res = runner.run(prepared, seed=seed, source=VideoSource(denoise_steps=k))
        rows.add("video_depth", f"depth/k{k}", res.actions, depth=k)
        if k == 0:
            out.checks["depth0_is_native"] = bool(np.array_equal(np.asarray(res.actions), np.asarray(base.actions)))
        for index, prompt in enumerate(donors, start=1):
            donor = runner.video(prepared, VideoSource(prompt=prompt, denoise_steps=k), action_seed=seed)["cache"]
            res = runner.run(prepared, seed=seed, cache_override=_swap(base.cache, donor, cond, "future", tpf))
            rows.add("video_depth", f"p{index}/depth/k{k}/future", res.actions, target=targets[prompt], depth=k,
                     donor_prompt=prompt, donor_index=index)
    if plan.joint:
        rows.add("video_depth", "joint_rollout", runner.native(prepared, seed=seed, condition="joint_rollout"))

    # Seed averaging: does averaging the cache over video seeds remove the seed-specific part?
    for n in plan.avg_ns:
        set_a = tuple(seed + 1000 * (j + 1) for j in range(n))
        set_b = tuple(seed + 50_000 + 1000 * j for j in range(n))
        res_a = runner.run(prepared, seed=seed, source=VideoSource(average_seeds=set_a))
        res_b = runner.run(prepared, seed=seed, source=VideoSource(average_seeds=set_b))
        rows.add("seed_average", f"avg/n{n}", res_a.actions, n_seeds=n)
        rows.add("seed_average", f"avg/n{n}/a_vs_b", res_b.actions, reference=res_a.actions, n_seeds=n)

    # Time order of the imagined frames (RoPE time relabelling).
    for name in plan.retime:
        for target_layers in plan.retime_layers:
            layers = cond if target_layers == ALL else (int(target_layers),)
            label = ALL if target_layers == ALL else int(target_layers)
            cache = runner.retime(base.cache, RETIME[name], tokens_per_frame=tpf, layers=layers)
            res = runner.run(prepared, seed=seed, cache_override=cache)
            rows.add("time_order", f"{name}/L{label}", res.actions, retime=name, layer=label)
    for index, prompt in enumerate(donors, start=1):
        swapped = _swap(base.cache, caches[prompt], cond, "future", tpf)
        for name in plan.donor_retime:
            cache = runner.retime(swapped, RETIME[name], tokens_per_frame=tpf, layers=cond)
            res = runner.run(prepared, seed=seed, cache_override=cache)
            rows.add("time_order", f"p{index}/future+{name}", res.actions, target=targets[prompt], retime=name,
                     donor_prompt=prompt, donor_index=index)
    return out


# ---------------------------------------------------------------- heads / positions / cameras


def run_heads_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, donors: Sequence[str],
                   head_layer: int = 28, positions: bool = True, decode: Callable | None, prefix_steps: int) -> UnitOut:
    out = UnitOut()
    cond = runner.condition_layers
    heads = runner.num_heads
    base = runner.run(prepared, seed=seed, probe_attention=True)
    tpf, seq_len = base.tokens_per_frame, base.video_seq_len
    width = grid_width(tpf)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    _references(runner, prepared, seed, base, rows)
    out.arrays["attention/base"] = np.stack([base.attention[layer] for layer in cond])
    out.arrays["grid"] = np.asarray([seq_len // tpf, tpf // width, width])

    for region in ("future", "first_frame", "future@agent", "future@wrist", "first_frame@agent", "first_frame@wrist"):
        tokens = region_token_mask(region, seq_len, tpf, grid_w=width)
        res = runner.run(prepared, seed=seed, mask_transform=lambda masks, vsl, tokens=tokens: knockout_masks(
            masks, video_seq_len=vsl, tokens=tokens, layers=cond))
        rows.add("camera", f"knockout/{region}", res.actions, token_region=region, n_tokens=int(tokens.sum()))

    for index, prompt in enumerate(donors, start=1):
        donor = runner.run(prepared, seed=seed, prompt=prompt, source=VideoSource(prompt=prompt), probe_attention=True)
        out.arrays[f"attention/p{index}"] = np.stack([donor.attention[layer] for layer in cond])
        target = donor.actions
        common = dict(donor_prompt=prompt, donor_index=index, target_kind="donor_instruction")

        def swap(layers, region, head_set=None):
            cache = _swap(base.cache, donor.cache, layers, region, tpf, heads=head_set, num_heads=heads, grid_w=width)
            return runner.run(prepared, seed=seed, cache_override=cache).actions

        rows.add("heads", f"p{index}/donor_native", target, target=target, **common)
        rows.add("heads", f"p{index}/Lall/future", swap(cond, "future"), target=target, layer=ALL, **common)
        rows.add("heads", f"p{index}/L{head_layer}/future", swap((head_layer,), "future"), target=target,
                 layer=head_layer, **common)
        for h in range(heads):
            rows.add("heads", f"p{index}/L{head_layer}/h{h}", swap((head_layer,), "future", (h,)), target=target,
                     layer=head_layer, head=h, **common)
            rows.add("heads", f"p{index}/Lall/h{h}", swap(cond, "future", (h,)), target=target, layer=ALL, head=h,
                     **common)
        for region in ("future@agent", "future@wrist", "first_frame@agent", "first_frame@wrist",
                       "all@agent", "all@wrist"):
            rows.add("camera", f"p{index}/{region}", swap(cond, region), target=target, token_region=region, **common)
        if positions:
            for k in range(tpf):
                rows.add("positions", f"p{index}/pos{k}", swap(cond, f"future@pos{k}"), target=target, position=k,
                         grid_row=k // width, grid_col=k % width, **common)
    return out


# ---------------------------------------------------------------- other axes


STEP_SETS = {"first": lambda n: [0], "early": lambda n: list(range(0, max(1, round(0.3 * n)))),
             "middle": lambda n: list(range(round(0.3 * n), round(0.7 * n))),
             "late": lambda n: list(range(round(0.7 * n), n)), "not_first": lambda n: list(range(1, n))}
SCALINGS = (("future", "k", 0.0), ("future", "k", 0.5), ("future", "k", 2.0), ("future", "v", 0.0),
            ("future", "v", 0.5), ("future", "v", 2.0), ("first_frame", "k", 0.5), ("first_frame", "k", 2.0),
            ("first_frame", "v", 0.5), ("first_frame", "v", 2.0))


@dataclass(frozen=True)
class AxesPlan:
    action_steps: tuple[int, ...] = (1, 2, 4, 20)
    video_frames: tuple[int, ...] = (5, 13)


def shuffled_words(text: str, seed: int = 0) -> str:
    words = text.split()
    order = np.random.default_rng(seed).permutation(len(words))
    return " ".join(words[i] for i in order)


def run_axes_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, donor: str | None, other_prepared=None,
                  layout_prepared=None, paraphrase: str | None = None, plan: AxesPlan = AxesPlan(),
                  decode: Callable | None, prefix_steps: int) -> UnitOut:
    import torch

    out = UnitOut()
    cond = runner.condition_layers
    n_steps = runner.num_inference_steps
    base = runner.run(prepared, seed=seed)
    tpf = base.tokens_per_frame
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    _references(runner, prepared, seed, base, rows)

    if donor:
        dn = runner.run(prepared, seed=seed, prompt=donor, source=VideoSource(prompt=donor))
        swapped = _swap(base.cache, dn.cache, cond, "future", tpf)
        common = dict(donor_prompt=donor, target_kind="donor_instruction")
        rows.add("denoise_steps", "donor_native", dn.actions, target=dn.actions, **common)
        rows.add("denoise_steps", "all_steps", runner.run(prepared, seed=seed, cache_override=swapped).actions,
                 target=dn.actions, **common)
        for name, pick in STEP_SETS.items():
            chosen = set(pick(n_steps))
            res = runner.run(prepared, seed=seed,
                             step_transform=lambda i, used, chosen=chosen: swapped if i in chosen else used)
            rows.add("denoise_steps", name, res.actions, target=dn.actions, steps_swapped=sorted(chosen), **common)

    for region, component, factor in SCALINGS:
        kwargs = {"k_scale": factor} if component == "k" else {"v_scale": factor}
        cache = scale_cache(base.cache, cond, region, first_frame_tokens=tpf, **kwargs)
        res = runner.run(prepared, seed=seed, cache_override=cache)
        rows.add("scaling", f"{region}/{component}x{factor:g}", res.actions, token_region=region, component=component,
                 scale=factor)

    if other_prepared is not None:
        other = other_prepared.proprio
        variants = {"both": dict(proprio=other),
                    "action_only": dict(proprio=other, source=VideoSource(proprio=prepared.proprio)),
                    "video_only": dict(source=VideoSource(proprio=other)),
                    "zeros_both": dict(proprio=torch.zeros_like(prepared.proprio))}
        for name, kwargs in variants.items():
            rows.add("proprio", name, runner.run(prepared, seed=seed, **kwargs).actions)

    texts = {"empty": "", "shuffled": shuffled_words(prepared.prompt, seed=1), "unrelated": "do nothing"}
    if paraphrase:
        texts = {"paraphrase": paraphrase, **texts}
    for name, text in texts.items():
        for mode, kwargs in (("both", dict(prompt=text)),
                             ("text_only", dict(prompt=text, source=VideoSource(prompt=prepared.prompt))),
                             ("cache_only", dict(source=VideoSource(prompt=text)))):
            rows.add("language", f"{name}/{mode}", runner.run(prepared, seed=seed, **kwargs).actions,
                     variant=name, mode=mode, text=text)

    for n in plan.action_steps:
        native = runner.run(prepared, seed=seed, num_inference_steps=n)
        rows.add("action_steps", f"n{n}/native", native.actions, n_steps=n)
        swap = runner.run(prepared, seed=seed, num_inference_steps=n, source=VideoSource(seed=seed + 1000))
        rows.add("action_steps", f"n{n}/video_seed_swap", swap.actions, reference=native.actions, n_steps=n)
        resample = runner.run(prepared, seed=seed + 500, num_inference_steps=n, cache_override=native.cache)
        rows.add("action_steps", f"n{n}/action_seed_resample", resample.actions, reference=native.actions, n_steps=n)

    future_ko = lambda masks, vsl, tpf_: knockout_masks(  # noqa: E731
        masks, video_seq_len=vsl, tokens=slice(tpf_, vsl), layers=cond)
    rows.add("video_frames", "f9/knockout_future", runner.run(
        prepared, seed=seed, mask_transform=lambda m, v: future_ko(m, v, tpf)).actions, n_frames=9)
    for frames in plan.video_frames:
        native = runner.run(prepared, seed=seed, num_video_frames=frames)
        rows.add("video_frames", f"f{frames}/native", native.actions, n_frames=frames)
        swap = runner.run(prepared, seed=seed, num_video_frames=frames, source=VideoSource(seed=seed + 1000))
        rows.add("video_frames", f"f{frames}/video_seed_swap", swap.actions, reference=native.actions, n_frames=frames)
        per_frame = native.tokens_per_frame
        ko = runner.run(prepared, seed=seed, num_video_frames=frames,
                        mask_transform=lambda m, v, p=per_frame: future_ko(m, v, p))
        rows.add("video_frames", f"f{frames}/knockout_future", ko.actions, reference=native.actions, n_frames=frames)

    if layout_prepared is not None:
        lay = runner.run(layout_prepared, seed=seed)
        rows.add("layout", "donor_native", lay.actions, target=lay.actions, target_kind="other_layout")
        for region in (ALL, "first_frame", "future"):
            res = runner.run(prepared, seed=seed, cache_override=_swap(base.cache, lay.cache, cond, region, tpf))
            rows.add("layout", f"layout/{region}", res.actions, target=lay.actions, token_region=region,
                     target_kind="other_layout")
    return out


# ---------------------------------------------------------------- per-frame layout swaps


def run_frames_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, layout_prepared,
                    decode: Callable | None, prefix_steps: int) -> UnitOut:
    """Which imagined frame drives which action step: the layout donor (same task, other start, same step) replaces
    one future latent frame's K/V at every read layer. Saves every chunk for the frame x step map."""
    out = UnitOut()
    cond = runner.condition_layers
    base = runner.run(prepared, seed=seed)
    tpf, n_frames = base.tokens_per_frame, base.video_seq_len // base.tokens_per_frame
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    donor = runner.run(layout_prepared, seed=seed)
    resample = runner.run(prepared, seed=seed + 500, cache_override=base.cache)
    rows.add("frames", "action_seed_resample", resample.actions)
    rows.add("frames", "donor_native", donor.actions, target=donor.actions)
    out.arrays |= {"base": base.actions, "donor": donor.actions, "resample": resample.actions}
    for region in ("future", "first_frame") + tuple(f"frame{k}" for k in range(1, n_frames)):
        res = runner.run(prepared, seed=seed, cache_override=_swap(base.cache, donor.cache, cond, region, tpf))
        rows.add("frames", f"swap/{region}", res.actions, target=donor.actions, token_region=region)
        out.arrays[f"swap/{region}"] = res.actions
    out.checks["future_swap_changes_actions"] = not np.array_equal(out.arrays["swap/future"], base.actions)
    out.checks["donor_differs"] = not np.array_equal(donor.actions, base.actions)
    return out


# ---------------------------------------------------------------- causal scrubbing of the arm path


def run_scrub_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, donors: dict, decode: Callable | None,
                   prefix_steps: int) -> UnitOut:
    """Is the imagined arm path all the action expert reads? ``donors[kind]`` is another task's observation (its own
    instruction): "matched" imagines nearly the same arm path as this unit, "random" does not. Each donor's future K/V
    replaces this unit's at every read layer; the action-seed floor and the future knockout bracket the effect."""
    out = UnitOut()
    cond = runner.condition_layers
    base = runner.run(prepared, seed=seed)
    tpf = base.tokens_per_frame
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    resample = runner.run(prepared, seed=seed + 500, cache_override=base.cache)
    hidden = runner.run(prepared, seed=seed, mask_transform=lambda masks, vsl: knockout_masks(
        masks, video_seq_len=vsl, tokens=slice(tpf, vsl), layers=cond))
    rows.add("scrub", "action_seed_resample", resample.actions)
    rows.add("scrub", "future_hidden", hidden.actions)
    out.arrays |= {"base": base.actions, "resample": resample.actions, "hidden": hidden.actions}
    for kind, other in donors.items():
        donor = runner.run(other, seed=seed)
        res = runner.run(prepared, seed=seed, cache_override=_swap(base.cache, donor.cache, cond, "future", tpf))
        rows.add("scrub", f"{kind}/swap", res.actions, target=donor.actions, donor_kind=kind)
        out.arrays |= {f"{kind}/swap": res.actions, f"{kind}/donor": donor.actions}
    return out


# ---------------------------------------------------------------- out-of-distribution instructions


def run_text_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, texts: dict, decode: Callable,
                  prefix_steps: int) -> UnitOut:
    """Untrained instructions (``texts[name]``) given to both experts; chunks saved as environment commands so the
    commanded displacement along the instructed direction can be compared with the native task prompt's."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["native"] = np.asarray(decode(base.actions), np.float32)
    for name, text in texts.items():
        res = runner.run(prepared, seed=seed, prompt=text, source=VideoSource(prompt=text))
        rows.add("text", name, res.actions, text=text)
        out.arrays[f"text/{name}"] = np.asarray(decode(res.actions), np.float32)
    return out


# ---------------------------------------------------------------- out-of-distribution futures


def run_scripted_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, real: dict,
                      sigmas: Sequence[float], decode: Callable, prefix_steps: int) -> UnitOut:
    """Perfectly rendered futures of motions no task makes: ``scripted[name] = {"latents", "commands"}`` are real
    simulator renders of scripted arm motions from this exact state. In-distribution reference: real futures of the
    policy under other instructions, ``real[prompt] = {"latents", "actions"}``. Each is injected as the imagined
    future at every sigma; chunks are saved as environment commands, next to the commands that made the video."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    sources = {f"scripted/{n}": (r["latents"][:, :, 1:], np.asarray(r["commands"])) for n, r in scripted.items()}
    out.arrays |= {f"{k}/{n}": np.asarray(r[k], np.float32) for n, r in scripted.items()
                   for k in ("object", "eef", "jump", "quat") if k in r}
    sources |= {f"donor/p{i}": (r["latents"][:, :, 1:], np.asarray(decode(r["actions"])))
                for i, (p, r) in enumerate(real.items()) if p != prepared.prompt}
    sigma1_native = True
    for name, (future, target) in sources.items():
        out.arrays[f"target/{name}"] = np.asarray(target, np.float32)
        for sigma in sigmas:
            res = runner.run(prepared, seed=seed, source=VideoSource(future_x0=future, sigma=float(sigma)))
            rows.add("scripted", f"{name}/s{sigma:g}", res.actions, sigma=float(sigma), future_source=name)
            out.arrays[f"{name}/s{sigma:g}"] = np.asarray(decode(res.actions), np.float32)
            if float(sigma) == 1.0:
                sigma1_native &= bool(np.array_equal(np.asarray(res.actions), np.asarray(base.actions)))
    out.checks["sigma1_is_native"] = sigma1_native
    return out


def run_pshift_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, shifted: dict,
                    sigma: float, decode: Callable, prefix_steps: int) -> UnitOut:
    """Which state does the action expert read the imagined arm against? ``scripted[name]["latents"]`` are rendered
    futures (injected at ``sigma``; plus ``native``, the one-pass future); ``shifted[d]`` is the proprio of this
    observation with the end-effector moved by d cm. Variant ``action``: only the action expert's proprio is shifted
    (the video expert keeps the true one); ``video``: only the video expert's. Saved as decoded commands
    ``<name>/<variant>/d<d>``; d = 0 must equal the unshifted run."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    true = prepared.proprio
    futures = {"native": None} | {n: r["latents"][:, :, 1:] for n, r in scripted.items()}
    same = True
    for name, future in futures.items():
        src = {} if future is None else dict(future_x0=future, sigma=float(sigma))
        plain = runner.run(prepared, seed=seed, source=VideoSource(**src)).actions
        for d, p in shifted.items():
            for variant, kwargs in (("action", dict(proprio=p, source=VideoSource(proprio=true, **src))),
                                    ("video", dict(source=VideoSource(proprio=p, **src)))):
                actions = runner.run(prepared, seed=seed, **kwargs).actions
                rows.add("pshift", f"{name}/{variant}/d{d:g}", actions, future_source=name, variant=variant, shift_cm=d)
                out.arrays[f"{name}/{variant}/d{d:g}"] = np.asarray(decode(actions), np.float32)
                if d == 0:
                    same &= bool(np.array_equal(np.asarray(actions), np.asarray(plain)))
    out.checks["shift0_equals_unshifted"] = same
    out.checks["native_equals_base"] = bool(np.array_equal(out.arrays["native/action/d0"], out.arrays["base"]))
    return out


def run_present_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, sigma: float,
                     decode: Callable, prefix_steps: int) -> UnitOut:
    """Who compares the imagined arm with the present? Each rendered future (``scripted[name]["latents"]``, injected
    at ``sigma``) and the native future, in a 2 x 2: the action expert's attention to the current-frame tokens open
    or knocked out at every read layer (``hidden``), and the video expert's future tokens able or unable to attend
    to the current-frame tokens (``blind``). Saved as decoded commands ``<name>/<seen|hidden|blind|blind_hidden>``."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    cond, tpf = runner.condition_layers, base.tokens_per_frame
    hide = lambda m, v: knockout_masks(m, video_seq_len=v, tokens=slice(0, tpf), layers=cond)  # noqa: E731
    futures = {"native": None} | {n: r["latents"][:, :, 1:] for n, r in scripted.items()}
    for name, future in futures.items():
        src = {} if future is None else dict(future_x0=future, sigma=float(sigma))
        views = {"seen": dict(source=VideoSource(**src)),
                 "hidden": dict(source=VideoSource(**src), mask_transform=hide),
                 "blind": dict(source=VideoSource(hide_present=True, **src)),
                 "blind_hidden": dict(source=VideoSource(hide_present=True, **src), mask_transform=hide)}
        for view, kwargs in views.items():
            actions = runner.run(prepared, seed=seed, **kwargs).actions
            rows.add("present", f"{name}/{view}", actions, future_source=name, view=view)
            out.arrays[f"{name}/{view}"] = np.asarray(decode(actions), np.float32)
    out.checks["native_seen_equals_base"] = bool(np.array_equal(out.arrays["native/seen"], out.arrays["base"]))
    out.checks["hiding_changes_native"] = not np.array_equal(out.arrays["native/hidden"], out.arrays["base"])
    out.checks["blinding_changes_native"] = not np.array_equal(out.arrays["native/blind"], out.arrays["base"])
    return out


def run_layer_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, base_name: str,
                   sigma: float, decode: Callable, prefix_steps: int) -> UnitOut:
    """Which read layers carry the imagined position? ``scripted[name]["latents"]`` are renders injected at ``sigma``;
    ``base_name`` is the still render (arm where it is). Each other render's future K/V replace the base render's at
    one read layer (``<name>/only/L<l>``), at every read layer but one (``<name>/drop/L<l>``), or at all of them
    (``<name>/all``). Decoded commands; ``<name>/direct`` is the render injected as usual."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    cond, tpf = runner.condition_layers, base.tokens_per_frame
    sources = {n: VideoSource(future_x0=r["latents"][:, :, 1:], sigma=float(sigma)) for n, r in scripted.items()}
    caches = {n: runner.video(prepared, s, action_seed=seed)["cache"] for n, s in sources.items()}
    ref = caches[base_name]

    def act(tag, **kwargs):
        actions = runner.run(prepared, seed=seed, **kwargs).actions
        rows.add("layer", tag, actions)
        out.arrays[tag] = np.asarray(decode(actions), np.float32)

    act(f"{base_name}/all", cache_override=ref)
    for name, cache in caches.items():
        if name == base_name:
            continue
        act(f"{name}/direct", source=sources[name])
        act(f"{name}/all", cache_override=_swap(ref, cache, cond, "future", tpf))
        for layer in cond:
            rest = [x for x in cond if x != layer]
            act(f"{name}/only/L{layer}", cache_override=_swap(ref, cache, [layer], "future", tpf))
            act(f"{name}/drop/L{layer}", cache_override=_swap(ref, cache, rest, "future", tpf))
    direct = runner.run(prepared, seed=seed, source=sources[base_name]).actions
    out.checks["base_render_equals_direct"] = bool(np.array_equal(out.arrays[f"{base_name}/all"],
                                                                  np.asarray(decode(direct), np.float32)))
    return out


def run_head_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, base_name: str, layer: int,
                  sigma: float, decode: Callable, prefix_steps: int) -> UnitOut:
    """Which heads of read layer ``layer`` carry the imagined position? As run_layer_unit, at that layer only: each
    displaced render's future K/V replace the still render's in all heads (``<name>/L<layer>``), in one head
    (``<name>/h<h>``), or in every head but one (``<name>/drop_h<h>``). Decoded commands."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    tpf, heads = base.tokens_per_frame, runner.num_heads
    sources = {n: VideoSource(future_x0=r["latents"][:, :, 1:], sigma=float(sigma)) for n, r in scripted.items()}
    caches = {n: runner.video(prepared, s, action_seed=seed)["cache"] for n, s in sources.items()}
    ref = caches[base_name]

    def act(tag, cache):
        actions = runner.run(prepared, seed=seed, cache_override=cache).actions
        rows.add("head", tag, actions)
        out.arrays[tag] = np.asarray(decode(actions), np.float32)

    act(f"{base_name}/L{layer}", ref)
    for name, cache in caches.items():
        if name == base_name:
            continue
        act(f"{name}/L{layer}", _swap(ref, cache, [layer], "future", tpf))
        for h in range(heads):
            rest = [x for x in range(heads) if x != h]
            act(f"{name}/h{h}", _swap(ref, cache, [layer], "future", tpf, heads=[h], num_heads=heads))
            act(f"{name}/drop_h{h}", _swap(ref, cache, [layer], "future", tpf, heads=rest, num_heads=heads))
    return out


def run_headko_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, still_name: str,
                    layer: int, heads: Sequence[int], sigma: float, decode: Callable, prefix_steps: int) -> UnitOut:
    """Does one head of read layer ``layer`` shape how much of an imagined motion is executed? Each render
    (``scripted[name]["latents"]``, injected at ``sigma``) is read as usual (``<name>/full``) and with head h of that
    layer given the still render's future K/V instead (``<name>/minus_h<h>``), every other head and layer unchanged."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    tpf, num_heads = base.tokens_per_frame, runner.num_heads
    caches = {n: runner.video(prepared, VideoSource(future_x0=r["latents"][:, :, 1:], sigma=float(sigma)),
                              action_seed=seed)["cache"] for n, r in scripted.items()}
    still = caches[still_name]
    for name, cache in caches.items():
        variants = {"full": cache} | {f"minus_h{h}": _swap(cache, still, [layer], "future", tpf, heads=[h],
                                                            num_heads=num_heads) for h in heads}
        for tag, c in variants.items():
            actions = runner.run(prepared, seed=seed, cache_override=c).actions
            rows.add("headko", f"{name}/{tag}", actions)
            out.arrays[f"{name}/{tag}"] = np.asarray(decode(actions), np.float32)
    return out


# ---------------------------------------------------------------- steering vectors and superposition


def future_v_delta(moving: list, still: list, tpf: int) -> dict:
    """Frame-pooled future V difference: layer -> [F, C] float32 CPU, the mean over each future latent frame's
    tokens of V(moving) - V(still)."""
    out = {}
    for layer, (m, s) in enumerate(zip(moving, still)):
        if m is None:
            continue
        d = m["v"][0, tpf:].float() - s["v"][0, tpf:].float()                   # [F*N, C]
        out[layer] = reduce(d, "(f n) c -> f c", "mean", n=tpf).cpu()           # [F, C]
    return out


def add_future_v(cache: list, delta: dict, alpha: float, tpf: int) -> list:
    """New cache: ``alpha * delta[layer][f]`` added to V of every token of future latent frame f (K unchanged)."""
    out = []
    for layer, entry in enumerate(cache):
        if entry is None:
            out.append(entry)
            continue
        v = entry["v"]                                                          # [1, S, C]
        d = repeat(delta[layer].to(v.device), "f c -> 1 (f n) c", n=tpf)       # [1, F*N, C]
        new = v.clone()
        new[:, tpf:] = (v[:, tpf:].float() + float(alpha) * d).to(v.dtype)
        out.append({**entry, "v": new})
    return out


def run_steer_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, still_name: str,
                   deltas: dict, alphas: Sequence[float], sigma: float, decode: Callable, prefix_steps: int) -> UnitOut:
    """Does a pooled motion vector in future V, with no picture, move the arm? ``scripted[name]["latents"]`` are the
    still render and the motion renders of this scene, injected at ``sigma``. ``deltas[source][name]`` are
    frame-pooled V differences (future_v_delta) from elsewhere; ``own`` (this scene's) is added here. Each is added
    to the still render's cache at every alpha (``<name>/<source>/a<alpha>``) and to the native cache
    (``<name>/<source>/native_a<alpha>``, alpha +-1). Ceilings: the render (``<name>/direct``) and its future V alone
    (``<name>/v_swap``). Decoded commands."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    cond, tpf = runner.condition_layers, base.tokens_per_frame
    caches = {n: runner.video(prepared, VideoSource(future_x0=r["latents"][:, :, 1:], sigma=float(sigma)),
                              action_seed=seed)["cache"] for n, r in scripted.items()}
    still, native = caches[still_name], runner.video(prepared, VideoSource(), action_seed=seed)["cache"]
    moving = [n for n in caches if n != still_name]

    def act(tag, cache):
        actions = runner.run(prepared, seed=seed, cache_override=cache).actions
        rows.add("steer", tag, actions)
        out.arrays[tag] = np.asarray(decode(actions), np.float32)

    act(f"{still_name}/direct", still)
    for n in moving:
        act(f"{n}/direct", caches[n])
        act(f"{n}/v_swap", _swap(still, caches[n], cond, "future", tpf, component="v"))
    sources = {"own": {n: future_v_delta(caches[n], still, tpf) for n in moving}} | deltas
    for src, by_name in sources.items():
        for n, delta in by_name.items():
            for a in alphas:
                act(f"{n}/{src}/a{a:g}", add_future_v(still, delta, a, tpf))
            for a in (-1.0, 1.0):
                act(f"{n}/{src}/native_a{a:g}", add_future_v(native, delta, a, tpf))
    zero = runner.run(prepared, seed=seed, cache_override=add_future_v(still, sources["own"][moving[0]], 0.0, tpf))
    out.checks["alpha0_is_still"] = bool(np.array_equal(np.asarray(decode(zero.actions), np.float32),
                                                        out.arrays[f"{still_name}/direct"]))
    out.arrays |= {f"delta_norm/{n}": np.asarray([[float(d.norm()) for d in delta.values()]], np.float32)
                   for n, delta in sources["own"].items()}
    return out


def run_mix_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, scripted: dict, ends: tuple[str, str],
                 alphas: Sequence[float], sigma: float, decode: Callable, prefix_steps: int) -> UnitOut:
    """Do imagined motions add like vectors in K/V? The future K/V (``kv``) or V only (``v``) of render ``ends[0]``
    are interpolated toward render ``ends[1]`` by alpha at every read layer (``<comp>/a<alpha>``); every render in
    ``scripted`` (e.g. one whose commands are the two motions' midpoint) is also read as usual (``<name>/direct``)."""
    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    cond, tpf = runner.condition_layers, base.tokens_per_frame
    caches = {n: runner.video(prepared, VideoSource(future_x0=r["latents"][:, :, 1:], sigma=float(sigma)),
                              action_seed=seed)["cache"] for n, r in scripted.items()}

    def act(tag, cache):
        actions = runner.run(prepared, seed=seed, cache_override=cache).actions
        rows.add("mix", tag, actions)
        out.arrays[tag] = np.asarray(decode(actions), np.float32)

    for n, cache in caches.items():
        act(f"{n}/direct", cache)
    a, b = ends
    for comp in ("kv", "v"):
        for alpha in alphas:
            act(f"{comp}/a{alpha:g}", interpolate_cache(caches[a], caches[b], KVIntervention(cond, comp, alpha, "future"),
                                                        first_frame_tokens=tpf))
    out.checks["alpha0_is_first_end"] = bool(np.array_equal(out.arrays["kv/a0"], out.arrays[f"{a}/direct"]))
    return out


def run_dream_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, images: dict, decode: Callable,
                   prefix_steps: int) -> UnitOut:
    """Eyes closed: the chunk planned at a later real state (``prepared``: its image and proprio) with the present
    image replaced by each uint8 [H, W, 3] model-layout image in ``images`` (``dream/<name>``), proprio kept.
    ``images["present"]`` is the real image itself (checked: same tensor, same chunk as ``base``)."""
    import torch

    out = UnitOut()
    base = runner.run(prepared, seed=seed)
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    out.arrays["base"] = np.asarray(decode(base.actions), np.float32)
    like, present = prepared.image, images["present"].astype(np.int16)
    for name, rgb in images.items():
        image = rgb_to_image(rgb, like)
        if name == "present":
            out.checks["present_image_roundtrip"] = bool(torch.equal(image, like))
        actions = runner.run(replace(prepared, image=image), seed=seed).actions
        rows.add("dream", name, actions)
        out.arrays[f"dream/{name}"] = np.asarray(decode(actions), np.float32)
        out.arrays[f"pixdiff/{name}"] = np.float32(np.abs(rgb.astype(np.int16) - present).mean())
    out.checks["present_matches_base"] = bool(np.array_equal(out.arrays["dream/present"], out.arrays["base"]))
    return out


# ---------------------------------------------------------------- content x encoding instruction


@dataclass(frozen=True)
class ContentPlan:
    sigmas: tuple[float, ...] = (0.9, 0.7, 0.5, 0.3, 0.1)
    sources: tuple[str, ...] = ("real", "gen", "x0")
    round_trip: bool = True
    content_seed_offset: int = 2000      # gen / x0 content from another video seed than the poles' (no seed match)
    edit_sigmas: tuple[float, ...] = (0.7, 0.5, 0.3)   # T-C: real futures recorded in a render-edited scene


def run_content_unit(runner: FutureRunner, prepared, *, unit: dict, seed: int, donors: Sequence[str], real: dict,
                     edited: dict, plan: ContentPlan, decode: Callable | None, prefix_steps: int) -> UnitOut:
    """Future content x the instruction used to encode it, with the action text fixed.

    Recipient: the scene told B (``prepared.prompt``). For each donor instruction A, only the future tokens of the
    recipient's native cache are replaced, by a video pass that encodes content X of A or B (``real`` recorded
    frames, ``gen`` the model's generated video, ``x0`` its one-step estimate; ``gen_rt`` = gen through pixels)
    noised to sigma, under instruction E in {A, B, empty} (empty = the prompt template with no task text). Current-
    frame tokens and the action text stay B. ``steer`` is toward native-A from native-B (0 = acts as told B, 1 = as
    told A). ``real[prompt]`` = latents; run with an action seed != the capture seed, so no source is seed-matched.
    ``edited[(prompt, edit)]`` = latents of the same executed chunk recorded with a render-only scene edit (T-C):
    cells ``real@<edit>`` with E = B at ``plan.edit_sigmas``.
    """
    out = UnitOut()
    cond = runner.condition_layers
    b = prepared.prompt
    base = runner.run(prepared, seed=seed)
    tpf = base.tokens_per_frame
    out.checks["matches_native"] = bool(np.array_equal(np.asarray(base.actions),
                                                       np.asarray(runner.native(prepared, seed=seed))))
    rows = Rows(unit, base.actions, decode, prefix_steps, out)
    floor = runner.run(prepared, seed=seed, source=VideoSource(seed=seed + 1000)).actions
    hidden = runner.run(prepared, seed=seed, mask_transform=lambda m, v: knockout_masks(
        m, video_seq_len=v, tokens=slice(tpf, v), layers=cond)).actions
    cs = seed + plan.content_seed_offset
    imagined = lambda p: runner.video(prepared, VideoSource(prompt=p, seed=cs), action_seed=seed,  # noqa: E731
                                      want_x0=True)["x0"][:, :, 1:]
    gen = {b: runner.generate_video(prepared, seed=cs)}
    content = {"real": {p: r[:, :, 1:] for p, r in real.items()}, "gen": {b: gen[b][:, :, 1:]},
               "x0": {b: imagined(b)}}
    for (p, edit), r in edited.items():
        content.setdefault(f"real@{edit}", {})[p] = r[:, :, 1:]
    edits = sorted({edit for _, edit in edited})

    def splice(source):
        donor = runner.video(prepared, source, action_seed=seed)["cache"]
        return runner.run(prepared, seed=seed, cache_override=_swap(base.cache, donor, cond, "future", tpf)).actions

    out.arrays["native_b"] = np.asarray(base.actions, dtype=np.float32)
    s1_native, s1_transplant = True, True
    for index, a in enumerate(donors, start=1):
        if "real" in plan.sources and not (a in real and b in real):
            raise ValueError(f"real futures missing for {unit['unit_id']}: need {a!r} and {b!r}")
        native_a = runner.run(prepared, seed=seed, prompt=a, source=VideoSource(prompt=a))
        target, tag = native_a.actions, f"p{index}"
        common = dict(donor_prompt=a, donor_index=index)
        rows.add("content_ref", f"{tag}/native_a", target, target=target, **common)
        rows.add("content_ref", f"{tag}/video_seed_floor", floor, target=target, **common)
        rows.add("content_ref", f"{tag}/future_hidden", hidden, target=target, **common)
        out.arrays[f"{tag}/native_a"] = np.asarray(target, dtype=np.float32)
        gen[a] = runner.generate_video(prepared, seed=cs, prompt=a)
        content["gen"][a], content["x0"][a] = gen[a][:, :, 1:], imagined(a)
        transplant = runner.run(prepared, seed=seed,
                                cache_override=_swap(base.cache, native_a.cache, cond, "future", tpf)).actions
        if plan.round_trip:
            content.setdefault("gen_rt", {})
            for p in (a, b):
                if p not in content["gen_rt"]:
                    content["gen_rt"][p] = runner.encode_frames(runner.decode(gen[p]))[:, :, 1:]
                    out.checks[f"gen_rt_rel_diff/{'B' if p == b else tag}"] = float(
                        (content["gen_rt"][p] - content["gen"][p]).norm() / content["gen"][p].norm())
        encs = {"A": a, "B": b, "empty": ""}
        cells = [("real", 1.0, x, e) for x in "AB" for e in encs]
        cells += [(src, s, x, e) for src in plan.sources for s in plan.sigmas for x in "AB" for e in encs]
        if plan.round_trip:
            cells += [("gen_rt", s, x, "B") for s in plan.sigmas for x in "AB"]
        cells += [(f"real@{edit}", s, x, "B") for edit in edits for s in plan.edit_sigmas for x in "AB"]
        s1 = {}
        for src, sigma, x, e in cells:
            future = content[src][a if x == "A" else b]
            actions = splice(VideoSource(prompt=encs[e], future_x0=future, sigma=float(sigma)))
            name = f"{tag}/{src}/s{sigma:g}/content{x}/enc{e}"
            rows.add("content", name, actions, target=target, source=src, sigma=float(sigma), content=x, enc=e,
                     **common)
            out.arrays[name] = np.asarray(actions, dtype=np.float32)
            if sigma == 1.0:
                s1[(x, e)] = np.asarray(actions)
        s1_native &= bool(np.array_equal(s1[("B", "B")], np.asarray(base.actions)))
        s1_transplant &= bool(np.array_equal(s1[("B", "A")], np.asarray(transplant)))
    out.arrays["video_seed_floor"] = np.asarray(floor, dtype=np.float32)
    out.arrays["future_hidden"] = np.asarray(hidden, dtype=np.float32)
    out.checks["sigma1_encB_is_native"] = s1_native
    out.checks["sigma1_encA_is_future_transplant"] = s1_transplant
    return out
