"""Faster-WAM future K/V intervention experiments (layer swaps, alpha sweeps, ID vs OOD).

Seed separation. Native ``infer_action_one_pass_future_cache(seed=s)`` draws
both the video-latent noise and the action-latent noise from ``s``. To change
the imagined future while holding action noise fixed, we capture the donor
cache from a native run at the donor seed, then run at the recipient seed and
replace the recipient's cache with a mixture. The cache is the only path from
video noise to the action expert, so this is equivalent to independent seeds.

Everything here is open-loop: one observation in, one action chunk out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from wam_interp.experiments.action_metrics import action_deviation, decoded_deviation, response_shape, steering
from wam_interp.models.fasterwam.kv_cache import (
    KVIntervention,
    cache_difference,
    caches_equal,
    intercept_video_kv_cache,
    interpolate_cache,
    knockout_masks,
    mean_ablate_cache,
    region_slice,
    replace_cache,
    scale_cache,
)
from wam_interp.types import InferenceRequest

DEFAULT_ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
ALL = "all"


@dataclass(frozen=True)
class KVSettings:
    action_horizon: int = 32
    num_video_frames: int = 9
    num_inference_steps: int = 10
    prefix_steps: int = 10
    rand_device: str = "cpu"


@dataclass
class InferOutput:
    actions: Any                 # [T, D] float32 CPU tensor (normalized)
    native: list                 # cache the model computed this call
    used: list                   # cache the action path received
    consumed_steps: int          # forward_action_with_video_cache calls seen
    consumed_ok: bool            # every call received exactly ``used``


class KVSession:
    """One loaded Faster-WAM adapter plus fixed inference settings."""

    def __init__(self, adapter: Any, settings: KVSettings = KVSettings()):
        self.adapter = adapter
        self.model = adapter.model
        self.settings = settings
        self.condition_layers = tuple(int(i) for i in self.model.mot.condition_layers)
        self.calls = 0

    def infer(self, prepared, seed: int, transform: Callable[[list], list] | None = None,
              mask_transform: Callable[[list, int], list] | None = None) -> InferOutput:
        s = self.settings
        box: dict[str, Any] = {}
        consumed: list = []

        def on_native(cache):
            box["native"] = cache

        def wrapped(native):
            box["used"] = transform(native)
            return box["used"]

        request = InferenceRequest(prepared, condition="one_pass_future_cache", action_horizon=s.action_horizon,
                                   num_video_frames=s.num_video_frames, num_inference_steps=s.num_inference_steps,
                                   seed=int(seed), rand_device=s.rand_device)
        with intercept_video_kv_cache(self.model, wrapped if transform else None, on_native=on_native,
                                      on_consumed=consumed.append, mask_transform=mask_transform):
            result = self.adapter.predict_action(request)
        self.calls += 1
        used = box.get("used", box["native"])
        ok = len(consumed) == s.num_inference_steps and all(c is used for c in consumed)
        return InferOutput(result.actions, box["native"], used, len(consumed), ok)

    def first_frame_tokens(self, cache: list) -> int:
        seq_len = int(next(e for e in cache if e is not None)["k"].shape[1])
        latent_frames = (self.settings.num_video_frames - 1) // int(self.model.vae.temporal_downsample_factor) + 1
        if seq_len % latent_frames:
            raise ValueError(f"video tokens {seq_len} are not divisible by {latent_frames} latent frames")
        return seq_len // latent_frames

    def decode(self, actions):
        post = getattr(self.adapter, "postprocess_actions", None)
        return None if post is None else post(actions, environment="libero")


@dataclass(frozen=True)
class KVPlan:
    """What to run for each (observation, action seed) unit."""

    layer_sweep: bool = True
    alpha_sweep: bool = True
    components: tuple[str, ...] = ("k", "v", "kv")
    layers: tuple[int, ...] | None = None          # layer-sweep targets; None = all condition layers
    alpha_layers: tuple[int, ...] | None = None    # alpha-sweep targets; None = same as ``layers``
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    interp_modes: tuple[str, ...] = ("linear",)    # add "norm" for the norm-preserving control
    cross_observation: bool = False                # donor = another observation, same seed
    focus_layers: tuple[int, ...] | None = None    # single layers for region/necessity/patch runs; None = all
    reduced: bool = False                          # OOD mode: kv swaps + all-layer k/v/kv only
    floor: bool = True                             # alpha=0.01 nudge: numerical sensitivity floor
    instruction_donors: tuple[str, ...] = ()       # counterfactual instructions, same scene and seed
    necessity: bool = False                        # attention knockout and mean ablation by region


@dataclass
class UnitResult:
    rows: list[dict] = field(default_factory=list)
    actions: dict[str, np.ndarray] = field(default_factory=dict)
    cache_rows: list[dict] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)


def _layer_label(layers: Sequence[int], condition_layers: Sequence[int]):
    return ALL if tuple(layers) == tuple(condition_layers) else int(layers[0])


class _Recorder:
    """Appends metric rows measured against one baseline chunk."""

    def __init__(self, session: KVSession, unit: dict, action_seed: int, baseline: InferOutput, out: UnitResult):
        self.session, self.unit, self.seed, self.base, self.out = session, unit, action_seed, baseline, out
        self.base_cmd = session.decode(baseline.actions)

    def __call__(self, experiment, condition, result: InferOutput, *, target=None, steer_from=None, **fields):
        s = self.session.settings
        row_id = f"{self.unit['unit_id']}/{experiment}/{condition}"
        row = {**self.unit, "row_id": row_id, "experiment": experiment, "condition": condition,
               "action_seed": self.seed, "donor_kind": "none", "donor_seed": None, "layer": None,
               "component": None, "alpha": None, "token_region": None, "interp": None, **fields,
               "cache_reached_action_path": result.consumed_ok, "consumed_steps": result.consumed_steps,
               "bit_identical_to_baseline": bool(np.array_equal(np.asarray(result.actions),
                                                                np.asarray(self.base.actions)))}
        row.update(action_deviation(self.base.actions, result.actions, prefix_steps=s.prefix_steps))
        if self.base_cmd is not None:
            row.update(decoded_deviation(self.base_cmd, self.session.decode(result.actions), prefix_steps=s.prefix_steps))
        if target is not None:
            origin = self.base.actions if steer_from is None else steer_from
            row.update(steering(origin, result.actions, target, prefix_steps=s.prefix_steps))
        self.out.rows.append(row)
        self.out.actions[row_id] = np.asarray(result.actions, dtype=np.float32)
        return row


def run_unit(session: KVSession, prepared, *, unit: dict, action_seed: int, donor_seed: int,
             resample_seed: int, plan: KVPlan, cross_donor_prepared=None) -> UnitResult:
    """Run every planned condition for one observation and one action seed.

    ``unit`` holds identifying fields copied into every row (obs id, task,
    perturbation, ...). Deviations are always measured against this unit's own
    no-intervention baseline at ``action_seed``.
    """
    from dataclasses import replace as dc_replace

    out = UnitResult()
    cond_layers = session.condition_layers
    layers = tuple(plan.layers) if plan.layers is not None else cond_layers
    alpha_layers = tuple(plan.alpha_layers) if plan.alpha_layers is not None else layers
    focus = tuple(plan.focus_layers) if plan.focus_layers is not None else cond_layers
    unknown = sorted(set(layers + alpha_layers + focus) - set(cond_layers))
    if unknown:
        raise ValueError(f"layers {unknown} are not condition layers {list(cond_layers)}")
    heads = int(session.model.mot.num_heads)

    base = session.infer(prepared, action_seed)
    recipient = base.native
    first_tokens = session.first_frame_tokens(recipient)
    seq_len = int(recipient[cond_layers[0]]["k"].shape[1])
    record = _Recorder(session, unit, action_seed, base, out)

    def cache_rows(donor_cache, kind, seed_value, **extra):
        for row in cache_difference(recipient, donor_cache, first_frame_tokens=first_tokens):
            out.cache_rows.append({**unit, "action_seed": action_seed, "donor_kind": kind,
                                   "donor_seed": seed_value, **extra, **row})

    def mix(spec, donor_cache):
        return lambda native: interpolate_cache(recipient, donor_cache, spec, first_frame_tokens=first_tokens,
                                                num_heads=heads)

    record("control", "no_intervention", base)
    out.checks["baseline_cache_reached_action_path"] = base.consumed_ok
    repeat = session.infer(prepared, action_seed)
    record("control", "repeat_no_intervention", repeat)
    out.checks["deterministic_repeat"] = bool(np.array_equal(np.asarray(repeat.actions), np.asarray(base.actions)))
    replay = session.infer(prepared, action_seed, lambda native: list(recipient))
    record("control", "self_replay", replay, donor_kind="self")
    out.checks["self_replay_identical"] = bool(np.array_equal(np.asarray(replay.actions), np.asarray(base.actions)))

    donor_run = session.infer(prepared, donor_seed)
    donor = donor_run.native
    record("reference", "donor_native", donor_run, donor_kind="video_seed", donor_seed=donor_seed)
    resample = session.infer(prepared, resample_seed, lambda native: list(recipient))
    record("reference", "action_seed_resample", resample, donor_seed=resample_seed)
    cache_rows(donor, "video_seed", donor_seed)
    if plan.floor:
        nudge = session.infer(prepared, action_seed, mix(KVIntervention(cond_layers, "kv", 0.01), donor))
        record("control", "nudge_a0.01", nudge, donor_kind="video_seed", donor_seed=donor_seed, layer=ALL,
               component="kv", alpha=0.01, token_region=ALL, interp="linear")

    components = plan.components
    single = [(l,) for l in layers]
    if plan.reduced:
        swap_specs = [(ls, "kv") for ls in single] + [(cond_layers, c) for c in components]
    else:
        swap_specs = [(ls, c) for c in components for ls in single + [cond_layers]]

    replaced: dict[tuple, np.ndarray] = {}
    if plan.layer_sweep or plan.reduced:
        for ls, comp in swap_specs:
            label = _layer_label(ls, cond_layers)
            res = session.infer(prepared, action_seed, lambda native, ls=ls, comp=comp: replace_cache(recipient, donor, ls, comp))
            record("layer_sweep", f"swap/L{label}/{comp}", res, donor_kind="video_seed", donor_seed=donor_seed,
                   layer=label, component=comp, alpha=1.0, token_region=ALL)
            replaced[(label, comp)] = np.asarray(res.actions)

    if plan.alpha_sweep and not plan.reduced:
        alpha0_ok, alpha1_ok = True, True
        for mode in plan.interp_modes:
            for comp in components:
                for ls in [(l,) for l in alpha_layers] + [cond_layers]:
                    label = _layer_label(ls, cond_layers)
                    for alpha in plan.alphas:
                        spec = KVIntervention(tuple(ls), comp, float(alpha), interp=mode)
                        res = session.infer(prepared, action_seed, mix(spec, donor))
                        suffix = "" if mode == "linear" else f"/{mode}"
                        row = record("alpha_sweep", f"interp/L{label}/{comp}/a{alpha:g}{suffix}", res,
                                     donor_kind="video_seed", donor_seed=donor_seed, layer=label, component=comp,
                                     alpha=float(alpha), token_region=ALL, interp=mode)
                        if alpha == 0.0:
                            alpha0_ok &= row["bit_identical_to_baseline"]
                        if alpha == 1.0 and (label, comp) in replaced:
                            alpha1_ok &= bool(np.array_equal(np.asarray(res.actions), replaced[(label, comp)]))
        out.checks["alpha0_identical_to_baseline"] = bool(alpha0_ok)
        if replaced:
            out.checks["alpha1_matches_direct_replacement"] = bool(alpha1_ok)

    regions = ("all", "first_frame", "future")
    if plan.cross_observation and cross_donor_prepared is not None:
        other = session.infer(cross_donor_prepared, action_seed).native
        cache_rows(other, "other_observation", action_seed)
        for region in regions:
            targets = [cond_layers] + ([] if plan.reduced else [(l,) for l in focus])
            for ls in targets:
                label = _layer_label(ls, cond_layers)
                res = session.infer(prepared, action_seed, mix(KVIntervention(tuple(ls), "kv", 1.0, region), other))
                record("cross_observation", f"xobs/L{label}/kv/{region}", res, donor_kind="other_observation",
                       donor_seed=action_seed, layer=label, component="kv", alpha=1.0, token_region=region)
            if plan.alpha_sweep and not plan.reduced:
                for alpha in plan.alphas:
                    res = session.infer(prepared, action_seed, mix(KVIntervention(cond_layers, "kv", float(alpha), region), other))
                    record("cross_observation_alpha", f"xobs/Lall/kv/{region}/a{alpha:g}", res,
                           donor_kind="other_observation", donor_seed=action_seed, layer=ALL, component="kv",
                           alpha=float(alpha), token_region=region)

    # Bryce Grant's counterfactual-instruction swap: same scene, same noise, other instruction.
    for index, prompt in enumerate(plan.instruction_donors):
        donor_obs = dc_replace(prepared, prompt=prompt)
        text_run = session.infer(donor_obs, action_seed)
        target = text_run.actions
        text_cache = text_run.native
        cache_rows(text_cache, "instruction", action_seed, donor_prompt=prompt)
        common = dict(donor_kind="instruction", donor_seed=action_seed, donor_prompt=prompt, donor_index=index)
        record("instruction_swap", f"p{index}/donor_native", text_run, target=target, **common)
        # Donor text reaches the action expert directly (cross-attention) but the cache stays the recipient's.
        text_only = session.infer(donor_obs, action_seed, lambda native: list(recipient))
        record("instruction_swap", f"p{index}/text_only", text_only, target=target, token_region="none", **common)
        for region in regions:
            for ls in [cond_layers] + [(l,) for l in focus]:
                label = _layer_label(ls, cond_layers)
                res = session.infer(prepared, action_seed, mix(KVIntervention(tuple(ls), "kv", 1.0, region), text_cache))
                record("instruction_swap", f"p{index}/L{label}/kv/{region}", res, target=target, layer=label,
                       component="kv", alpha=1.0, token_region=region, **common)

    if plan.necessity:
        region_names = ["future", "first_frame"] + [f"frame{i}" for i in range(1, seq_len // first_tokens)]
        for region in region_names:
            tokens = region_slice(region, seq_len, first_tokens)
            targets = [cond_layers] + ([(l,) for l in focus] if region in ("future", "first_frame") else [])
            for ls in targets:
                label = _layer_label(ls, cond_layers)
                res = session.infer(prepared, action_seed, mask_transform=lambda masks, vsl, tokens=tokens, ls=ls:
                                    knockout_masks(masks, video_seq_len=vsl, tokens=tokens, layers=ls))
                record("necessity", f"knockout/L{label}/{region}", res, layer=label, token_region=region,
                       n_tokens=tokens.stop - tokens.start)
        for region in ("future", "first_frame"):
            res = session.infer(prepared, action_seed, lambda native, region=region: mean_ablate_cache(
                recipient, cond_layers, region, first_frame_tokens=first_tokens))
            record("necessity", f"meanablate/Lall/{region}", res, layer=ALL, component="kv", token_region=region)

    out.checks["all_interventions_reached_action_path"] = all(r["cache_reached_action_path"] for r in out.rows)
    out.checks["recipient_cache_unchanged"] = caches_equal(recipient, session.infer(prepared, action_seed).native)
    return out


def run_shift_patch(session: KVSession, clean_prepared, shifted_prepared, *, unit: dict, action_seed: int,
                    donor_seed: int, resample_seed: int, focus_layers: Sequence[int] | None = None) -> UnitResult:
    """Clean <-> shifted cache patching under one photometric shift.

    Baseline is the shifted run. ``denoise`` runs the shifted input with clean
    K/V in one region and reports how far it moves toward the clean action
    (``steer``). ``noise`` runs the clean input with shifted K/V and reports how
    far it moves toward the shifted action. The camera image reaches the action
    expert only through the cache, so an all-token, all-layer denoise patch must
    reproduce the clean action exactly; that is recorded as a check.
    """
    out = UnitResult()
    cond_layers = session.condition_layers
    focus = tuple(focus_layers) if focus_layers is not None else cond_layers
    heads = int(session.model.mot.num_heads)
    shifted = session.infer(shifted_prepared, action_seed)
    clean = session.infer(clean_prepared, action_seed)
    first_tokens = session.first_frame_tokens(shifted.native)
    record = _Recorder(session, unit, action_seed, shifted, out)
    record("control", "no_intervention", shifted)
    record("reference", "clean_baseline", clean, target=clean.actions)
    resample = session.infer(shifted_prepared, resample_seed, lambda native: list(shifted.native))
    record("reference", "action_seed_resample", resample, donor_seed=resample_seed)
    seed_donor = session.infer(shifted_prepared, donor_seed).native
    swap = session.infer(shifted_prepared, action_seed, lambda native: replace_cache(shifted.native, seed_donor, cond_layers, "kv"))
    record("layer_sweep", "swap/Lall/kv", swap, donor_kind="video_seed", donor_seed=donor_seed, layer=ALL,
           component="kv", alpha=1.0, token_region=ALL)
    for region in ("all", "first_frame", "future"):
        for ls in [cond_layers] + [(l,) for l in focus]:
            label = _layer_label(ls, cond_layers)
            spec = KVIntervention(tuple(ls), "kv", 1.0, region)
            res = session.infer(shifted_prepared, action_seed, lambda native, spec=spec: interpolate_cache(
                shifted.native, clean.native, spec, first_frame_tokens=first_tokens, num_heads=heads))
            record("shift_patch", f"denoise/L{label}/{region}", res, target=clean.actions, layer=label,
                   component="kv", token_region=region, donor_kind="clean")
            if label == ALL and region == "all":
                out.checks["image_enters_only_through_cache"] = bool(
                    np.array_equal(np.asarray(res.actions), np.asarray(clean.actions)))
        spec = KVIntervention(cond_layers, "kv", 1.0, region)
        res = session.infer(clean_prepared, action_seed, lambda native, spec=spec: interpolate_cache(
            clean.native, shifted.native, spec, first_frame_tokens=first_tokens, num_heads=heads))
        record("shift_patch", f"noise/Lall/{region}", res, target=shifted.actions, steer_from=clean.actions,
               layer=ALL, component="kv", token_region=region, donor_kind="shifted")
    out.checks["all_interventions_reached_action_path"] = all(r["cache_reached_action_path"] for r in out.rows)
    return out


class ClosedLoopKVAdapter:
    """LIBERO evaluation adapter that applies one intervention on every inference call.

    ``spec`` swaps cache entries toward a donor built per call from:
    ``donor="seed"`` (same observation, seed + offset), ``"observation"`` (a
    fixed prepared observation, same seed) or ``"prompt"`` (same observation and
    seed, ``donor_prompt``). ``knockout_region`` hides those video tokens from
    action queries; ``ablate_region`` replaces them with their token mean.
    ``recipient_prompt`` replaces the instruction the model is given.
    With nothing set the unmodified model runs through the same code path.
    """

    def __init__(self, base: Any, spec: KVIntervention | None = None, *, donor: str = "seed",
                 donor_seed_offset: int = 1000, donor_observation=None, donor_prompt: str | None = None,
                 recipient_prompt: str | None = None, knockout_region: str | None = None,
                 knockout_layers: Sequence[int] | None = None, ablate_region: str | None = None,
                 num_video_frames: int = 9, observation_shift: tuple[str, int] | None = None,
                 scale: tuple[str, str, float] | None = None):
        if spec is not None and donor not in ("seed", "observation", "prompt", "clean"):
            raise ValueError(f"unknown donor {donor!r}")
        if donor == "observation" and spec is not None and donor_observation is None:
            raise ValueError("donor='observation' needs donor_observation")
        if donor == "prompt" and spec is not None and not donor_prompt:
            raise ValueError("donor='prompt' needs donor_prompt")
        if donor == "clean" and spec is not None and observation_shift is None:
            raise ValueError("donor='clean' needs observation_shift")
        self.base, self.model, self.spec, self.donor = base, base.model, spec, donor
        self.donor_seed_offset = int(donor_seed_offset)
        self.donor_observation, self.donor_prompt = donor_observation, donor_prompt
        self.recipient_prompt = recipient_prompt
        self.knockout_region, self.ablate_region = knockout_region, ablate_region
        self.knockout_layers = tuple(knockout_layers) if knockout_layers else tuple(base.model.mot.condition_layers)
        self.num_video_frames = int(num_video_frames)
        self.shift = ObservationShift(observation_shift) if observation_shift else None
        if scale is not None and (scale[1] not in ("k", "v") or spec is not None):
            raise ValueError("scale must be (region, 'k'|'v', factor) and cannot be combined with spec")
        self.scale = scale
        self.name = getattr(base, "name", "fasterwam")

    def inference_defaults(self):
        return self.base.inference_defaults()

    def prepare_observation(self, observation):
        from dataclasses import replace as dc_replace

        if self.shift is not None:
            clean, shifted = self.shift(self.base, observation)
            self._clean = clean if self.recipient_prompt is None else dc_replace(clean, prompt=self.recipient_prompt)
            prepared = shifted
        else:
            prepared = self.base.prepare_observation(observation)
        return prepared if self.recipient_prompt is None else dc_replace(prepared, prompt=self.recipient_prompt)

    def postprocess_actions(self, actions, *, environment):
        return self.base.postprocess_actions(actions, environment=environment)

    def predict_action(self, request, recorder=None):
        from dataclasses import replace as dc_replace

        if self.spec is None and self.knockout_region is None and self.ablate_region is None and self.scale is None:
            return self.base.predict_action(request, recorder)
        latent_frames = (request.num_video_frames - 1) // int(self.model.vae.temporal_downsample_factor) + 1
        layers = tuple(self.model.mot.condition_layers)
        transform, mask_transform = None, None
        if self.spec is not None:
            if self.donor == "seed":
                donor_request = dc_replace(request, seed=int(request.seed) + self.donor_seed_offset)
            elif self.donor == "observation":
                donor_request = dc_replace(request, observation=self.donor_observation)
            elif self.donor == "clean":
                donor_request = dc_replace(request, observation=self._clean)
            else:
                donor_request = dc_replace(request, observation=dc_replace(request.observation, prompt=self.donor_prompt))
            box: dict[str, list] = {}
            with intercept_video_kv_cache(self.model, on_native=lambda c: box.setdefault("cache", c)):
                self.base.predict_action(donor_request)
            donor_cache, spec = box["cache"], self.spec

            def transform(native):
                tokens = int(native[layers[0]]["k"].shape[1]) // latent_frames
                return interpolate_cache(native, donor_cache, spec, first_frame_tokens=tokens,
                                         num_heads=int(self.model.mot.num_heads))
        elif self.ablate_region is not None:
            def transform(native):
                tokens = int(native[layers[0]]["k"].shape[1]) // latent_frames
                return mean_ablate_cache(native, layers, self.ablate_region, first_frame_tokens=tokens)
        elif self.scale is not None:
            region, component, factor = self.scale

            def transform(native):
                tokens = int(native[layers[0]]["k"].shape[1]) // latent_frames
                return scale_cache(native, layers, region, first_frame_tokens=tokens,
                                   **{f"{component}_scale": float(factor)})
        if self.knockout_region is not None:
            def mask_transform(masks, video_seq_len):
                tokens = region_slice(self.knockout_region, video_seq_len, video_seq_len // latent_frames)
                return knockout_masks(masks, video_seq_len=video_seq_len, tokens=tokens, layers=self.knockout_layers)
        with intercept_video_kv_cache(self.model, transform, mask_transform=mask_transform):
            result = self.base.predict_action(request, recorder)
        result.metadata["kv_intervention"] = {
            "spec": None if self.spec is None else {"layers": list(self.spec.layers), "component": self.spec.component,
                                                     "alpha": self.spec.alpha, "token_region": self.spec.token_region},
            "donor": self.donor if self.spec is not None else None, "donor_prompt": self.donor_prompt,
            "recipient_prompt": self.recipient_prompt, "knockout_region": self.knockout_region,
            "ablate_region": self.ablate_region, "donor_seed_offset": self.donor_seed_offset,
            "observation_shift": None if self.shift is None else list(self.shift.spec),
            "scale": None if self.scale is None else list(self.scale)}
        return result


class ObservationShift:
    """Photometric camera shift applied to raw observations; returns (clean, shifted) prepared inputs.

    Each call uses a new perturbation seed, so pixel noise differs frame to frame.
    """

    def __init__(self, spec: tuple[str, int]):
        self.spec = (str(spec[0]), int(spec[1]))
        self.calls = 0

    def __call__(self, base, observation):
        from wam_interp.experiments.photometric import perturb_observation

        self.calls += 1
        clean = base.prepare_observation(observation)
        shifted = base.prepare_observation(perturb_observation(observation, *self.spec, seed=self.calls))
        return clean, shifted


class FutureControlAdapter:
    """Closed-loop inference through ``FutureRunner`` with a changed video pass.

    ``denoise_steps``: the model's own video denoising before the cache pass.
    ``average_n``: mean cache over video seeds ``seed + offset * j``, j < n (n=1 is native).
    ``stale_every``: recompute the cache only every n-th inference call of an
    episode and reuse it in between (the action expert still gets fresh proprio).
    ``eyes``: what every call after an episode's first sees in place of the camera image (proprio stays real):
    "frozen", the episode's first image; "delayed", the camera image the previous call saw (one replan old);
    "dream", frame ``eyes_frame`` (replan interval / video stride) of the decoded video the previous call generated
    from what it saw, i.e. eyes closed after t = 0. Each call's metadata
    gets ``eye_gap``: mean |image used - camera image| in gray levels, whole image and left / right halves.
    With defaults it reproduces native inference. ``recorder`` (a ``TrajRecorder``)
    sees every episode start, env step and replan.
    """

    def __init__(self, base: Any, runner: Any, *, denoise_steps: int = 0, average_n: int = 1, stale_every: int = 1,
                 recipient_prompt: str | None = None, seed_offset: int = 1000,
                 observation_shift: tuple[str, int] | None = None, eyes: str = "camera", eyes_frame: int = 0):
        if average_n < 1 or stale_every < 1:
            raise ValueError("average_n and stale_every must be >= 1")
        if eyes not in ("camera", "frozen", "delayed", "dream"):
            raise ValueError(f"unknown eyes {eyes!r}")
        if eyes != "camera" and (denoise_steps, average_n, stale_every, observation_shift) != (0, 1, 1, None):
            raise ValueError("eyes needs the native video pass")
        if eyes == "dream" and eyes_frame < 1:
            raise ValueError("eyes='dream' needs eyes_frame >= 1")
        self.eyes, self.eyes_frame = eyes, int(eyes_frame)
        self.base, self.model, self.runner = base, base.model, runner
        self.denoise_steps, self.average_n, self.stale_every = int(denoise_steps), int(average_n), int(stale_every)
        self.recipient_prompt, self.seed_offset = recipient_prompt, int(seed_offset)
        self.shift = ObservationShift(observation_shift) if observation_shift else None
        self.name = getattr(base, "name", "fasterwam")
        self.recorder = None
        self.begin_episode(None)

    def inference_defaults(self):
        return self.base.inference_defaults()

    def begin_episode(self, observation):
        self._calls, self._cache, self._eye, self._seen = 0, None, None, None
        if self.recorder is not None:
            self.recorder.begin(observation)

    def observe_step(self, observation, action):
        if self.recorder is not None:
            self.recorder.step(observation)

    def prepare_observation(self, observation):
        from dataclasses import replace as dc_replace

        if self.shift is not None:
            self._clean, prepared = self.shift(self.base, observation)    # clean kept for the recorder
        else:
            prepared = self.base.prepare_observation(observation)
        if self.recipient_prompt is not None:
            prepared = dc_replace(prepared, prompt=self.recipient_prompt)
        self._seen = None
        if self._eye is not None:                                  # eyes closed: keep the camera image for eye_gap
            self._seen, prepared = prepared.image, dc_replace(prepared, image=self._eye)
        return prepared

    def postprocess_actions(self, actions, *, environment):
        return self.base.postprocess_actions(actions, environment=environment)

    def predict_action(self, request, recorder=None):
        from wam_interp.experiments.fasterwam_future import VideoSource
        from wam_interp.types import InferenceResult

        r = self.runner
        if (request.action_horizon, request.num_video_frames, request.num_inference_steps) != (
                r.action_horizon, r.num_video_frames, r.num_inference_steps):
            raise ValueError("request settings differ from the FutureRunner's")
        seed = int(request.seed)
        fresh = self._cache is None or self._calls % self.stale_every == 0
        if fresh:
            seeds = tuple(seed + self.seed_offset * j for j in range(self.average_n)) if self.average_n > 1 else ()
            out = r.run(request.observation, seed=seed, source=VideoSource(denoise_steps=self.denoise_steps,
                                                                           average_seeds=seeds),
                        want_x0=self.recorder is not None)
            self._cache = out.cache
            if self.recorder is not None:
                self.recorder.replan(request.observation, seed, out, self._clean if self.shift is not None else None)
        else:
            out = r.run(request.observation, seed=seed, cache_override=self._cache)
        gap = None
        if self.eyes != "camera":
            from wam_interp.experiments.fasterwam_future import rgb_to_image

            image = request.observation.image
            if self._seen is not None:
                diff = (image.float() - self._seen.float()).abs() * 127.5      # gray levels, [..., 3, H, W]
                half = diff.shape[-1] // 2
                gap = {"all": float(diff.mean()), "left": float(diff[..., :half].mean()),
                       "right": float(diff[..., half:].mean())}
            if self.eyes == "dream":
                frames = r.decode(r.generate_video(request.observation, seed=seed))    # uint8 [T, H, W, 3]
                self._eye = rgb_to_image(frames[self.eyes_frame], image)
            elif self.eyes == "delayed":
                self._eye = image if self._seen is None else self._seen
            elif self._eye is None:
                self._eye = image
        self._calls += 1
        metadata = {"backend": self.name, "seed": seed, "future_control": {
            "denoise_steps": self.denoise_steps, "average_n": self.average_n, "stale_every": self.stale_every,
            "fresh_cache": fresh, "recipient_prompt": self.recipient_prompt,
            "observation_shift": None if self.shift is None else list(self.shift.spec), "eyes": self.eyes},
            "eye_gap": gap}
        return InferenceResult(actions=out.actions, metadata=metadata, trace=[])


class SwitchingAdapter:
    """Use ``before`` until ``switch_step`` policy steps have run, then ``after`` (mid-episode switch)."""

    def __init__(self, before: Any, after: Any, switch_step: int):
        self.before, self.after, self.switch_step = before, after, int(switch_step)
        self.model = getattr(before, "model", None)
        self.name = getattr(before, "name", "fasterwam")
        self.steps = 0

    def _active(self):
        return self.before if self.steps < self.switch_step else self.after

    def inference_defaults(self):
        return self.before.inference_defaults()

    def begin_episode(self, observation):
        self.steps = 0
        for part in (self.before, self.after):
            hook = getattr(part, "begin_episode", None)
            if callable(hook):
                hook(observation)

    def observe_step(self, observation, action):
        self.steps += 1
        for part in (self.before, self.after):
            hook = getattr(part, "observe_step", None)
            if callable(hook):
                hook(observation, action)

    def prepare_observation(self, observation):
        return self._active().prepare_observation(observation)

    def predict_action(self, request, recorder=None):
        result = self._active().predict_action(request, recorder)
        result.metadata["switch"] = {"phase": "before" if self._active() is self.before else "after",
                                     "policy_steps": self.steps, "switch_step": self.switch_step}
        return result

    def postprocess_actions(self, actions, *, environment):
        return self.before.postprocess_actions(actions, environment=environment)


# ---------------------------------------------------------------------------
# Summaries (plain numpy, so analysis needs no extra dependencies)


def cluster_bootstrap_ci(values: Sequence[float], clusters: Sequence[Any], *, n_boot: int = 2000,
                         seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI of the mean, resampling whole clusters (observations)."""
    values = np.asarray(values, dtype=np.float64)
    keys = np.asarray([str(c) for c in clusters])
    groups = [values[keys == k] for k in np.unique(keys)]
    if len(groups) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means.append(np.concatenate([groups[i] for i in pick]).mean())
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def summarize(rows: Iterable[dict], keys: Sequence[str], metric: str, *, cluster: str = "obs_id") -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    table = []
    for key, members in groups.items():
        vals = [m[metric] for m in members if m.get(metric) is not None and np.isfinite(m[metric])]
        if not vals:
            continue
        lo, hi = cluster_bootstrap_ci(vals, [m[cluster] for m in members if m.get(metric) is not None
                                             and np.isfinite(m[metric])])
        table.append({**dict(zip(keys, key)), "metric": metric, "n": len(vals), "mean": float(np.mean(vals)),
                      "std": float(np.std(vals)), "ci_low": lo, "ci_high": hi})
    return table


def alpha_response_shapes(rows: Iterable[dict], metric: str = "mean_step_l2",
                          experiment: str = "alpha_sweep") -> list[dict]:
    """One response-shape record per (unit, layer, component, region, interp) alpha curve."""
    curves: dict[tuple, dict[float, float]] = {}
    for row in rows:
        if row["experiment"] != experiment:
            continue
        key = (row["unit_id"], row["obs_id"], str(row["layer"]), row["component"], row["token_region"],
               row.get("interp") or "linear")
        curves.setdefault(key, {})[row["alpha"]] = row[metric]
    shapes = []
    for (unit_id, obs_id, layer, comp, region, interp), curve in curves.items():
        alphas = sorted(curve)
        shapes.append({"unit_id": unit_id, "obs_id": obs_id, "layer": layer, "component": comp,
                       "token_region": region, "interp": interp, "metric": metric,
                       **response_shape(alphas, [curve[a] for a in alphas])})
    return shapes


# ---------------------------------------------------------------------------
# Random-weight model for CPU smoke tests. Produces no scientific results.


def build_tiny_fasterwam(seed: int = 0, condition_layers: Sequence[int] = (0, 2), num_layers: int = 3):
    """A real ``FasterWAM`` (SparseMoT, interval_weighted_sum fusion) with tiny random weights."""
    from types import SimpleNamespace

    import torch

    from wam_interp.models.fasterwam.model_code.fasterwam import FasterWAM
    from wam_interp.models.fasterwam.model_code.sparse_action_dit import SparseActionDiT
    from wam_interp.models.fasterwam.model_code.sparse_mot import SparseMoT
    from wam_interp.models.fasterwam.model_code.wan_video_dit import WanVideoDiT

    class TinyVAE(torch.nn.Module):
        temporal_downsample_factor = 4
        upsampling_factor = 8
        model = SimpleNamespace(z_dim=4)

        def encode(self, videos, **kwargs):
            video = videos[0].float()  # [3, T, H, W] in [-1, 1]; T = 1 + 4k (causal: frame 0 alone)
            pooled = [torch.nn.functional.avg_pool2d(video[:, t], 8) for t in range(video.shape[1])]
            groups = [pooled[0]] + [torch.stack(pooled[t:t + 4]).mean(0) for t in range(1, len(pooled), 4)]
            latent = torch.stack([torch.cat([p, p.mean(0, keepdim=True)]) for p in groups], dim=1)
            return latent.unsqueeze(0)  # [1, 4, T', H/8, W/8]

        def decode(self, latents, **kwargs):
            frames = []
            for index in range(latents.shape[2]):
                image = torch.nn.functional.interpolate(latents[0, :3, index].float().unsqueeze(0), scale_factor=8)
                frames += [image[0]] * (1 if index == 0 else 4)
            return torch.stack(frames, dim=1).unsqueeze(0).clamp(-1, 1)  # [1, 3, T, H, W]

    torch.manual_seed(seed)
    common = dict(hidden_dim=48, ffn_dim=64, text_dim=16, freq_dim=16, eps=1e-6, num_heads=2,
                  attn_head_dim=24, num_layers=num_layers)
    video = WanVideoDiT(**common, in_dim=4, out_dim=4, patch_size=(1, 2, 2), has_image_input=False,
                        seperated_timestep=True, video_attention_mask_mode="first_frame_causal")
    action = SparseActionDiT(**common, action_dim=7, noncondition_num_heads=1, condition_layers=list(condition_layers))
    mot = SparseMoT({"video": video, "action": action}, condition_layers=list(condition_layers),
                    video_kv_fusion="interval_weighted_sum", mot_checkpoint_mixed_attn=False)
    native = FasterWAM(video, action, mot, TinyVAE(), text_dim=16, proprio_dim=8,
                       mot_action_video_attention_layers=list(condition_layers))
    # Random fusion logits so every interval layer contributes.
    with torch.no_grad():
        for logits in mot.video_kv_fusion_logits:
            logits.normal_()
    native.encode_prompt = lambda prompt: (torch.ones(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    native.eval()
    return native
