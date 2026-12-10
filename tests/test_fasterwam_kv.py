"""CPU checks for Faster-WAM future K/V interventions.

Pure cache operations use small synthetic tensors. End-to-end checks run the
real FasterWAM/SparseMoT inference code with tiny random weights, so they test
that interventions reach action attention, not just that tensors change.
"""

from dataclasses import replace
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wam_interp.experiments.action_metrics import action_deviation, decoded_deviation, response_shape, steering
from wam_interp.experiments.fasterwam_kv import (
    ClosedLoopKVAdapter, KVPlan, KVSession, KVSettings, alpha_response_shapes, build_tiny_fasterwam, run_unit,
    summarize)
from wam_interp.experiments.photometric import perturb_image, perturb_observation
from wam_interp.models.fasterwam.adapter import FasterWAMAdapter
from wam_interp.models.fasterwam.kv_cache import (
    KVIntervention, cache_difference, caches_equal, intercept_video_kv_cache, interpolate, interpolate_cache,
    knockout_masks, mean_ablate_cache, replace_cache, validate_compatible)
from wam_interp.types import EnvironmentObservation, InferenceRequest, PreparedObservation

ROOT = Path(__file__).resolve().parents[1]
COND = (0, 2, 4)


def fake_cache(seed, layers=5, cond=COND, seq=12, dim=6, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return [{"k": torch.randn(1, seq, dim, generator=g).to(dtype), "v": torch.randn(1, seq, dim, generator=g).to(dtype)}
            if i in cond else None for i in range(layers)]


def clone(cache):
    return [None if e is None else {k: t.clone() for k, t in e.items()} for e in cache]


@pytest.fixture(scope="module")
def tiny():
    return build_tiny_fasterwam(seed=3, condition_layers=COND, num_layers=5)


def observation(seed=0, prompt="pick cup"):
    g = torch.Generator().manual_seed(seed)
    return PreparedObservation(torch.rand(3, 32, 32, generator=g) * 2 - 1, torch.randn(8, generator=g) * 0.3, prompt)


def run(model, obs, seed, transform=None, steps=3):
    req = InferenceRequest(obs, condition="one_pass_future_cache", action_horizon=4, num_video_frames=9,
                           num_inference_steps=steps, seed=seed)
    box = {}
    with intercept_video_kv_cache(model, transform, on_native=lambda c: box.setdefault("native", c)):
        actions = FasterWAMAdapter(model).predict_action(req).actions
    return actions, box["native"]


def plain(model, obs, seed, steps=3):
    req = InferenceRequest(obs, condition="one_pass_future_cache", action_horizon=4, num_video_frames=9,
                           num_inference_steps=steps, seed=seed)
    return FasterWAMAdapter(model).predict_action(req).actions


# ---------------------------------------------------------------- cache ops


def test_single_layer_replacement_touches_only_that_layer_and_component():
    r, d = fake_cache(0), fake_cache(1)
    for comp, changed in (("k", {"k"}), ("v", {"v"}), ("kv", {"k", "v"})):
        out = replace_cache(r, d, [2], comp)
        assert out is not r and out[2] is not r[2]
        for key in ("k", "v"):
            assert out[2][key] is (d[2][key] if key in changed else r[2][key])
        assert out[0] is r[0] and out[4] is r[4] and out[1] is None and out[3] is None


def test_interpolation_formula_and_exact_endpoints():
    r, d = fake_cache(0), fake_cache(1)
    spec = KVIntervention((0, 4), "kv", 0.25)
    out = interpolate_cache(r, d, spec)
    for layer in (0, 4):
        for key in ("k", "v"):
            torch.testing.assert_close(out[layer][key], 0.75 * r[layer][key] + 0.25 * d[layer][key])
    assert out[2] is r[2]
    for dtype in (torch.float32, torch.bfloat16):
        rb, db = fake_cache(0, dtype=dtype), fake_cache(1, dtype=dtype)
        assert caches_equal(interpolate_cache(rb, db, KVIntervention(COND, "kv", 0.0)), rb)
        one = interpolate_cache(rb, db, KVIntervention(COND, "kv", 1.0))
        assert caches_equal(one, replace_cache(rb, db, COND, "kv"))
        assert one[0]["k"].dtype == dtype


def test_k_only_and_v_only_interpolation():
    r, d = fake_cache(0), fake_cache(1)
    k_only = interpolate_cache(r, d, KVIntervention((2,), "k", 0.5))
    v_only = interpolate_cache(r, d, KVIntervention((2,), "v", 0.5))
    assert k_only[2]["v"] is r[2]["v"] and not torch.equal(k_only[2]["k"], r[2]["k"])
    assert v_only[2]["k"] is r[2]["k"] and not torch.equal(v_only[2]["v"], r[2]["v"])


def test_token_region_masks_first_frame_and_future():
    r, d = fake_cache(0), fake_cache(1)
    first = interpolate(r[0]["k"], d[0]["k"], 1.0, region="first_frame", first_frame_tokens=4)
    future = interpolate(r[0]["k"], d[0]["k"], 1.0, region="future", first_frame_tokens=4)
    assert torch.equal(first[:, :4], d[0]["k"][:, :4]) and torch.equal(first[:, 4:], r[0]["k"][:, 4:])
    assert torch.equal(future[:, :4], r[0]["k"][:, :4]) and torch.equal(future[:, 4:], d[0]["k"][:, 4:])
    with pytest.raises(ValueError):
        interpolate(r[0]["k"], d[0]["k"], 1.0, region="future")


def test_cache_ops_never_mutate_inputs():
    r, d = fake_cache(0), fake_cache(1)
    r0, d0 = clone(r), clone(d)
    for alpha in (0.0, 0.3, 1.0):
        for region in ("all", "first_frame", "future"):
            interpolate_cache(r, d, KVIntervention(COND, "kv", alpha, region), first_frame_tokens=4)
    replace_cache(r, d, COND, "kv")
    cache_difference(r, d, first_frame_tokens=4)
    assert caches_equal(r, r0) and caches_equal(d, d0)


def test_validation_rejects_incompatible_caches_and_specs():
    r = fake_cache(0)
    bad_shape = clone(r); bad_shape[0]["k"] = torch.zeros(1, 11, 6)
    bad_dtype = clone(r); bad_dtype[0]["v"] = bad_dtype[0]["v"].double()
    bad_pattern = clone(r); bad_pattern[1] = {"k": torch.zeros(1, 12, 6), "v": torch.zeros(1, 12, 6)}
    grad = clone(r); grad[2]["k"] = grad[2]["k"].requires_grad_()
    for bad in (bad_shape, bad_dtype, bad_pattern, grad, r[:-1]):
        with pytest.raises(ValueError):
            validate_compatible(r, bad)
    for spec in (KVIntervention((1,), "kv"), KVIntervention((0,), "q"), KVIntervention((0,), "kv", 1.5),
                 KVIntervention((), "kv"), KVIntervention((0,), "kv", 1.0, "middle")):
        with pytest.raises(ValueError):
            interpolate_cache(r, fake_cache(1), spec)


# ------------------------------------------------------- end-to-end, tiny model


def test_self_replay_alpha0_and_self_donor_reproduce_baseline(tiny):
    obs = observation()
    base, recipient = run(tiny, obs, 7)
    replay, _ = run(tiny, obs, 7, lambda native: list(recipient))
    alpha0, _ = run(tiny, obs, 7, lambda native: interpolate_cache(native, recipient, KVIntervention(COND, "kv", 0.0)))
    self_donor, _ = run(tiny, obs, 7, lambda native: interpolate_cache(native, recipient, KVIntervention(COND, "kv", 1.0)))
    for out in (replay, alpha0, self_donor):
        torch.testing.assert_close(out, base, rtol=0, atol=0)


def test_seed_separation_by_capture_and_replay(tiny):
    obs = observation()
    a_native, cache_a = run(tiny, obs, 1)
    b_native, cache_b = run(tiny, obs, 2)
    # Replaying a seed's own cache reproduces its native output exactly.
    torch.testing.assert_close(run(tiny, obs, 2, lambda n: list(cache_b))[0], b_native, rtol=0, atol=0)
    # Future from seed 2 with action noise from seed 1 differs from both native runs.
    mixed, _ = run(tiny, obs, 1, lambda n: list(cache_b))
    assert not torch.equal(mixed, a_native) and not torch.equal(mixed, b_native)
    # The cache is the only route from video noise to actions: an all-layer
    # swap equals replaying the donor cache.
    swap, _ = run(tiny, obs, 1, lambda n: replace_cache(n, cache_b, COND, "kv"))
    torch.testing.assert_close(swap, mixed, rtol=0, atol=0)
    # Alternate video noise cannot change first-frame K/V under first_frame_causal attention.
    diff = cache_difference(cache_a, cache_b, first_frame_tokens=4)  # 32x32 image -> 2x2 tokens per frame
    assert max(row["rel_l2_first_frame"] for row in diff) == 0.0
    assert min(row["rel_l2_future"] for row in diff) > 0.0


def test_interventions_reach_action_attention_and_alpha1_matches_replacement(tiny):
    obs = observation()
    base, recipient = run(tiny, obs, 1)
    _, donor = run(tiny, obs, 2)
    for layer in COND:
        for comp in ("k", "v", "kv"):
            consumed = []
            used = {}

            def transform(native, layer=layer, comp=comp):
                used["cache"] = replace_cache(recipient, donor, [layer], comp)
                return used["cache"]

            req = InferenceRequest(obs, condition="one_pass_future_cache", action_horizon=4, num_video_frames=9,
                                   num_inference_steps=3, seed=1)
            with intercept_video_kv_cache(tiny, transform, on_consumed=consumed.append):
                swapped = FasterWAMAdapter(tiny).predict_action(req).actions
            assert len(consumed) == 3 and all(c is used["cache"] for c in consumed)
            assert not torch.equal(swapped, base), (layer, comp)
            interp, _ = run(tiny, obs, 1, lambda n, layer=layer, comp=comp: interpolate_cache(
                recipient, donor, KVIntervention((layer,), comp, 1.0)))
            torch.testing.assert_close(interp, swapped, rtol=0, atol=0)


def test_intervened_inference_leaves_captured_caches_unchanged(tiny):
    obs = observation()
    _, recipient = run(tiny, obs, 1)
    _, donor = run(tiny, obs, 2)
    r0, d0 = clone(recipient), clone(donor)
    for alpha in (0.25, 1.0):
        run(tiny, obs, 1, lambda n, a=alpha: interpolate_cache(recipient, donor, KVIntervention(COND, "kv", a)))
    assert caches_equal(recipient, r0) and caches_equal(donor, d0)


def test_patch_cleanup_after_exception_and_no_leak(tiny):
    obs = observation()
    base = plain(tiny, obs, 5)
    _, donor = run(tiny, obs, 6)
    with pytest.raises(RuntimeError, match="boom"):
        with intercept_video_kv_cache(tiny, lambda n: list(donor), on_consumed=lambda c: None):
            raise RuntimeError("boom")
    assert "prefill_video_cache" not in vars(tiny.mot)
    assert "forward_action_with_video_cache" not in vars(tiny.mot)

    def bad(native):
        out = clone(native)
        out[0]["k"] = out[0]["k"][:, :-1]
        return out

    with pytest.raises(ValueError):
        run(tiny, obs, 5, bad)
    assert "prefill_video_cache" not in vars(tiny.mot)
    run(tiny, obs, 5, lambda n: list(donor))  # an intervened call ...
    torch.testing.assert_close(plain(tiny, obs, 5), base, rtol=0, atol=0)  # ... does not leak into the next
    with intercept_video_kv_cache(tiny):
        with pytest.raises(RuntimeError, match="nested"):
            with intercept_video_kv_cache(tiny):
                pass


def test_run_unit_checks_rows_and_summaries(tiny):
    session = KVSession(FasterWAMAdapter(tiny), KVSettings(action_horizon=4, num_inference_steps=3, prefix_steps=2))
    plan = KVPlan(alphas=(0.0, 0.5, 1.0), cross_observation=True)
    unit = {"unit_id": "u0", "obs_id": "o0"}
    result = run_unit(session, observation(0), unit=unit, action_seed=0, donor_seed=1000, resample_seed=500,
                      plan=plan, cross_donor_prepared=observation(1, "open drawer"))
    assert result.checks and all(result.checks.values()), result.checks
    conditions = {r["condition"] for r in result.rows}
    assert {"no_intervention", "self_replay", "swap/L2/v", "swap/Lall/kv", "interp/L4/k/a0.5",
            "xobs/Lall/kv/future", "xobs/Lall/kv/all/a0.5"} <= conditions
    swap = next(r for r in result.rows if r["condition"] == "swap/Lall/kv")
    assert swap["mean_step_l2"] > 0 and swap["cache_reached_action_path"]
    assert next(r for r in result.rows if r["condition"] == "self_replay")["mean_step_l2"] == 0.0
    shapes = alpha_response_shapes(result.rows)
    assert len(shapes) == 3 * 4 and all(s["dev_at_1"] >= 0 for s in shapes)
    table = summarize(result.rows, ["condition"], "mean_step_l2")
    assert {"mean", "ci_low", "n"} <= set(table[0])


def test_reduced_plan_for_ood(tiny):
    session = KVSession(FasterWAMAdapter(tiny), KVSettings(action_horizon=4, num_inference_steps=2, prefix_steps=2))
    result = run_unit(session, observation(0), unit={"unit_id": "u", "obs_id": "o"}, action_seed=0,
                      donor_seed=1, resample_seed=2, plan=KVPlan(alpha_sweep=False, reduced=True))
    swaps = sorted(r["condition"] for r in result.rows if r["experiment"] == "layer_sweep")
    assert swaps == sorted([f"swap/L{l}/kv" for l in COND] + [f"swap/Lall/{c}" for c in ("k", "v", "kv")])


def test_closed_loop_adapter_applies_and_records_intervention(tiny):
    base_adapter = FasterWAMAdapter(tiny)
    req = InferenceRequest(observation(), condition="one_pass_future_cache", action_horizon=4,
                           num_video_frames=9, num_inference_steps=2, seed=3)
    plain_out = base_adapter.predict_action(req).actions
    none = ClosedLoopKVAdapter(base_adapter, None).predict_action(req)
    torch.testing.assert_close(none.actions, plain_out, rtol=0, atol=0)
    swapped = ClosedLoopKVAdapter(base_adapter, KVIntervention(COND, "kv", 1.0)).predict_action(req)
    assert not torch.equal(swapped.actions, plain_out)
    assert swapped.metadata["kv_intervention"]["donor"] == "seed"
    _, donor_cache = run(tiny, observation(), 3 + 1000, steps=2)
    expected, _ = run(tiny, observation(), 3, lambda n: list(donor_cache), steps=2)
    torch.testing.assert_close(swapped.actions, expected, rtol=0, atol=0)
    region = ClosedLoopKVAdapter(base_adapter, KVIntervention(COND, "kv", 1.0, "first_frame"), donor="observation",
                                 donor_observation=observation(9, "other")).predict_action(req)
    assert region.metadata["kv_intervention"]["donor"] == "observation"
    assert "prefill_video_cache" not in vars(tiny.mot)


def test_closed_loop_prompt_donor_knockout_and_recipient_prompt(tiny):
    base_adapter = FasterWAMAdapter(tiny)
    req = InferenceRequest(observation(0, "pick cup"), condition="one_pass_future_cache", action_horizon=4,
                           num_video_frames=9, num_inference_steps=2, seed=3)
    plain_out = base_adapter.predict_action(req).actions
    with pytest.raises(ValueError):
        ClosedLoopKVAdapter(base_adapter, KVIntervention(COND), donor="prompt")
    # Token-mean ablation and attention knockout go through the same adapter.
    for kwargs in ({"knockout_region": "future"}, {"ablate_region": "future"}):
        out = ClosedLoopKVAdapter(base_adapter, **kwargs).predict_action(req)
        assert not torch.equal(out.actions, plain_out)
    assert "forward_action_with_video_cache" not in vars(tiny.mot)
    # A prompt donor's future equals the cache of a run with that prompt.
    tiny.encode_prompt = lambda prompt: (torch.full((1, 2, 16), float(len(prompt) % 7)), torch.ones(1, 2, dtype=torch.bool))
    try:
        out = ClosedLoopKVAdapter(base_adapter, KVIntervention(COND, "kv", 1.0, "future"), donor="prompt",
                                  donor_prompt="open the drawer please").predict_action(req)
        _, prompt_cache = run(tiny, observation(0, "open the drawer please"), 3, steps=2)
        expected, _ = run(tiny, observation(0, "pick cup"), 3, lambda n: interpolate_cache(
            n, prompt_cache, KVIntervention(COND, "kv", 1.0, "future"), first_frame_tokens=4), steps=2)
        torch.testing.assert_close(out.actions, expected, rtol=0, atol=0)
    finally:
        tiny.encode_prompt = lambda prompt: (torch.ones(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    env_obs = EnvironmentObservation({}, {}, "env task")
    wrapped = ClosedLoopKVAdapter(SimpleNamespace(model=tiny, prepare_observation=lambda o: observation(0, o.instruction)),
                                  recipient_prompt="other task")
    assert wrapped.prepare_observation(env_obs).prompt == "other task"


# ------------------------------------------------------------- stage-2 cache operations


def test_frame_regions_norm_interpolation_and_mean_ablation():
    r, d = fake_cache(0), fake_cache(1)
    from wam_interp.models.fasterwam.kv_cache import region_slice
    assert region_slice("frame2", 12, 4) == slice(8, 12) and region_slice("future", 12, 4) == slice(4, 12)
    with pytest.raises(ValueError):
        region_slice("frame3", 12, 4)
    frame = interpolate(r[0]["k"], d[0]["k"], 1.0, region="frame1", first_frame_tokens=4)
    assert torch.equal(frame[:, 4:8], d[0]["k"][:, 4:8]) and torch.equal(frame[:, 8:], r[0]["k"][:, 8:])
    # Norm mode: endpoints exact, midpoint per-head norm equals the interpolated norm.
    for a in (0.0, 1.0):
        assert torch.equal(interpolate(r[0]["k"], d[0]["k"], a, interp="norm", num_heads=2),
                           interpolate(r[0]["k"], d[0]["k"], a))
    mid = interpolate(r[0]["k"], d[0]["k"], 0.5, interp="norm", num_heads=2).reshape(1, 12, 2, 3).norm(dim=-1)
    target = 0.5 * r[0]["k"].reshape(1, 12, 2, 3).norm(dim=-1) + 0.5 * d[0]["k"].reshape(1, 12, 2, 3).norm(dim=-1)
    torch.testing.assert_close(mid, target)
    lin = interpolate(r[0]["k"], d[0]["k"], 0.5).reshape(1, 12, 2, 3).norm(dim=-1)
    assert (lin <= target + 1e-6).all()
    with pytest.raises(ValueError):
        interpolate(r[0]["k"], d[0]["k"], 0.5, interp="norm", num_heads=4)
    r0 = clone(r)
    ablated = mean_ablate_cache(r, (0, 4), "future", first_frame_tokens=4)
    assert caches_equal(r, r0)
    torch.testing.assert_close(ablated[0]["v"][:, 4:], r[0]["v"][:, 4:].mean(1, keepdim=True).expand(1, 8, 6))
    assert torch.equal(ablated[0]["v"][:, :4], r[0]["v"][:, :4]) and ablated[2] is r[2]


def test_knockout_masks_only_hide_selected_video_tokens_from_action_queries():
    masks = [torch.ones(16, 16, dtype=torch.bool) for _ in range(5)]
    out = knockout_masks(masks, video_seq_len=12, tokens=slice(4, 12), layers=(2,))
    assert all(m.all() for m in masks)  # inputs untouched
    assert out[0] is masks[0] and out[2] is not masks[2]
    assert not out[2][12:, 4:12].any() and out[2][12:, :4].all() and out[2][12:, 12:].all() and out[2][:12].all()
    with pytest.raises(ValueError):
        knockout_masks(masks, video_seq_len=12, tokens=slice(4, 20), layers=(2,))


def test_knockout_reaches_attention_and_matches_removing_tokens(tiny):
    obs = observation()
    base = plain(tiny, obs, 1)
    seen = []

    def mask(masks, vsl):
        seen.append(vsl)
        return knockout_masks(masks, video_seq_len=vsl, tokens=slice(4, vsl), layers=COND)

    req = InferenceRequest(obs, condition="one_pass_future_cache", action_horizon=4, num_video_frames=9,
                           num_inference_steps=3, seed=1)
    with intercept_video_kv_cache(tiny, mask_transform=mask):
        knocked = FasterWAMAdapter(tiny).predict_action(req).actions
    assert seen == [12, 12, 12] and not torch.equal(knocked, base)
    # Hiding future tokens makes their content irrelevant: any future K/V gives the same actions.
    _, other = run(tiny, observation(5), 1)
    with intercept_video_kv_cache(tiny, lambda n: interpolate_cache(n, other, KVIntervention(COND, "kv", 1.0, "future"),
                                                                    first_frame_tokens=4), mask_transform=mask):
        knocked_other = FasterWAMAdapter(tiny).predict_action(req).actions
    torch.testing.assert_close(knocked_other, knocked, rtol=1e-5, atol=1e-6)
    assert "forward_action_with_video_cache" not in vars(tiny.mot)


def test_steering_metric():
    r = np.zeros((4, 7)); t = np.ones((4, 7)); c = 0.25 * t
    m = steering(r, c, t, prefix_steps=2)
    assert m["steer"] == pytest.approx(0.25) and m["prefix_steer"] == pytest.approx(0.25)
    assert m["closer"] == pytest.approx(0.25)
    assert steering(r, -t, t, prefix_steps=2)["steer"] == pytest.approx(-1.0)
    assert np.isnan(steering(r, c, r, prefix_steps=2)["steer"])


def test_instruction_swap_and_necessity_rows(tiny):
    tiny.encode_prompt = lambda prompt: (torch.full((1, 2, 16), float(len(prompt) % 7) - 3), torch.ones(1, 2, dtype=torch.bool))
    try:
        session = KVSession(FasterWAMAdapter(tiny), KVSettings(action_horizon=4, num_inference_steps=2, prefix_steps=2))
        plan = KVPlan(layer_sweep=False, alpha_sweep=False, focus_layers=(4,), necessity=True,
                      instruction_donors=("open the top drawer",))
        result = run_unit(session, observation(0, "pick cup"), unit={"unit_id": "u", "obs_id": "o"}, action_seed=0,
                          donor_seed=1, resample_seed=2, plan=plan)
    finally:
        tiny.encode_prompt = lambda prompt: (torch.ones(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    assert all(result.checks.values()), result.checks
    rows = {r["condition"]: r for r in result.rows}
    assert rows["p0/donor_native"]["steer"] == pytest.approx(1.0)
    assert {"p0/text_only", "p0/Lall/kv/future", "p0/L4/kv/first_frame", "nudge_a0.01"} <= set(rows)
    assert {"knockout/Lall/future", "knockout/L4/future", "knockout/Lall/frame1", "knockout/Lall/frame2",
            "meanablate/Lall/future"} <= set(rows)
    assert rows["knockout/Lall/frame1"]["n_tokens"] == rows["knockout/Lall/first_frame"]["n_tokens"] == 4
    assert rows["knockout/Lall/future"]["mean_step_l2"] > 0


def test_shift_patch_full_patch_restores_clean_action(tiny):
    from wam_interp.experiments.fasterwam_kv import run_shift_patch
    session = KVSession(FasterWAMAdapter(tiny), KVSettings(action_horizon=4, num_inference_steps=2, prefix_steps=2))
    clean, shifted = observation(0), observation(0)
    shifted = replace(shifted, image=(shifted.image * 0.4).clamp(-1, 1))
    result = run_shift_patch(session, clean, shifted, unit={"unit_id": "u", "obs_id": "o"}, action_seed=0,
                             donor_seed=1, resample_seed=2, focus_layers=(4,))
    assert result.checks["image_enters_only_through_cache"] and all(result.checks.values())
    rows = {r["condition"]: r for r in result.rows}
    assert rows["denoise/Lall/all"]["steer"] == pytest.approx(1.0)
    assert rows["noise/Lall/all"]["steer"] == pytest.approx(1.0)
    assert {"denoise/L4/future", "denoise/Lall/first_frame", "noise/Lall/future", "swap/Lall/kv"} <= set(rows)


# ------------------------------------------------------------- metrics, images


def test_action_deviation_metrics():
    base = np.zeros((4, 7)); base[:, 0] = 1.0
    cand = base.copy(); cand[0, 1] = 3.0; cand[2, 0] = -1.0
    m = action_deviation(base, cand, prefix_steps=2)
    assert m["first_step_l2"] == pytest.approx(3.0)
    assert m["mean_step_l2"] == pytest.approx((3.0 + 2.0) / 4)
    assert m["prefix_mean_step_l2"] == pytest.approx(1.5)
    assert m["rms"] == pytest.approx(np.sqrt((9 + 4) / 28))
    assert m["dim1_rms"] == pytest.approx(np.sqrt(9 / 4)) and m["dim1_first_abs"] == pytest.approx(3.0)
    zero = action_deviation(np.zeros((2, 7)), np.zeros((2, 7)), prefix_steps=1)
    assert np.isnan(zero["chunk_cosine"]) and zero["per_step_cosine_valid"] == 0 and zero["mean_step_l2"] == 0
    cmd = decoded_deviation(np.c_[np.zeros((3, 6)), np.ones(3)], np.c_[np.ones((3, 6)), -np.ones(3)], prefix_steps=2)
    assert cmd["cmd_prefix_gripper_flip_rate"] == 1.0 and cmd["cmd_prefix_pos_mean_step_l2"] == pytest.approx(np.sqrt(3))


def test_response_shape():
    a = [0, 0.1, 0.25, 0.5, 0.75, 1]
    linear = response_shape(a, a)
    assert linear["monotonic"] and linear["midpoint_ratio"] == pytest.approx(0.5) and linear["alpha_half"] == pytest.approx(0.5)
    late = response_shape(a, [0, 0, 0, 0.05, 0.2, 1.0])
    assert late["midpoint_ratio"] < 0.1 and late["alpha_half"] > 0.75
    assert not response_shape(a, [0, 1, 0.2, 0.3, 0.4, 0.5])["monotonic"]


def test_photometric_perturbations_are_deterministic_and_preserve_state():
    img = np.random.default_rng(0).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    original = img.copy()
    for kind in ("brightness", "contrast", "color_temperature", "noise", "blur", "haze"):
        a, b = perturb_image(img, kind, 2, seed=1), perturb_image(img, kind, 2, seed=1)
        assert a.dtype == np.uint8 and a.shape == img.shape and np.array_equal(a, b) and not np.array_equal(a, img)
    assert np.array_equal(img, original)
    assert perturb_image(img, "brightness", 3).mean() < perturb_image(img, "brightness", 1).mean()
    obs = EnvironmentObservation({"agentview": img, "wrist": img}, {"eef_position": [1, 2, 3]}, "pick", {"task_id": 0})
    shifted = perturb_observation(obs, "noise", 1, seed=4)
    assert shifted.state is obs.state and shifted.instruction == "pick"
    assert not np.array_equal(shifted.cameras["agentview"], shifted.cameras["wrist"])
    assert shifted.metadata["perturbation"]["kind"] == "noise" and "perturbation" not in obs.metadata
    with pytest.raises(ValueError):
        perturb_image(img, "sepia", 1)


# ------------------------------------------------------------------------ CLI


def test_cli_dry_run_and_smoke_test(tmp_path):
    script = ROOT / "scripts" / "experiments" / "fasterwam_kv_sweep.py"
    dry = subprocess.run([sys.executable, str(script), "--dry-run", "--experiment", "all"],
                         capture_output=True, text=True, check=True)
    assert json.loads(dry.stdout)["inferences_per_unit"] == 7 + 3 * 9 + 3 * 9 * 6
    stage2 = tmp_path / "stage2"
    subprocess.run([sys.executable, str(script), "--smoke-test", "--experiment", "instruction_swap", "necessity",
                    "shift_patch", "--task-ids", "0", "1", "2", "--focus-layers", "4", "--instruction-donors", "2",
                    "--perturbations", "blur:2", "--output", str(stage2)], capture_output=True, text=True, check=True)
    summary = json.loads((stage2 / "summary.json").read_text())
    assert summary["checks_failed"] == {} and summary["units"] == 3 + 3
    rows = [json.loads(line) for line in (stage2 / "rows.jsonl").read_text().splitlines()]
    assert {"instruction_swap", "necessity", "shift_patch"} <= {r["experiment"] for r in rows}
    assert sum(r["condition"].endswith("donor_native") and r["experiment"] == "instruction_swap" for r in rows) == 3 * 2
    subprocess.run([sys.executable, str(script), "--smoke-test", "--experiment", "ood", "--task-ids", "0", "1",
                    "--perturbations", "brightness:2", "noise:1", "--output", str(tmp_path)],
                   capture_output=True, text=True, check=True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["checks_failed"] == {} and summary["units"] == 2 * 3
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert {r["perturbation"] for r in rows} == {"none", "brightness", "noise"}
    assert (tmp_path / "run_config.json").exists() and (tmp_path / "rows.csv").exists()
