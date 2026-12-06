"""CORR2 capture with Fast-WAM Optional IDM: a tiny random-weight FastWAMOptionalIDM (the vendored model code) loaded
through script.load, the FastWAM LIBERO adapter, Capture and the written files; no checkpoint, no simulator."""

import json
from dataclasses import replace
from functools import wraps
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")

from test_corr_capture import NPZ, run, script  # noqa: E402
from test_corr_capture_fw import MODEL, STATS, Env  # noqa: E402
from wam_interp.experiments.corr_capture_fastwam import FastwamImagery  # noqa: E402
from wam_interp.types import InferenceRequest  # noqa: E402

F, T, C = 3, 61, 6  # frames per chunk; 60 policy steps (run's max_steps) after 30 warm-up; chunks at 0, 10, ..., 50
CK = "libero_optional_idm_2cam224"


def build_tiny_fastwam(seed):
    """A real FastWAMOptionalIDM with tiny random weights, a pooling VAE and a constant prompt encoder."""
    from wam_interp.models.fastwam.model_code.action_dit import ActionDiT
    from wam_interp.models.fastwam.model_code.fastwam_optional_idm import FastWAMOptionalIDM
    from wam_interp.models.fastwam.model_code.mot import MoT
    from wam_interp.models.fastwam.model_code.wan_video_dit import WanVideoDiT

    class TinyVAE(torch.nn.Module):
        """FastWAM's VAE interface: 8x spatial average pooling (RGB + mean channel), frame 0 alone, then groups of 4."""
        temporal_downsample_factor, upsampling_factor, scale = 4, 8, None

        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(z_dim=4, encode=self.encode)

        def encode(self, video, scale):
            video = video[0].float()  # [3, T, H, W]
            pooled = [torch.nn.functional.avg_pool2d(video[:, t], 8) for t in range(video.shape[1])]
            groups = [pooled[0]] + [torch.stack(pooled[t:t + 4]).mean(0) for t in range(1, len(pooled), 4)]
            return torch.stack([torch.cat([p, p.mean(0, keepdim=True)]) for p in groups], dim=1)[None]

        def decode(self, latents, device):
            frames = []
            for i in range(latents.shape[2]):
                image = torch.nn.functional.interpolate(latents[0, :3, i].float()[None], scale_factor=8)[0]
                frames += [image] * (1 if i == 0 else 4)
            return torch.stack(frames, dim=1)[None].clamp(-1, 1)  # [1, 3, T, H, W]

    torch.manual_seed(seed)
    common = dict(hidden_dim=48, ffn_dim=64, text_dim=16, freq_dim=16, eps=1e-6, num_heads=2, attn_head_dim=24,
                  num_layers=2)
    video = WanVideoDiT(**common, in_dim=4, out_dim=4, patch_size=(1, 2, 2), has_image_input=False,
                        seperated_timestep=True, video_attention_mask_mode="first_frame_causal")
    action = ActionDiT(**common, action_dim=7)
    model = FastWAMOptionalIDM(video, action, MoT({"video": video, "action": action}), TinyVAE(), text_dim=16,
                               proprio_dim=8)
    model.encode_prompt = lambda prompt: (torch.ones(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    model._wam_interp_metadata = {"evaluation": {"sigma_shift": 1.0}}  # as load_fastwam records the task config's
    return model.eval()


def fastwam(tmp_path, monkeypatch):
    """run() parts from script.load("fastwam_idm"), with a fresh tiny model and MODEL px cameras."""
    from wam_interp.models.fastwam import loader

    compose = loader.compose_fastwam_config

    def small(task, overrides):
        cfg = compose(task, overrides=overrides)
        assert cfg.model.redirect_common_files is False  # the original Wan .pth files, staged from HF
        cfg.data.train.video_size = [MODEL, 2 * MODEL]
        for meta in cfg.data.train.shape_meta.images:
            meta.shape = [3, MODEL, MODEL]
        return cfg

    tiny = build_tiny_fastwam(5)
    monkeypatch.setattr(loader, "compose_fastwam_config", small)
    monkeypatch.setattr(loader, "load_fastwam", lambda cfg, path: tiny)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / f"{CK}_dataset_stats.json").write_text(json.dumps(STATS))
    adapter, imagine = script.load("fastwam_idm", tmp_path, 0)
    return lambda knobs: (adapter, imagine, Env)


def model_video(model, prepared, seed):
    """Known answer: the model's own IDM call, unwrapped, decoded to agentview frames in env orientation."""
    with torch.inference_mode():
        out = type(model).infer_action(model, prompt="x", input_image=prepared.image, action_horizon=32,
                                       num_video_frames=9, proprio=prepared.proprio, num_inference_steps=10,
                                       sigma_shift=1.0, seed=seed, action_infer_mode="idm")
    rgb = ((model.vae.decode(out["video_latents"], device="cpu")[0] + 1) * 127.5).round().byte()  # [3, 9, H, 2W]
    return rgb.permute(1, 2, 3, 0).numpy()[:, :, :MODEL][:, ::-1, ::-1]  # agentview | wrist: left half, rotated back


def test_format_mapping_and_round_trip(tmp_path, monkeypatch):
    cap, z, side = run(tmp_path, monkeypatch, model="fastwam_idm", parts=fastwam(tmp_path / "ck", monkeypatch))
    assert {k: z[k].dtype for k in z} == {k: np.dtype(v) for k, v in NPZ.items()}
    assert side["imagined"]["offset"] == [0, 4, 8] and side["imagined"]["frames_per_chunk"] == F
    assert side["n_steps"] == T and not side["dropped_first_chunk"] and not side["dropped_last_chunk"]
    assert z["t0"].tolist() == list(range(0, 60, 10)) and (z["imag_t"] == z["t0"][:, None] + 4 * np.arange(F)).all()
    assert side["action_horizon"] == 32 and side["replan_steps"] == 10 and side["camera"]["H"] == MODEL
    assert cap.imagine.checked and cap.adapter.model.infer_action is cap.imagine.keep  # native check made, restored
    for c, t0 in enumerate(z["t0"]):
        frames = cap.chunks[c]["frames"]  # [F, MODEL, MODEL, 3]
        # The imagined frames are the video the model generated and its action expert read, decoded.
        assert np.array_equal(frames, model_video(cap.adapter.model, cap.adapter.prepare_observation(cap.obs[t0]),
                                                  cap.chunks[c]["seed"])[:F])
        # Frame 0 is the decode of the model's encoding of its input at t0: the round trip at t0, not 4 steps later.
        assert np.array_equal(frames[0], cap.imagine.recon[t0])
        assert not np.array_equal(frames[0], cap.imagine.recon[t0 + 4])
        assert z["imag_jpg"][c * F] == z["rt_jpg"][c * F] and len(set(z["rt_jpg"][c * F:(c + 1) * F])) == F
    assert {s for s, r in enumerate(cap.imagine.recon) if r is not None} == set(z["imag_t"].ravel())


def test_files_have_the_other_models_shapes(tmp_path, monkeypatch):
    _, z, _ = run(tmp_path, monkeypatch, branch=(2, [0, 1], [2, 3]), model="fastwam_idm",
                  parts=fastwam(tmp_path / "ck", monkeypatch))
    _, lb, _ = run(tmp_path, monkeypatch, name="lingbot")  # the fake LingBot-VA files
    B, K, P = 12, 2, 2  # saved chunks 0, 2 and 4, two video x two action seeds
    shapes = {"eef_pos": (T, 3), "gripper_qpos": (T, 2), "obj_pos": (T, K, 3), "pred": (T, P), "action": (T, 7),
              "sim_state": (T, 13), "t0": (C,), "imag_t": (C, F), "vseed": (C,), "aseed": (C,), "imag_jpg": (C * F,),
              "real_jpg": (C * F,), "rt_jpg": (C * F,), "br_c": (B,), "br_vseed": (B,), "br_aseed": (B,),
              "br_imag_jpg": (B * F,), "br_real_jpg": (B * F,), "br_eef_pos": (B, F, 3), "br_gripper_qpos": (B, F, 2),
              "br_obj_pos": (B, F, K, 3), "br_pred": (B, F, P), "fin_imag_t": (0,), "fin_imag_jpg": (0,), "fin_real_jpg": (1,)}
    assert {k: z[k].shape for k in z} == shapes
    assert {k: z[k].dtype for k in z} == {k: lb[k].dtype for k in lb}
    load = pytest.importorskip("corr2.load")  # scripts/corr2: the analysis loader's own validation
    ep = load.episode(tmp_path / "ep" / "episodes" / "libero_10_t00_i00_s42.npz")
    assert ep.T == T and len(ep.t0) == C and len(ep.br_c) == B and load.grid(ep)[:, 1:].all()


def test_mapping_follows_the_data_config(tmp_path, monkeypatch):
    adapter, imagine, _ = fastwam(tmp_path / "ck", monkeypatch)({})

    def build(replan, stride, cameras):
        return FastwamImagery(SimpleNamespace(
            data_config={**adapter.data_config, "action_video_freq_ratio": stride}, num_cameras=cameras,
            concat_multi_camera="horizontal", model=SimpleNamespace(infer_action=lambda **kwargs: None)), replan)

    build(10, 4, 2)  # E7: replan 10 keeps steps t0, t0+4, t0+8
    for replan, stride, cameras in ((16, 4, 2), (10, 2, 2), (10, 4, 1)):
        with pytest.raises(ValueError, match="not this imagery's"):
            build(replan, stride, cameras)
    request = InferenceRequest(observation=None, condition="idm", action_horizon=32, num_video_frames=9)
    for change in ({"condition": "first_frame"}, {"num_video_frames": 5}, {"action_horizon": 16}):
        with pytest.raises(ValueError, match="maps to steps"):
            imagine.predict(replace(request, **change))


def test_seeds(tmp_path, monkeypatch):
    """request.seed sets the video, action_seed the actions; None is the native coupling (action_seed = seed)."""
    cap, _, _ = run(tmp_path, monkeypatch, model="fastwam_idm", parts=fastwam(tmp_path / "ck", monkeypatch))
    im = cap.imagine
    request = InferenceRequest(observation=cap.adapter.prepare_observation(cap.obs[10]), condition="idm",
                               action_horizon=32, num_video_frames=9, num_inference_steps=10, seed=7, sigma_shift=1.0)

    def predict(seed, action_seed):
        actions = im.predict(replace(request, seed=seed), action_seed=action_seed).actions
        return actions, im.chunk(10)[0]

    a0, v0 = predict(7, None)
    a1, v1 = predict(7, 7)
    a2, v2 = predict(7, 8)
    a3, v3 = predict(9, 8)
    assert torch.equal(a0, a1) and np.array_equal(v0, v1)
    assert not torch.equal(a1, a2) and np.array_equal(v1, v2)  # the action seed: actions only
    assert np.array_equal(v2[0], v3[0]) and all(not np.array_equal(v2[k], v3[k]) for k in range(1, F))  # video seed
    assert not torch.equal(a2, a3)  # the actions read the video
    with pytest.raises(ValueError, match="idm"):
        type(im.adapter.model).infer_action(im.adapter.model, prompt="x", input_image=request.observation.image,
                                            action_horizon=32, action_infer_mode="first_frame", action_seed=8)


def test_branches(tmp_path, monkeypatch):
    ref, _, _ = run(tmp_path, monkeypatch, name="plain", model="fastwam_idm",
                    parts=fastwam(tmp_path / "ck1", monkeypatch))
    cap, z, _ = run(tmp_path, monkeypatch, branch=(2, [0, 1], [2, 3]), name="branched", model="fastwam_idm",
                    parts=fastwam(tmp_path / "ck2", monkeypatch))
    assert script.main_differs(ref, cap) == []  # branching leaves the main rollout bit-identical
    assert z["br_c"].tolist() == [0] * 4 + [2] * 4 + [4] * 4
    imag = z["br_imag_jpg"].reshape(12, F)
    acts = [b["actions"] for b in cap.branches]  # per chunk: (v0, a2), (v0, a3), (v1, a2), (v1, a3)
    for i in (0, 4, 8):
        assert list(imag[i]) == list(imag[i + 1]) and not np.array_equal(acts[i], acts[i + 1])  # action seed
        assert all(imag[i][k] != imag[i + 2][k] for k in range(1, F))  # video seed
        assert not np.array_equal(acts[i], acts[i + 2])
        assert imag[i][0] == imag[i + 2][0] == z["imag_jpg"][z["br_c"][i] * F]  # the shared context frame at t0
    # Each branch executes the chunk's first 8 actions (to its last imagined step) from the main state.
    assert all(len(a) == 8 for a in acts)
    np.testing.assert_array_equal(z["br_eef_pos"][:, 0], z["eef_pos"][z["t0"][z["br_c"]]])
    for b, a in enumerate(acts):
        moved = 0.01 * np.cumsum(np.r_[0, a[:, 0]])[[0, 4, 8]]
        np.testing.assert_allclose(z["br_eef_pos"][b, :, 0] - z["br_eef_pos"][b, 0, 0], moved, atol=1e-5)


def test_wrapper_must_match_the_native_prediction(tmp_path, monkeypatch):
    parts = fastwam(tmp_path / "ck", monkeypatch)
    model = parts({})[0].model
    keep = model.infer_action

    @wraps(keep)
    def off(**kwargs):
        out = keep(**kwargs)
        return {**out, "action": out["action"] + 1e-6}

    model.infer_action = off
    with pytest.raises(RuntimeError, match="does not reproduce"):
        run(tmp_path, monkeypatch, model="fastwam_idm", parts=parts)
