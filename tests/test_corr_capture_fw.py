"""CORR2 capture with Faster-WAM: a tiny random-weight FasterWAM (the vendored model code) loaded through
script.load, FutureRunner, the FastWAM LIBERO transforms, Capture and the written files; no checkpoint, no simulator."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hydra")
pytest.importorskip("transformers")  # imported by the vendored model code

from test_corr_capture import NPZ, FakeEnv, run, script  # noqa: E402
from wam_interp.experiments import corr_capture as cc  # noqa: E402
from wam_interp.types import EnvironmentObservation  # noqa: E402

ENV, MODEL, F = 32, 16, 5  # env and per-camera model resolution (the real run: 256 and 224), frames per chunk
STATS = {k: {"default": {"global_min": [-1.0] * n, "global_max": [1.0] * n}} for k, n in (("state", 8), ("action", 7))}


def build_tiny_fasterwam(seed, condition_layers, num_layers):
    """A real ``FasterWAM`` with tiny random weights; copied from the research checkout's fasterwam_kv.py."""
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
    with torch.no_grad():  # random fusion logits so every interval layer contributes
        for logits in mot.video_kv_fusion_logits:
            logits.normal_()
    native.encode_prompt = lambda prompt: (torch.ones(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    native.eval()
    return native


@pytest.fixture(scope="module")
def tiny():
    return build_tiny_fasterwam(5, (0, 2, 4), 5)


class Env(FakeEnv):
    """ENV px frames with a row ramp, a column ramp and the step, so orientation, resizing and timing show."""

    def _raw(self):
        r, c = np.mgrid[:ENV, :ENV]
        frame = (np.stack([r * 8, c * 8, np.full_like(r, int(self.x[0]) * 7)], -1) % 256).astype(np.uint8)
        return {**super()._raw(), "agentview_image": frame, "robot0_eye_in_hand_image": frame[::-1].copy()}


def fasterwam(tiny, tmp_path, monkeypatch, depth):
    """run() parts from script.load("fasterwam"), with the tiny model and MODEL px cameras for the checkpoint."""
    from wam_interp.models.fasterwam import loader

    compose = loader.compose_fasterwam_config

    def small(overrides):
        cfg = compose(overrides=overrides)
        cfg.data.train.video_size = [MODEL, 2 * MODEL]
        for meta in cfg.data.train.shape_meta.images:
            meta.shape = [3, MODEL, MODEL]
        return cfg

    monkeypatch.setattr(loader, "compose_fasterwam_config", small)
    monkeypatch.setattr(loader, "load_fasterwam", lambda cfg, path: tiny)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "dataset_stats.json").write_text(json.dumps(STATS))
    adapter, imagine = script.load("fasterwam", tmp_path, depth)
    return lambda knobs: (adapter, imagine, Env)


def test_format_mapping_and_round_trip(tmp_path, monkeypatch, tiny):
    cap, z, side = run(tmp_path, monkeypatch, model="fasterwam", parts=fasterwam(tiny, tmp_path / "ck", monkeypatch, 0))
    assert {k: z[k].dtype for k in z} == {k: np.dtype(v) for k, v in NPZ.items()}
    assert side["imagined"]["offset"] == [0, 4, 8, 12, 16] and side["imagined"]["frames_per_chunk"] == F
    # 30 warm-up steps, then chunks at 0, 16, 32, 48; the one at 48 would depict step 64 > T - 1 = 60
    assert side["n_steps"] == 61 and not side["dropped_first_chunk"] and side["dropped_last_chunk"]
    assert z["t0"].tolist() == [0, 16, 32] and (z["imag_t"] == z["t0"][:, None] + 4 * np.arange(F)).all()
    assert side["action_horizon"] == 32 and side["replan_steps"] == 16 and side["camera"]["H"] == MODEL
    real = np.stack([cc.unjpg(j) for j in z["real_jpg"]])  # [C * F, MODEL, MODEL, 3]
    assert real.shape == (3 * F, MODEL, MODEL, 3)
    # Saved frames keep the env orientation: the row ramp grows down and the column ramp right after the resize.
    assert (np.diff(cap.rows[0]["frame"][..., 0].astype(int), axis=0) > 0).all()
    assert (np.diff(cap.rows[0]["frame"][..., 1].astype(int), axis=1) > 0).all()
    for c in range(3):
        f0, rt = z["imag_jpg"][c * F], z["rt_jpg"][c * F:(c + 1) * F]
        # Frame 0 depicts t0: the decode of the model's own encoding of its input at t0 is the round trip at t0, and
        # not the one 4 steps later.
        assert f0 == rt[0] and f0 != rt[1]
        assert len(set(rt)) == F
    assert all(r is None for s, r in enumerate(cap.imagine.recon) if s % 4)  # round trips only where saved


def test_seeds_and_branches(tmp_path, monkeypatch, tiny):
    ref, _, _ = run(tmp_path, monkeypatch, name="plain", model="fasterwam",
                    parts=fasterwam(tiny, tmp_path / "ck1", monkeypatch, 0))
    cap, z, _ = run(tmp_path, monkeypatch, branch=(2, [0, 1], [2, 3]), name="branched", model="fasterwam",
                    parts=fasterwam(tiny, tmp_path / "ck2", monkeypatch, 0))
    assert script.main_differs(ref, cap) == []  # branching leaves the main rollout bit-identical
    assert z["br_c"].tolist() == [0] * 4 + [2] * 4  # saved chunks 0 and 2: Faster-WAM's first chunk is saved
    imag = z["br_imag_jpg"].reshape(8, F)
    acts = [b["actions"] for b in cap.branches]  # per chunk: (v0, a2), (v0, a3), (v1, a2), (v1, a3)
    for i in (0, 4):
        assert list(imag[i]) == list(imag[i + 1]) and not np.array_equal(acts[i], acts[i + 1])  # action seed
        assert all(imag[i][k] != imag[i + 2][k] for k in range(1, F))  # video seed
        assert not np.array_equal(acts[i], acts[i + 2])  # the actions read the video cache, so they change too
        assert imag[i][0] == imag[i + 2][0] == z["imag_jpg"][z["br_c"][i] * F]  # the shared context frame at t0
    # Each branch executes the chunk's 16 actions from the main state and is recorded at the imagined steps.
    assert all(len(a) == 16 for a in acts) and z["br_eef_pos"].shape == (8, F, 3)
    np.testing.assert_array_equal(z["br_eef_pos"][:, 0], z["eef_pos"][z["t0"][z["br_c"]]])
    for b, a in enumerate(acts):
        moved = 0.01 * np.cumsum(np.r_[0, a[:, 0]])[[0, 4, 8, 12, 16]]
        np.testing.assert_allclose(z["br_eef_pos"][b, :, 0] - z["br_eef_pos"][b, 0, 0], moved, atol=1e-5)


def test_the_analysis_loader_accepts_the_files(tmp_path, monkeypatch, tiny):
    load = pytest.importorskip("corr2.load")  # scripts/corr2 of the analysis branch on the path
    _, _, side = run(tmp_path, monkeypatch, branch=(2, [0, 1], [2, 3]), model="fasterwam",
                     parts=fasterwam(tiny, tmp_path / "ck", monkeypatch, 0))
    ep = load.episode(tmp_path / "ep" / "episodes" / "libero_10_t00_i00_s42.npz")
    assert ep.T == side["n_steps"] and len(ep.t0) == 3 and len(ep.br_c) == 8
    assert load.grid(ep)[:, 1:].all() and not load.grid(ep)[:, 0].any()
    assert load.frames(ep.jpg["imag"][0], ep.cam).shape == (F, MODEL, MODEL, 3)


@pytest.mark.parametrize("depth", [0, 3])
def test_runner_must_match_the_native_prediction(tmp_path, monkeypatch, tiny, depth):
    parts = fasterwam(tiny, tmp_path / "ck", monkeypatch, depth)
    runner = parts({})[1].runner
    exact = runner.run

    def off(*args, **kwargs):
        out = exact(*args, **kwargs)
        out.actions = out.actions + 1e-6
        return out

    monkeypatch.setattr(runner, "run", off)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        run(tmp_path, monkeypatch, model="fasterwam", parts=parts)


def test_seen_is_exact_from_the_bf16_input(tmp_path, monkeypatch, tiny):
    """Every uint8 value survives the adapter's bf16 [-1, 1] input; seen and view agree in env orientation."""
    adapter, imagine, _ = fasterwam(tiny, tmp_path / "ck", monkeypatch, 0)({})
    adapter.transforms.model = SimpleNamespace(device=torch.device("cpu"), torch_dtype=torch.bfloat16)
    v = np.arange(256).reshape(MODEL, MODEL)
    frame = np.stack([v, 255 - v, v.T], -1).astype(np.uint8)  # env at the model resolution: no resize
    obs = EnvironmentObservation(cameras={"agentview": frame, "wrist": frame[::-1]},
                                 state={"eef_position": np.zeros(3), "eef_quaternion": np.zeros(4),
                                        "gripper_position": np.zeros(2)}, instruction="x", metadata={})
    prepared = adapter.prepare_observation(obs)
    assert prepared.image.dtype == torch.bfloat16
    assert np.array_equal(imagine.view(frame), frame)
    assert np.array_equal(imagine.seen(SimpleNamespace(observation=prepared)), frame)


def test_depth_changes_the_video_and_the_actions(tmp_path, monkeypatch, tiny):
    """DEPTH1: k of the model's own video denoising steps before the cache pass change the imagined video and the
    actions read from it; the context frame and the native check (made at depth 0) are unchanged."""
    _, z0, side0 = run(tmp_path, monkeypatch, name="k0", model="fasterwam",
                       parts=fasterwam(tiny, tmp_path / "ck0", monkeypatch, 0))
    _, z3, side3 = run(tmp_path, monkeypatch, name="k3", model="fasterwam",
                       parts=fasterwam(tiny, tmp_path / "ck3", monkeypatch, 3))
    assert "DEPTH1" in side3["imagined"]["fps_mapping"] and "DEPTH1" not in side0["imagined"]["fps_mapping"]
    assert z0["imag_jpg"][0] == z3["imag_jpg"][0]  # chunk 0 starts from the same state: same context frame
    assert all(z0["imag_jpg"][k] != z3["imag_jpg"][k] for k in range(1, F))
    assert not np.array_equal(z0["action"][:16], z3["action"][:16])
    with pytest.raises(ValueError, match="Faster-WAM only"):
        script.load("lingbot_va", tmp_path, 3)
