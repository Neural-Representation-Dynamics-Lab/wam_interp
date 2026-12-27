"""Tiny random-weight versions of the three policies (the real model code, a fake or shrunk VAE), so that our code can
be checked on a CPU without any checkpoint. The builders follow the repository's own tests."""
import json
from contextlib import contextmanager
from functools import partialmethod
from types import SimpleNamespace
from unittest import mock

import numpy as np

STATS_DIM = 8


def fastwam(folder, seed=5):
    import torch
    from wam_interp.models.fastwam.libero_adapter import FastWAMLiberoAdapter
    from wam_interp.models.fastwam.loader import compose_fastwam_config
    from wam_interp.models.fastwam.model_code.action_dit import ActionDiT
    from wam_interp.models.fastwam.model_code.fastwam_optional_idm import FastWAMOptionalIDM
    from wam_interp.models.fastwam.model_code.mot import MoT
    from wam_interp.models.fastwam.model_code.wan_video_dit import WanVideoDiT

    from e1e3.models import FastWAM, REPO

    class TinyVAE(torch.nn.Module):
        """8x average pooling (RGB and their mean); frame 0 alone, then groups of four."""
        temporal_downsample_factor, upsampling_factor, scale = 4, 8, None

        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(z_dim=4, encode=self.encode, decode=self.decode)

        def encode(self, video, scale):
            video = video[0].float()
            pooled = [torch.nn.functional.avg_pool2d(video[:, t], 8) for t in range(video.shape[1])]
            groups = [pooled[0]] + [torch.stack(pooled[t:t + 4]).mean(0) for t in range(1, len(pooled), 4)]
            return torch.stack([torch.cat([p, p.mean(0, keepdim=True)]) for p in groups], dim=1)[None]

        def decode(self, latents, scale=None):
            frames = []
            for i in range(latents.shape[2]):
                image = torch.nn.functional.interpolate(latents[0, :3, i].float()[None], scale_factor=8)[0]
                frames += [image] * (1 if i == 0 else 4)
            return torch.stack(frames, dim=1)[None].clamp(-1, 1)

    torch.manual_seed(seed)
    common = dict(hidden_dim=48, ffn_dim=64, text_dim=16, freq_dim=16, eps=1e-6, num_heads=2, attn_head_dim=24,
                  num_layers=2)
    video = WanVideoDiT(**common, in_dim=4, out_dim=4, patch_size=(1, 2, 2), has_image_input=False,
                        seperated_timestep=True, video_attention_mask_mode="first_frame_causal")
    action = ActionDiT(**common, action_dim=7)
    model = FastWAMOptionalIDM(video, action, MoT({"video": video, "action": action}), TinyVAE(), text_dim=16,
                               proprio_dim=8)
    model.encode_prompt = lambda prompt: (torch.ones(1, 2, 16), torch.ones(1, 2, dtype=torch.bool))
    model._wam_interp_metadata = {"evaluation": {"sigma_shift": 1.0}}
    cfg = compose_fastwam_config(FastWAM.task, REPO, overrides=["model.redirect_common_files=false"])
    ones = lambda n, v: [v] * n
    field = lambda n: {key: ones(n, value) for key, value in
                       {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 1.0, "q01": -1.0, "q99": 1.0}.items()}
    stats = {"state": {cfg.data.train.shape_meta.state[0].key: {**field(8), **{f"global_{k}": v for k, v in
                                                                              field(8).items()}}},
             "action": {cfg.data.train.shape_meta.action[0].key: {**field(7), **{f"global_{k}": v for k, v in
                                                                                field(7).items()}}}}
    path = folder / "stats.json"
    path.write_text(json.dumps(stats))
    policy = FastWAM.__new__(FastWAM)
    policy.setup(FastWAMLiberoAdapter(model.eval(), data_config=cfg.data.train, dataset_stats=str(path)))
    return policy


def wan_vae():
    """The real Wan 2.2 video autoencoder of LingBot-VA with 8 instead of 160 channels."""
    import torch
    from diffusers import AutoencoderKLWan

    torch.manual_seed(1)
    return AutoencoderKLWan(
        base_dim=8, decoder_base_dim=8, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
        temperal_downsample=[False, True, True], in_channels=12, out_channels=12, patch_size=2, is_residual=True,
        scale_factor_spatial=16, scale_factor_temporal=4, latents_mean=[0.1] * 48, latents_std=[0.5] * 48).eval()


def lingbot_va():
    import torch
    from wam_interp.models.lingbot_va.libero_adapter import LingBotVALiberoAdapter
    from wam_interp.models.lingbot_va.model_code.loading import WanVAEStreamingWrapper
    from wam_interp.models.lingbot_va.model_code.model import WanTransformer3DModel
    from wam_interp.models.lingbot_va.model_code.scheduler import FlowMatchScheduler
    from wam_interp.models.lingbot_va.runtime import LingBotVARuntime

    from e1e3.models import LingBotVA

    torch.manual_seed(0)
    config = SimpleNamespace(
        frame_chunk_size=4, action_per_frame=4, patch_size=[1, 2, 2], action_dim=30, guidance_scale=2.0,
        action_guidance_scale=1.0, num_inference_steps=3, action_num_inference_steps=3, video_exec_step=-1,
        snr_shift=5.0, action_snr_shift=1.0, attn_window=8, env_type="libero", obs_cam_keys=["a", "b"], height=128,
        width=128, norm_stat={"q01": [-1.0] * 30, "q99": [1.0] * 30}, used_action_channel_ids=list(range(7)),
        inverse_used_action_channel_ids=list(range(7)) + [7] * 23)
    rt = LingBotVARuntime.__new__(LingBotVARuntime)
    rt.config, rt.device, rt.dtype = config, torch.device("cpu"), torch.float32
    rt.scheduler = FlowMatchScheduler(shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)
    rt.action_scheduler = FlowMatchScheduler(shift=config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
    rt.scheduler.set_timesteps(1000, training=True)
    rt.action_scheduler.set_timesteps(1000, training=True)
    rt.vae = wan_vae().requires_grad_(False)
    rt.streaming_vae, rt.streaming_vae_half = WanVAEStreamingWrapper(rt.vae), None
    rt.transformer = WanTransformer3DModel(
        patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=12, in_channels=48, out_channels=48,
        action_dim=30, text_dim=16, freq_dim=16, ffn_dim=32, num_layers=2, attn_mode="torch").eval()
    rt.transformer.requires_grad_(False)
    rt.actions_q01 = torch.tensor(config.norm_stat["q01"]).reshape(-1, 1, 1)
    rt.actions_q99 = torch.tensor(config.norm_stat["q99"]).reshape(-1, 1, 1)
    rt.action_mask = torch.zeros([config.action_dim]).bool()
    rt.action_mask[config.used_action_channel_ids] = True
    rt.frame_st_id, rt.init_latent = 0, None
    rt.prompt_embeds = rt.negative_prompt_embeds = None
    rt._t5_embeds = lambda prompt: torch.full((1, 8, 16), float(len(prompt)) / 10)

    policy = LingBotVA.__new__(LingBotVA)
    policy.setup(LingBotVALiberoAdapter(rt))
    return policy


@contextmanager
def openwam(folder):
    import torch
    import yaml
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from wam_interp.models.openwam import loader
    from wam_interp.models.openwam.libero_adapter import OpenWAMLiberoAdapter
    from wam_interp.models.openwam.model_code.model.architectures.base import BaseWAMArchitecture
    from wam_interp.models.openwam.model_code.model.video_backbone.wan.models.vae import VideoVAE38_

    from e1e3.models import OpenWAM

    wan = "openwam.model.video_backbone.wan.models"
    config = {
        "model": {
            "video_backbone": {
                "encoder": {"name": "wan22_vae", "model_path": "/path/to/Wan2.2-TI2V-5B"}, "name": "wan22_ti2v_5b",
                "model_path": "/path/to/Wan2.2-TI2V-5B", "from_scratch": False, "shift_video": 5.0,
                "components": [
                    {"attr": "dit", "model_class": f"{wan}.dit.WanModel", "extra_kwargs": {
                        "has_image_input": False, "patch_size": [1, 2, 2], "in_dim": 48, "dim": 64, "ffn_dim": 128,
                        "freq_dim": 32, "text_dim": 32, "out_dim": 48, "num_heads": 2, "num_layers": 2, "eps": 1e-6,
                        "seperated_timestep": True, "require_clip_embedding": False, "require_vae_embedding": False,
                        "fuse_vae_embedding_in_latents": True}},
                    {"attr": "vae", "model_class": f"{wan}.vae.WanVideoVAE38", "extra_kwargs": {"dim": 8}},
                    {"attr": "text_encoder", "model_class": f"{wan}.text_encoder.WanTextEncoder", "extra_kwargs": {
                        "vocab": 64, "dim": 32, "dim_attn": 32, "dim_ffn": 64, "num_heads": 2, "num_layers": 1}}],
                "tokenizer": {"class": f"{wan}.text_encoder.HuggingfaceTokenizer", "attr": "tokenizer",
                              "subdir": "tokenizer/google/umt5-xxl", "path_kwarg": "name",
                              "kwargs": {"seq_len": 512, "clean": "whitespace"}}},
            "action_backbone": {"dim": 32, "ffn_dim": 64, "shift_action": 5.0},
            "architecture": {"framework": "dual_system", "variant": "joint_self_attn", "action_dim": 80,
                             "use_proprioception": True, "state_dim": 80, "bridge_layers": None, "bridge_interval": 1,
                             "mot_checkpoint_mixed_attn": True, "attention_mask_mode": "mutual",
                             "video_attention_mask_mode": "first_frame_causal", "detach_bridge": False,
                             "idm_video_cond_noise_prob": 0.5}},
        "dataloader": {"type": "libero", "action_mode": "eef", "unify_action": True, "unify_state_map": None,
                       "num_frames": 33, "video_stride": 4, "height": 384, "width": 320, "multiview": True,
                       "normalize_mode": "min-max", "unify_action_map": ["0-9"],
                       "target_camera": "observation.images.image",
                       "camera_layout": ["observation.images.image", "observation.images.image2", None]},
        "training": {"mixed_precision": "bf16"}, "project": {"output_dir": "outputs"}}
    root = folder / "openwam"
    root.mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    words = ("<pad> </s> <unk> a the put pick up on bowl plate video recorded from robot point of view executing "
             "following instruction").split()
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = root / "tokenizer/google/umt5-xxl"
    tok.mkdir(parents=True)
    tokenizer.save(str(tok / "tokenizer.json"))
    (tok / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "pad_token": "<pad>", "eos_token": "</s>", "unk_token": "<unk>",
        "model_max_length": 512}))
    ones, zeros = np.ones(10, np.float32), np.zeros(10, np.float32)
    np.save(root / "normalization_stats.npy", {
        "eef": {"min": -0.9 * ones, "max": 0.9 * ones, "mean": zeros, "std": ones},
        "eef_state": {"min": -1.5 * ones, "max": 1.5 * ones, "mean": zeros, "std": ones}}, allow_pickle=True)
    weights = root / "checkpoint_step_1.safetensors"
    weights.write_bytes(b"")
    with mock.patch.object(VideoVAE38_, "__init__", partialmethod(VideoVAE38_.__init__, dec_dim=8)):
        with mock.patch.object(BaseWAMArchitecture, "load_checkpoint", lambda self, path, strict=True: None), \
                mock.patch.object(loader, "check_architecture_load", lambda records, architecture, checkpoint: {}):
            architecture = loader.load_openwam(root, device="cpu").architecture
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for parameter in architecture.parameters():
                parameter.add_((torch.randn(parameter.shape, generator=generator) * 0.02).to(parameter.dtype))
        save_file({k: v.contiguous().clone() for k, v in architecture.state_dict().items()}, str(weights))
        policy = OpenWAM.__new__(OpenWAM)
        policy.setup(OpenWAMLiberoAdapter(loader.load_openwam(root, device="cpu")))
        yield policy


def build(name):
    """For E1E3_TINY=1: the whole pipeline on tiny random models."""
    import tempfile
    from pathlib import Path

    folder = Path(tempfile.mkdtemp(prefix="tiny_"))
    if name == "fastwam":
        return fastwam(folder)
    if name == "lingbot_va":
        return lingbot_va()
    keep = openwam(folder)
    KEPT.append(keep)  # the shrunk VAE class must stay patched while the model lives
    return keep.__enter__()


KEPT = []
