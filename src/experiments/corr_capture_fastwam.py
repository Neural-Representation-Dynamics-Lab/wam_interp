"""CORR2 capture imagery for Fast-WAM Optional IDM (condition idm); the format is corr_capture's."""

from functools import wraps

import numpy as np
from einops import rearrange

from wam_interp.experiments.corr_capture import FasterwamImagery


class FastwamImagery(FasterwamImagery):
    """Fast-WAM Optional IDM's imagined future: the video it fully denoises before its action expert reads it.

    The model's infer_action is wrapped to seed the action noise with action_seed (request.seed seeds the video
    noise) and to keep the returned video latents, which the model's VAE decodes. The main rollout couples the seeds;
    its first prediction per episode is checked bit for bit against the adapter's native call. The inputs are
    Faster-WAM's (the same FastWAM LIBERO transforms and Wan2.2 VAE), so seen, round_trip and v3 are its imagery's.
    """
    F = 3
    offset = [0, 4, 8]
    fps_mapping = ("Decoded video frame k depicts imag_t = t0 + 4k: Fast-WAM's LIBERO data config samples num_frames "
                   "= 33 control-rate frames per clip and keeps every action_video_freq_ratio = 4th as video, so its "
                   "num_video_frames = 9 frames are steps t0, t0+4, ..., t0+32 of its action_horizon = 32 chunk. "
                   "With condition idm the model fully denoises this video (its encoded input restored as latent 0 "
                   "after every step) before its action expert reads it; the frames are that video decoded by the "
                   "model's Wan2.2 VAE. Frame 0 is the decode of the model's own encoding of its input at t0; latent 1 "
                   "holds frames 1-4 (t0+4..t0+16). Frames 0-2 are kept: the chunk executes replan_steps = 10 "
                   "actions, and frame 3 (t0+12) lies past the next replan. Every chunk is saved, the first included.")

    def __init__(self, adapter, replan):
        stride = adapter.data_config["action_video_freq_ratio"]  # control steps per video frame
        if (adapter.num_cameras, adapter.concat_multi_camera, self.offset) != (
                2, "horizontal", list(range(0, stride * (replan // stride + 1), stride))):
            raise ValueError("The model's camera layout or video frame <-> step mapping is not this imagery's")
        self.adapter, self.aseed = adapter, None
        infer = adapter.model.infer_action

        @wraps(infer)  # the adapter reads the native signature through __wrapped__
        def keep(**kwargs):
            out = infer(**kwargs, action_seed=self.aseed)
            self.latents = out["video_latents"]  # [1, C, 3, h, w]: the video the action expert read
            return out

        adapter.model.infer_action = self.keep = keep
        adapter.predict_action = self.predict  # shadows the native method on this instance

    def reset(self):
        self.latents, self.checked, self.recon = None, False, []

    def predict(self, request, action_seed=None):
        """request.seed seeds the video noise; action_seed the action noise (None: request.seed, as natively)."""
        import torch

        d, stride = self.adapter.data_config, self.adapter.data_config["action_video_freq_ratio"]
        if (request.condition, request.action_horizon, request.num_video_frames) != (
                "idm", d["num_frames"] - 1, (d["num_frames"] - 1) // stride + 1):
            raise ValueError("The request is not the IDM call whose video frames this imagery maps to steps")
        self.aseed = action_seed
        result = type(self.adapter).predict_action(self.adapter, request)  # through keep
        if action_seed is None and not self.checked:  # the episode's first main prediction
            m = self.adapter.model
            del m.infer_action  # the model's own method, unwrapped
            native = type(self.adapter).predict_action(self.adapter, request).actions
            m.infer_action = self.keep
            if not torch.equal(result.actions, native):
                raise RuntimeError("The wrapped call does not reproduce Fast-WAM's native IDM prediction")
            self.checked = True
        return result

    def decode(self, z):
        """Latents [1, C, n, h, w] -> uint8 frames [1 + 4 (n - 1), H, 2W, 3] in the model's layout."""
        import torch

        m = self.adapter.model
        with torch.inference_mode():
            video = m.vae.decode(z.to(device=m.device, dtype=m.torch_dtype), device=m.device)[0]  # [3, T, H, 2W]
        rgb = ((video.float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return rearrange(rgb, "c t h w -> t h w c").cpu().numpy()

    def view(self, frame):
        """The env agentview frame as the model gets it (rotated, resized), rotated back: the model's resolution."""
        from wam_interp.models.fastwam.libero_adapter import _center_crop_resize, _rotate_180

        _, h, w = self.adapter.image_meta[0]["shape"]
        return _rotate_180(_center_crop_resize(_rotate_180(frame), width=w, height=h))

    def chunk(self, t0):
        video = self.decode(self.latents)  # [9, H, 2W, 3]; video frame k is step t0 + 4k
        return self._agentview(video[:self.F]), t0 + np.array(self.offset)

    def finish(self, cap):
        """Round trips at the saved steps (see round_trip); other steps stay None."""
        import torch

        m = self.adapter.model
        self.recon = [None] * len(cap.rows)
        with torch.inference_mode():
            for s in sorted({int(s) for i in cap.saved() for s in cap.chunks[i]["steps"]}):
                image = self.adapter.prepare_observation(cap.obs[s]).image.to(device=m.device, dtype=m.torch_dtype)
                z = m._encode_input_image_latents_tensor(input_image=image, tiled=False)  # [1, C, 1, h, w]
                self.recon[s] = self._agentview(self.decode(z))[0]
