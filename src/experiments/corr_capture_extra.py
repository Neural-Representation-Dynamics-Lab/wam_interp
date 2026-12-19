"""CORR2 main-rollout imagery for OpenWAM joint video and Long-WAM IDM's last-step clean estimate."""
from unittest.mock import patch

import numpy as np
from PIL import Image


class SingleRollout:
    F = 3
    offset = [0, 4, 8]
    saved_from = 0
    v3 = "The saved view equals the prepared head tile (inverse rotation and model quantization) at each call."
    round_trip = "Encode and decode each executed observation separately with the model VAE, at the saved steps."

    def __init__(self, adapter):
        self.adapter = adapter
        self.native = adapter.predict_action
        adapter.predict_action = self.predict
        self.reset()

    def reset(self):
        self.checked = False
        self.recon = []
        self.video = None

    def predict(self, request):
        import torch

        result = self.record(request)
        if not self.checked:
            reference = self.reference(request)
            if not torch.equal(torch.as_tensor(result.actions), torch.as_tensor(reference.actions)):
                raise ValueError("Video recording changed the native policy action")
            self.checked = True
        return result

    def chunk(self, t0):
        frames = self.decode()
        if frames.dtype != np.uint8 or frames.shape != (self.F, self.size, self.size, 3):
            raise ValueError("Invalid decoded agent view")
        return frames, t0 + np.asarray(self.offset)

    def finish(self, cap):
        import torch

        self.recon = [None] * len(cap.rows)
        with torch.inference_mode():
            for step in sorted({int(t) for i in cap.saved() for t in cap.chunks[i]["steps"]}):
                image = self.adapter.prepare_observation(cap.obs[step]).image
                self.recon[step] = self.roundtrip(image)


class OpenwamImagery(SingleRollout):
    size = 256
    fps_mapping = ("Joint output with video_stride=4. Save the first three of nine decoded frames "
                   "before the 10-step replan. Invert the L-layout head tile's width stretch to 256 square.")

    def __init__(self, adapter):
        s = adapter.inference_settings
        if (s["num_video_frames"], s["action_horizon"], s["height"], s["width"]) != (9, 32, 384, 320):
            raise ValueError("Expected the OpenWAM LIBERO 384 x 320 checkpoint")
        super().__init__(adapter)

    @staticmethod
    def head(image):
        frame = np.asarray(image)
        if frame.shape != (384, 320, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected a uint8 OpenWAM composite")
        return np.asarray(Image.fromarray(frame[:256]).resize((256, 256), Image.Resampling.LANCZOS))[::-1, ::-1].copy()

    def view(self, frame):
        from wam_interp.models.openwam.model_code.benchmarks.utils.client import resize_for_lshape_slot

        tile = resize_for_lshape_slot(np.ascontiguousarray(frame[::-1, ::-1]), "head_camera")
        return self.head(np.pad(tile, ((0, 128), (0, 0), (0, 0))))

    def seen(self, request):
        x = request.observation.image.permute(1, 2, 0)
        return self.head(((x.float() + 1) * 127.5).round().byte().cpu().numpy())

    def record(self, request):
        if not self.adapter.model.engine._decode_video:
            raise ValueError("Load OpenWAM with decode_video=True")
        result = self.native(request)
        self.video = self.adapter.last_output["video"]
        return result

    def reference(self, request):
        with patch.object(self.adapter.model.engine, "_decode_video", False):
            return self.native(request)

    def decode(self):
        if self.video is None or len(self.video) != 9:
            raise ValueError("Missing decoded OpenWAM video")
        return np.stack([self.head(im) for im in self.video[:self.F]])

    def roundtrip(self, image):
        from wam_interp.models.openwam.model_code.model.video_backbone.wan import encode

        vb = self.adapter.architecture.video_backbone
        video = image[None, :, None].to(device=vb.device, dtype=vb.dtype)
        z = encode.encode_video(video, vae=vb.vae, encoder=vb.video_encoder)
        return self.head(vb.decode_video(z, tiled=False)[0])


class LongwamImagery(SingleRollout):
    size = 224
    fps_mapping = ("Long-WAM IDM proxy. Extrapolate the final velocity to sigma zero. Decode after the four "
                   "clean history latents. Decoded frames 12, 13 and 14 depict offsets 0, 4 and 8. "
                   "The policy actually consumes noisy latents, never this extrapolation.")

    def __init__(self, adapter):
        m = adapter.model
        if (adapter.native_condition, adapter.sample_stride, adapter.past_obs_size, adapter.num_cameras,
                adapter.concatenation, adapter.video_size, m.num_clean_frames, m.num_imagine_frames) != (
                "idm", 4, 48, 2, "horizontal", (224, 448), 4, 2):
            raise ValueError("Expected the two-camera history-conditioned LIBERO IDM checkpoint")
        super().__init__(adapter)

    def view(self, frame):
        import torch
        from wam_interp.models.longwam.transforms import _center_crop_resize

        rgb = _center_crop_resize(np.ascontiguousarray(frame[::-1, ::-1]), width=224, height=224)
        x = torch.tensor(rgb, dtype=self.adapter.model.torch_dtype) * (2.0 / 255.0) - 1.
        return ((x.float() + 1.) * 127.5).round().byte().numpy()[::-1, ::-1].copy()

    @staticmethod
    def head(x):
        rgb = ((x[:, :, :, :224].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return rgb.permute(0, 2, 3, 1).cpu().numpy()[:, ::-1, ::-1].copy()

    def seen(self, request):
        return self.head(request.observation.image)[0]

    def record(self, request):
        import torch

        model = self.adapter.model
        imagine = model._imagine_future_latents
        scheduler = model.infer_video_scheduler
        step = scheduler.step
        self.video = None

        def capture(**kwargs):
            velocities = []

            def observe(velocity, delta, sample):
                velocities.append(velocity.detach())
                return step(velocity, delta, sample)

            with patch.object(scheduler, "step", observe):
                noisy = imagine(**kwargs)
            if len(velocities) != kwargs["num_inference_steps"] or self.video is not None:
                raise ValueError("Unexpected Long-WAM imagination schedule")
            sigma = float(model.imagine_timestep) / model.train_video_scheduler.num_train_timesteps
            clean = noisy.float() - sigma * velocities[-1].float()
            self.video = torch.cat([kwargs["clean_latents"], clean.to(noisy)], dim=2)
            return noisy

        with patch.object(model, "_imagine_future_latents", capture):
            return self.native(request)

    def reference(self, request):
        return self.native(request)

    def _decode(self, z):
        import torch

        m = self.adapter.model
        with torch.inference_mode():
            rgb = m.vae.decode(z, device=m.device, tiled=False)[0]
        return self.head(rgb.permute(1, 0, 2, 3))

    def decode(self):
        if self.video is None:
            raise ValueError("Missing Long-WAM imagination")
        return self._decode(self.video)[12:15]

    def roundtrip(self, image):
        return self._decode(self.adapter.model._encode_video_latents(image[:, :, None], tiled=False))[0]
