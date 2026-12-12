"""No-checkpoint tests for model-specific CORR2 capture."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wam_interp.experiments.corr_capture_extra import LongwamImagery, OpenwamImagery  # noqa: E402


def test_longwam_records_proxy_without_changing_future_and_restores_on_error():
    step = lambda v, delta, x: x + delta * v
    scheduler = NS(step=step)
    clean = torch.ones(1, 2, 4, 2, 2)

    def imagine(**kw):
        x = torch.ones(1, 2, 2, 2, 2)
        return scheduler.step(torch.full_like(x, .5), -.1, x)

    model = NS(num_clean_frames=4, num_imagine_frames=2, infer_video_scheduler=scheduler,
               train_video_scheduler=NS(num_train_timesteps=1000), imagine_timestep=900,
               _imagine_future_latents=imagine)

    def native(req):
        out = model._imagine_future_latents(clean_latents=clean, num_inference_steps=1)
        if req == "fail":
            raise RuntimeError("fake failure")
        return NS(actions=out)

    adapter = NS(native_condition="idm", model=model, predict_action=native, sample_stride=4,
                 past_obs_size=48, num_cameras=2, concatenation="horizontal", video_size=(224, 448))
    obs = LongwamImagery(adapter)
    assert torch.allclose(adapter.predict_action(None).actions, torch.tensor(.95))
    assert torch.equal(obs.video[:, :, :4], clean)
    assert torch.allclose(obs.video[:, :, 4:], torch.tensor(.50))
    obs._decode = lambda z: np.broadcast_to(np.arange(21, dtype=np.uint8)[:, None, None, None], (21, 224, 224, 3))
    rgb, times = obs.chunk(40)
    assert times.tolist() == [40, 44, 48] and rgb[:, 0, 0, 0].tolist() == [12, 13, 14]
    with pytest.raises(RuntimeError, match="fake failure"):
        adapter.predict_action("fail")
    assert scheduler.step is step and model._imagine_future_latents is imagine


def test_openwam_geometry_and_action_check():
    engine = NS(_decode_video=True)
    settings = dict(num_video_frames=9, action_horizon=32, height=384, width=320)
    frame = np.zeros((384, 320, 3), dtype=np.uint8)
    frame[256:] = 255
    frame[:128, :, 0] = 200

    def predict(req):
        adapter.last_output = {"video": [frame] * 9 if engine._decode_video else None}
        return NS(actions=np.array([float(req and engine._decode_video)]))

    adapter = NS(inference_settings=settings, model=NS(engine=engine), predict_action=predict)
    obs = OpenwamImagery(adapter)
    adapter.predict_action(False)
    rgb, steps = obs.chunk(13)
    assert steps.tolist() == [13, 17, 21]
    assert np.all(rgb[:, 0] == 0) and np.all(rgb[:, -1, :, 0] == 200)
    assert np.all(rgb[..., 1:] == 0)
    obs.reset()
    with pytest.raises(ValueError, match="changed"):
        adapter.predict_action(True)
    assert engine._decode_video
