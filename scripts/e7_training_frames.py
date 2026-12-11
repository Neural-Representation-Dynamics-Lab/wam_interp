"""Camera frames taken the way Fast-WAM's LIBERO training frames reached its VAE.

The released training set (yuanty/LIBERO-fastwam) stores each camera upright at 512 x 512 as a 20 fps AV1 video,
which LeRobot's encode_video_frames writes with libsvtav1, yuv420p, a key frame every 2 frames and crf 30.
Training decodes the frames, resizes each camera to 224 x 224 with torchvision and puts the two side by side.
The evaluation instead renders at 256 x 256 and resizes with PIL, with no video in between.

PyAV 16.0.1 carries the libavformat that muxed the released files (62.3.100) and decodes them to the same RGB
frames as torchcodec 0.4.0, the decoder the training code pins. lp only limits the encoder's threads; the video is
the same for every value.
"""

import io

import av
import numpy as np
import torch
from torchvision.transforms import Resize

PIPELINE = {"resolution": 512, "fps": 20, "codec": "libsvtav1", "pix_fmt": "yuv420p",
            "options": {"g": "2", "crf": "30", "svtav1-params": "lp=2"}, "size": [224, 224], "av": av.__version__}
resize = Resize(PIPELINE["size"])


def through_video(frames):
    """uint8 frames [n, h, w, 3] written as one video and decoded again."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as output:
        stream = output.add_stream(PIPELINE["codec"], PIPELINE["fps"], options=PIPELINE["options"])
        stream.pix_fmt, stream.width, stream.height = PIPELINE["pix_fmt"], frames.shape[2], frames.shape[1]
        for frame in frames:
            output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        output.mux(stream.encode())
    buffer.seek(0)
    with av.open(buffer) as video:
        decoded = np.stack([frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)])
    if decoded.shape != frames.shape:
        raise RuntimeError("The video decodes to other frames than were written")
    return decoded


def training_frames(agentview, wrist, video=True):
    """Simulator frames [n, 512, 512, 3] of both cameras as paired-camera frames [n, 224, 448, 3]. The frames
    are consecutive simulator steps, one video per camera; video=False leaves the video out. The result is
    rounded to uint8, which training does not do."""
    views = []
    for frames in (agentview, wrist):
        upright = np.ascontiguousarray(frames[:, ::-1, ::-1])
        if video:
            upright = through_video(upright)
        views.append(resize(torch.from_numpy(upright).permute(0, 3, 1, 2).float() / 255))
    paired = torch.cat(views, dim=-1) * 255
    return paired.round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
