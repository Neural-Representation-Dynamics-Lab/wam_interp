"""Sampling and inference for the crossed resolution and frame-count diagnostic.

The original r1_video module retains its two allowed input settings. This
separate version extends that shape guard to allow the off-diagonal inputs.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from r1_video import (
    Digits, answer, check, digest, indices, square, supervised_answer,
    supervised_template, task_template,
)

SHAPES = {"8x256": (8, 256), "8x512": (8, 512), "33x256": (33, 256), "33x512": (33, 512)}


def movie(path, setting, frames=None):
    import av

    count, width = SHAPES[setting]
    # Some container headers disagree with the number of decoded RGB frames.
    if frames is None:
        with av.open(str(path)) as container:
            container.streams.video[0].thread_count = 1
            frames = sum(1 for _ in container.decode(video=0))
    order = indices(frames, count)
    keep = set(order)
    selected = {}
    seen = 0
    with av.open(str(path)) as container:
        container.streams.video[0].thread_count = 1
        for seen, frame in enumerate(container.decode(video=0), 1):
            if seen - 1 in keep:
                selected[seen - 1] = square(frame.to_image(), width)
    check(seen == frames and len(selected) == len(keep), "Unreliable source length")
    return np.stack([selected[i] for i in order])


def photos(paths, setting):
    count, width = SHAPES[setting]
    check(len(paths) == 33, "Need an intact master sequence")
    pictures = []
    for j in indices(len(paths), count):
        path, expected = paths[j]
        with Image.open(path) as image:
            check(image.mode == "RGB" and digest(memoryview(np.asarray(image))) == expected,
                  "Camera reference mismatch")
            pictures.append(square(image, width))
    return np.stack(pictures)


def inputs(cpu, items, template):
    import torch

    dialogs, videos, meta = [], [], []
    for rgb, instruction in items:
        n, width, height, channels = rgb.shape
        check(n in (8, 33) and width in (256, 512) and width == height and channels == 3
              and rgb.dtype == np.uint8, "Unexpected frame grid")
        check(rgb.shape == items[0][0].shape, "Unequal video shapes in batch")
        ix = list(range(n))
        if n % 2:
            ix.append(n-1)
        videos.append(torch.from_numpy(rgb[ix]).permute(0, 3, 1, 2).contiguous())
        meta.append(dict(total_num_frames=n, fps=2., frames_indices=ix))
        dialogs.append([dict(role="user", content=[
            dict(type="video", video="clip.mp4"),
            dict(type="text", text=template.replace("{task}", instruction)),
        ])])
    text = cpu.apply_chat_template(dialogs, tokenize=False, add_generation_prompt=True)
    x = cpu(text=text, videos=videos, video_metadata=meta, padding=True, do_resize=False,
            do_sample_frames=False, return_tensors="pt")
    expected = [(n+1)//2, height//16, width//16]
    check(x.video_grid_thw.tolist() == [expected]*len(items), "Unexpected patch grid")
    return x


def score(cpu, model, items, template, *, parser=answer, cap=2048):
    import torch

    with torch.inference_mode():
        x = inputs(cpu, items, template).to("cuda")
        capture = Digits(cpu.tokenizer)
        n = x.input_ids.shape[1]
        check(n + cap <= 8192, "Longer than reference context budget")
        result = model.generate(**x, do_sample=False, max_new_tokens=cap, use_cache=True,
                                logits_processor=[capture], pad_token_id=cpu.tokenizer.pad_token_id)
        return capture.results(cpu.tokenizer, result[:, n:], parser=parser)


def setup(model_type, card):
    if model_type == "rr":
        return dict(template=supervised_template(Path(card)), parser=supervised_answer, cap=64)
    check(model_type == "r1", "Unknown model")
    return dict(template=task_template(Path(card)), parser=answer, cap=2048)
