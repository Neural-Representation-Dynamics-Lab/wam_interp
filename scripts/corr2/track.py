"""Point tracking (CoTracker3 offline, pinned) and tracker overlays (V6).

A tracker is any function track(frames [T, H, W, 3] uint8, seeds [N, 2] (x, y) on frame 0) -> [T, N, 2].
"""
import numpy as np
from einops import rearrange
from PIL import Image, ImageDraw

HUB = "facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
WEIGHTS = "https://huggingface.co/facebook/cotracker3/resolve/bf55ea50d4390e1820a267f131cd6587240fb2c5/scaled_offline.pth"
SCALE = 3  # overlay upscale


def cotracker(device):
    import torch
    model = torch.hub.load(HUB, "cotracker3_offline", pretrained=False, skip_validation=True, trust_repo=True)
    model.model.load_state_dict(torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu"))
    model = model.to(device).eval()
    return lambda frames, seeds: run(model, device, frames, seeds)


def run(model, device, frames, seeds):
    import torch
    video = rearrange(torch.from_numpy(frames).float(), "t h w c -> 1 t c h w").to(device)  # [1, T, 3, H, W], 0-255
    q = np.concatenate([np.zeros((len(seeds), 1)), seeds], 1)  # [N, 3] (frame 0, x, y)
    with torch.no_grad():
        tracks, _ = model(video, queries=torch.from_numpy(q).float()[None].to(device))  # [1, T, N, 2]
    return rearrange(tracks, "1 t n xy -> t n xy").cpu().numpy().astype(float)


def _dot(draw, x, y, color, r):
    cx, cy = (x + .5) * SCALE, (y + .5) * SCALE
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)


def overlay(imag, real, tr_imag, tr_real, truth):
    """Top row: imagined frames with the track (red = EEF, blue = objects). Bottom row: real frames with the same
    tracker (red / blue) and the projected sim EEF (green, larger ring). Inputs [n, H, W, 3] x2, [n, N, 2] x2, [n, 2]."""
    n, H, W, _ = imag.shape
    sheet = Image.new("RGB", (n * W * SCALE, 2 * H * SCALE))
    for row, (fr, tr) in enumerate(((imag, tr_imag), (real, tr_real))):
        for i in range(n):
            im = Image.fromarray(fr[i]).resize((W * SCALE, H * SCALE), Image.NEAREST)
            d = ImageDraw.Draw(im)
            for j in range(len(tr[i]) - 1, -1, -1):  # objects first, EEF on top
                _dot(d, *tr[i, j], (255, 0, 0) if j == 0 else (0, 90, 255), SCALE + 1)
            if row:
                _dot(d, *truth[i], (0, 220, 0), 2 * SCALE + 2)
            sheet.paste(im, (i * W * SCALE, row * H * SCALE))
    return sheet
