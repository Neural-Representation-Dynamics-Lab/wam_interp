"""G2: video-codec round trip of rendered frames. Each frame is encoded alone as one frame by the Wan2.2 VAE (the VAE of
Fast-WAM and LingBot-VA; Fast-WAM encodes its current image this way) and decoded. --check compares our round trip of
CORR2 executed frames with the rt frames the capture saved.

    python scripts/gr3/codec.py --out RT_DIR --states 0 1 2 FRAMES_DIR       # training starts only
    python scripts/gr3/codec.py --check EP_DIR
"""
import argparse
import io
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def vae(device):
    from diffusers import AutoencoderKLWan
    return AutoencoderKLWan.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.float32).to(device).eval()


@torch.no_grad()
def round_trip(model, frames, device, bs):
    """uint8 [N, H, W, 3] -> uint8 [N, H, W, 3]; each frame is its own one-frame video."""
    out = []
    for i in range(0, len(frames), bs):
        x = torch.as_tensor(frames[i:i + bs], device=device).float() / 127.5 - 1
        x = rearrange(x, "b h w c -> b c 1 h w")  # [B, 3, 1, H, W]
        y = model.decode(model.encode(x).latent_dist.mode()).sample  # [B, 3, 1, H, W]
        y = rearrange(y, "b c 1 h w -> b h w c")
        out.append(((y.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy())
    return np.concatenate(out)


def jpg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def unjpg(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--states", type=int, nargs="+")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("src", type=Path)
    a = ap.parse_args()
    model = vae("cuda")
    if a.check:
        from corr2.load import episode
        for f in sorted(a.src.glob("*.npz"))[:3]:
            e = episode(f)
            real = np.stack([unjpg(b) for b in e.jpg["real"].ravel()[:16]])
            rt = np.stack([unjpg(b) for b in e.jpg["rt"].ravel()[:16]])
            ours = round_trip(model, real, "cuda", 16)
            mae = lambda x, y: float(np.abs(x.astype(float) - y).mean())
            print(f"{f.name}: real vs saved rt {mae(real, rt):.2f}, ours vs saved rt {mae(ours, rt):.2f}, "
                  f"real vs ours {mae(real, ours):.2f} (gray levels, {real.shape[1]} px)")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for f in sorted(a.src.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        if int(z["state"]) not in a.states or (a.out / f.name).exists():
            continue
        rt = round_trip(model, np.stack([unjpg(b) for b in z["jpg"]]), "cuda", 16)
        np.savez(a.out / f.name, jpg=np.array([jpg(x) for x in rt], dtype=object))
        print(f.name, len(rt), flush=True)


if __name__ == "__main__":
    main()
