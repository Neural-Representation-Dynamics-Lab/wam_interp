"""TK1 visibility check (2026-11-25, after TK1): did the bowl visibly move in the telekinesis renders? Per scene, mean
|tk - tk_still| gray levels per video frame (model input: agentview + wrist), and a PNG of the last frame
(still | tk_pz | tk_pzpy, stacked vertically) for viewing.

    python tk_frames_check.py <out dir> <unused> <unused> <sweep out dir with futures/>
"""
import struct
import sys
import zlib
from pathlib import Path

import numpy as np


def png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)  # noqa: E731
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


out, run = Path(sys.argv[1]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
for f in sorted(Path(run, "futures").glob("*__scripted_tk_still.npz")):
    obs = f.name.split("__")[0]
    still = np.load(f)["frames"].astype(np.int16)
    rows = [still[-1]]
    for name in ("tk_pz", "tk_pzpy"):
        z = np.load(Path(run, "futures", f"{obs}__scripted_{name}.npz"))
        tk = z["frames"].astype(np.int16)
        diff = np.abs(tk - still).reshape(len(tk), -1).mean(1)
        print(obs, name, "bowl end (m)", np.round(z["object"][-1], 3).tolist(), "mean |diff| per frame",
              np.round(diff, 2).tolist(), "pixels changed > 30 in last frame",
              int((np.abs(tk[-1] - still[-1]).max(-1) > 30).sum()), "of", tk.shape[1] * tk.shape[2], flush=True)
        rows.append(tk[-1])
    png(out / f"{obs}.png", np.concatenate(rows, 0).clip(0, 255).astype(np.uint8))
print("frame shape", still.shape[1:])
