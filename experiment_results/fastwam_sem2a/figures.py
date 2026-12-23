"""Rebuild figures/*.png from numbers/sem2a.json and the two frames in figures/. Usage: python figures.py [--out DIR]"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

here = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(here / "figures"))
out = Path(ap.parse_args().out)
out.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = ["#483e8c", "#1b76d2", "#dc8969"]
d = json.loads((here / "numbers" / "sem2a.json").read_text())
ctx = d["context"]

# Figure 1: the edit. Present = frame 0 (the policy's observation), future = a later frame; dim = x0.5 rounded.
present = np.asarray(Image.open(here / "figures" / "frame_present.png"))  # [H, W, 3]
future = np.asarray(Image.open(here / "figures" / "frame_future.png"))  # [H, W, 3]
dim = lambda im: np.round(im * 0.5).astype(np.uint8)
cells = [("O0F0: unedited", present, future), ("O0F1: future dimmed", present, dim(future)),
         ("O1F0: present dimmed", dim(present), future), ("O1F1: both dimmed", dim(present), dim(future))]
fig, axs = plt.subplots(2, 4, figsize=(8, 4.2))
for j, (name, p, f) in enumerate(cells):
    for i, (im, row) in enumerate(((p, "present (frame 0)"), (f, "future (frame 8)"))):
        axs[i, j].imshow(im)
        axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        for s in axs[i, j].spines.values():
            s.set_visible(False)
        if j == 0:
            axs[i, j].set_ylabel(row)
    axs[0, j].set_title(name)
fig.tight_layout()
fig.savefig(out / "sem2a_cells.png", dpi=110)
plt.close(fig)

# Figure 2: toward per cell, and the two primaries against the SESOI band.
fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw={"width_ratios": [1.2, 1]})
names = ["O0F0", "O0F1", "O1F0", "O1F1"]
labels = ["unedited", "future\ndimmed", "present\ndimmed", "both\ndimmed"]
cols = [C[0], C[2], C[2], C[1]]
for x, (n, c) in enumerate(zip(names, cols)):
    m, lo, hi = ctx["toward_" + n]
    a.bar(x, m, color=c, width=0.6)
    a.errorbar(x, m, yerr=[[m - lo], [hi - m]], color="black", capsize=3, lw=1)
    a.text(x, hi + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
a.set_xticks(range(4), labels)
a.set_ylim(0, 0.9)
a.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
a.set_ylabel("toward (share of object separation)")
a.set_title("Follow-through per cell")
rows = [("Future dimmed only\n(O0F1 - O0F0, = SEM1)", ctx["dL"], C[2]), ("Consistent lighting Lc\n(O1F1 - O0F0)", d["Lc"], C[1]),
        ("Mismatch M", d["M"], C[0])]
b.axvspan(-0.05, 0.05, color="0.9", zorder=0, label="SESOI ±0.05")
for y, (n, (m, lo, hi), c) in enumerate(rows):
    b.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=c, capsize=3)
b.axvline(0, color="0.5", lw=0.8)
b.set_yticks(range(3), [r[0] for r in rows])
b.set_ylim(-0.6, 2.6)
b.set_xlim(-0.15, 0.1)
b.set_xticks([-0.15, -0.1, -0.05, 0, 0.05, 0.1])
b.set_xlabel("change in toward [95% CI]")
b.legend(loc="lower right", frameon=False, fontsize=8)
b.set_title("Primaries")
for ax in (a, b):
    ax.grid(True, ls="--", alpha=0.3, axis="y" if ax is a else "x")
fig.tight_layout()
fig.savefig(out / "sem2a_result.png", dpi=150)
plt.close(fig)
