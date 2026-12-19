"""Rebuild figures/*.png from numbers/ and E7's scripted-run frame sheet.

  python figures.py   (matplotlib 3.10, numpy, Pillow)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
SHEET = HERE.parent / "fastwam_e7_scripted_future/checks/task0_state0/{}_sheet.jpg"
C = ["#483e8c", "#1b76d2", "#dc8969"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def agentview(label, frame):
    """Agentview panel of one frame (control step 4 * frame) from E7's 3 x 3 sheet; 224 x 224 x 3."""
    a = np.asarray(Image.open(str(SHEET).format(label)).convert("RGB"))
    r, c = divmod(frame, 3)
    return a[25 + 250 * r: 249 + 250 * r, 448 * c: 448 * c + 224]


def setup():
    obs, soup, tomato = agentview("soup", 0), agentview("soup", 3), agentview("tomato", 3)
    dim = (soup * 0.5).astype(np.uint8)
    panels = [(obs, "Frame 0: the observation"), (soup, "Label A (soup), step 12"),
              (tomato, "Label B (tomato), step 12"), (dim, "Label A, future dimmed x0.5")]
    fig, ax = plt.subplots(1, 4, figsize=(8, 2.4))
    for a, (img, t) in zip(ax, panels):
        a.imshow(img)
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "figures/lb1_setup.png", dpi=110)


def result():
    d = json.loads((HERE / "numbers/lb1.json").read_text())["context"]
    x = json.loads((HERE / "numbers/lb1_extra.json").read_text())
    cells = [("follow_O0F0", "As rendered"), ("follow_O0F1", "Future\ndimmed"), ("follow_O1F0", "Observation\ndimmed"),
             ("follow_O1F1", "Both\ndimmed"), ("follow_slow", "Slowed\nclip")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw={"width_ratios": [1.4, 1]})
    m = np.array([d[k] for k, _ in cells])  # [cell, (mean, lo, hi)]
    a.bar(range(len(cells)), m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], capsize=3,
          color=[C[0]] * 4 + [C[2]], width=0.6)
    a.set_xticks(range(len(cells)), [t for _, t in cells])
    a.set_ylim(0, 1)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1])
    a.set_ylabel("Follow (share of scripted separation)")
    a.grid(axis="y", ls="--", alpha=0.3)
    a.set_title("a. LingBot-VA follows the scripted future", fontsize=9)
    p = x["per_start"]
    b.plot([0, 0.45], [0, 0.45], ls="--", color="grey", lw=0.8)
    b.scatter([u["shown"] for u in p], [u["ratio"] for u in p], s=14, color=C[1])
    b.set_xlim(0.2, 0.45)
    b.set_ylim(0.2, 0.45)
    b.set_xticks([0.2, 0.3, 0.4])
    b.set_yticks([0.2, 0.3, 0.4])
    b.set_xlabel("Separation the slowed clip shows\n(scripted step 6 / step 12)")
    b.set_ylabel("Executed slowed / as rendered")
    b.grid(ls="--", alpha=0.3)
    b.set_title(f"b. Slowed clip: followed by distance (r = {x['pearson_r_ratio_vs_shown']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "figures/lb1_follow.png", dpi=150)


if __name__ == "__main__":
    setup()
    result()
