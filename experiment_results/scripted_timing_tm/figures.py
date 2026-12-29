"""Rebuild figures/*.png from numbers/ and E7's scripted-run frame sheet.

  python figures.py   (matplotlib 3.10, numpy, Pillow)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
SHEET = HERE.parent / "fastwam_e7_scripted_future/checks/task0_state0/soup_sheet.jpg"
C = {"normal": "#483e8c", "early": "#1b76d2", "late": "#dc8969"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
# TM2's clips as indices into E7's 9 frames (control steps 0, 4, ..., 32)
CLIPS = {"normal": [0, 1, 2, 3, 4, 5, 6, 7, 8], "early": [0, 2, 4, 6, 8, 8, 8, 8, 8], "late": [0, 0, 0, 0, 0, 2, 4, 6, 8]}


def agentview(frame):
    """Agentview panel of one frame from E7's 3 x 3 sheet; 224 x 224 x 3."""
    a = np.asarray(Image.open(SHEET).convert("RGB"))
    r, c = divmod(frame, 3)
    return a[25 + 250 * r: 249 + 250 * r, 448 * c: 448 * c + 224]


def clips():
    fig, ax = plt.subplots(3, 9, figsize=(9, 3.4))
    for i, (name, idx) in enumerate(CLIPS.items()):
        for j, k in enumerate(idx):
            ax[i, j].imshow(agentview(k)[::2, ::2])
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            for s in ax[i, j].spines.values():
                s.set_visible(False)
            if i == 0:
                ax[i, j].set_title(f"frame {j}", fontsize=8)
        ax[i, 0].set_ylabel(name, fontsize=9, color=C[name])
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "figures/tm_clips.png", dpi=110)


def curves():
    x = json.loads((HERE / "numbers/tm_extra.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for a, (k, title) in zip(ax, [("tm1", "a. LingBot-VA (TM1), 12 controls"),
                                  ("tm2", "b. Fast-WAM IDM (TM2), 32 controls")]):
        h = x[k]["horizon"]
        t = np.arange(h + 1)
        for c, v in x[k]["sep_curves"].items():
            v = np.array(v)  # [step, (mean, lo, hi)]
            a.plot(t, v[:, 0], color=C[c], label=c)
            a.fill_between(t, v[:, 1], v[:, 2], color=C[c], alpha=0.2, lw=0)
        a.axvline(h // 2, ls=":", color="grey", lw=0.8)
        a.set_xticks(np.arange(0, h + 1, h // 4))
        a.set_xlabel("Control step")
        a.set_yticks([0, 0.25, 0.5, 0.75, 1])
        a.grid(ls="--", alpha=0.3)
        a.set_title(title, fontsize=9)
    ax[0].set_ylabel("Executed separation\n(share of scripted, end of clip)")
    ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "figures/tm_separation.png", dpi=150)


if __name__ == "__main__":
    clips()
    curves()
